"""Baseline Pass@1 Execution Accuracy (EX) evaluator for BIRD Mini-Dev."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from typing import Any

# Ensure repo root is importable when running `python eval/eval_bird_minidev.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sql_env.sqlite_executor import grade_completion


SYSTEM_PROMPT = (
    "You are a data science expert. Given a database schema and a natural "
    "language question, understand the schema and generate a valid SQLite "
    "query to answer the question."
)


# add get three sample rows from each table to the schema for better context in vLLM KV-cache
@lru_cache(maxsize=None)
def get_sqlite_schema(db_path: Path, sample_rows: int = 3) -> str:
    """Extract and cache CREATE TABLE DDL + sample rows from a read-only SQLite DB."""
    uri = f"file:{db_path.resolve()}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True)
    try:
        tables = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL;"
        ).fetchall()
        blocks: list[str] = []
        for name, ddl in tables:
            block = ddl.strip()
            if sample_rows > 0:
                try:
                    cur = conn.execute(f'SELECT * FROM "{name}" LIMIT {sample_rows};')
                    cols = [d[0] for d in cur.description]
                    rows = cur.fetchall()
                    if rows:
                        # Truncate very long cell values so prompts stay compact
                        fmt_rows = [
                            tuple(str(v)[:60] + ("..." if len(str(v)) > 60 else "") for v in r)
                            for r in rows
                        ]
                        sample_txt = "\n".join(str(r) for r in fmt_rows)
                        block += f"\n/* {len(rows)} example rows from {name} ({', '.join(cols)}):\n{sample_txt}\n*/"
                except sqlite3.Error:
                    pass
            blocks.append(block)
        return "\n\n".join(blocks)
    finally:
        conn.close()


def build_user_prompt(schema: str, question: str, evidence: str = "") -> str:
    """Build a BIRD-aligned prompt with schema placed before question for KV-cache sharing."""
    question_block = question.strip()
    if evidence and evidence.strip():
        question_block = f"{question_block}\nExternal Knowledge: {evidence.strip()}"

    return (
        "Database Engine:\n"
        "SQLite\n\n"
        "Database Schema:\n"
        f"{schema}\n"
        "This schema describes the database's structure, including tables, columns, "
        "primary keys, foreign keys, and any relevant relationships or constraints.\n\n"
        "Question:\n"
        f"{question_block}\n\n"
        "Instructions:\n"
        "- Make sure you only output the information that is asked in the question. "
        "If the question asks for a specific column, make sure to only include that "
        "column in the SELECT clause, nothing more.\n"
        "- The generated query should return all of the information asked in the "
        "question without any missing or extra information.\n"
        "- Before generating the final SQL query, please think through the steps of "
        "how to write the query.\n\n"
        "Output Format:\n"
        "In your answer, please enclose the generated SQL query in a code block:\n"
        "```sql\n"
        "-- Your SQL query\n"
        "```"
    )


def query_vllm(
    client: Any,
    model: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
) -> str:
    """Call an OpenAI-compatible vLLM server."""
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


def evaluate_one(
    item: dict[str, Any],
    db_root: Path,
    client: Any | None,
    model: str,
    max_tokens: int,
    temperature: float,
    timeout_s: float,
    oracle: bool,
) -> dict[str, Any]:
    db_id = item["db_id"]
    db_path = db_root / db_id / f"{db_id}.sqlite"
    gold_sql = item["SQL"]

    if not db_path.exists():
        return {
            "question_id": item.get("question_id"),
            "db_id": db_id,
            "difficulty": item.get("difficulty", "unknown"),
            "strict_ex": 0.0,
            "official_ex": 0.0,
            "pred_sql": "",
            "pred_error": f"Missing DB file: {db_path}",
            "timed_out": False,
            "completion": "",
        }

    schema = get_sqlite_schema(db_path)
    user_prompt = build_user_prompt(
        schema=schema,
        question=item["question"],
        evidence=item.get("evidence", ""),
    )

    if oracle:
        completion = f"```sql\n{gold_sql}\n```"
    else:
        completion = query_vllm(
            client=client,
            model=model,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    strict_res = grade_completion(
        completion=completion,
        gold_sql=gold_sql,
        db_path=db_path,
        timeout_s=timeout_s,
        allow_duplicates=False,
    )

    # Only re-check official set() EX if strict failed without an execution error
    if strict_res["reward"] == 1.0:
        official_ex = 1.0
    elif strict_res["pred_error"] is not None:
        official_ex = 0.0
    else:
        official_res = grade_completion(
            completion=completion,
            gold_sql=gold_sql,
            db_path=db_path,
            timeout_s=timeout_s,
            allow_duplicates=True,
        )
        official_ex = official_res["reward"]

    return {
        "question_id": item.get("question_id"),
        "db_id": db_id,
        "difficulty": item.get("difficulty", "unknown"),
        "question": item["question"],
        "evidence": item.get("evidence", ""),
        "gold_sql": gold_sql,
        "pred_sql": strict_res["pred_sql"],
        "strict_ex": strict_res["reward"],
        "official_ex": official_ex,
        "pred_error": strict_res["pred_error"],
        "timed_out": strict_res["timed_out"],
        "completion": completion,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Pass@1 EX on BIRD Mini-Dev.")
    parser.add_argument("--data-path", type=Path, required=True, help="Path to mini_dev_sqlite.json")
    parser.add_argument("--db-root", type=Path, required=True, help="Path to dev_databases/ folder")
    parser.add_argument("--output", type=Path, default=Path("eval/predictions.jsonl"))
    parser.add_argument("--limit", type=int, default=50, help="Number of examples (0 = all)")
    parser.add_argument("--base-url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout-s", type=float, default=5.0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--oracle", action="store_true", help="Score gold_sql without calling vLLM")
    args = parser.parse_args()

    with args.data_path.open("r", encoding="utf-8") as f:
        dataset: list[dict[str, Any]] = json.load(f)

    if args.limit and args.limit > 0:
        dataset = dataset[: args.limit]

    # Group by db_id so consecutive requests share the same schema prefix in vLLM KV-cache
    dataset.sort(key=lambda item: (item["db_id"], item.get("question_id") or 0))

    client = None
    if not args.oracle:
        from openai import OpenAI

        client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(
                evaluate_one,
                item,
                args.db_root,
                client,
                args.model,
                args.max_tokens,
                args.temperature,
                args.timeout_s,
                args.oracle,
            )
            for item in dataset
        ]
        for idx, fut in enumerate(as_completed(futures), start=1):
            res = fut.result()
            results.append(res)
            if idx % 10 == 0 or idx == len(dataset):
                print(f"[{idx}/{len(dataset)}] processed", flush=True)

    # Sort output deterministically by question_id for clean diffs
    results.sort(key=lambda r: (r["question_id"] is None, r["question_id"]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(results)
    strict_acc = sum(r["strict_ex"] for r in results) / n
    official_acc = sum(r["official_ex"] for r in results) / n
    err_rate = sum(1 for r in results if r["pred_error"] is not None) / n
    timeout_rate = sum(1 for r in results if r["timed_out"]) / n

    print("\n=== BIRD Mini-Dev Summary ===")
    print(f"Samples:          {n}")
    print(f"Strict EX:        {strict_acc:.2%} (multiset Counter)")
    print(f"Official BIRD EX: {official_acc:.2%} (set)")
    print(f"Dup-Row Leakage:  {official_acc - strict_acc:.2%}")
    print(f"Exec Error Rate:  {err_rate:.2%} (timeouts: {timeout_rate:.2%})")

    by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_diff[r["difficulty"]].append(r)
    if len(by_diff) > 1:
        print("\nBy Difficulty (Strict / Official):")
        for diff in ("simple", "moderate", "challenging", "unknown"):
            if diff in by_diff:
                rows = by_diff[diff]
                s = sum(r["strict_ex"] for r in rows) / len(rows)
                o = sum(r["official_ex"] for r in rows) / len(rows)
                print(f"  {diff:12s} (n={len(rows):3d}): {s:.2%} / {o:.2%}")

    print(f"\nSaved predictions to {args.output}")


if __name__ == "__main__":
    main()