"""Read-only SQLite execution sandbox and BIRD Execution Accuracy (EX) grader."""

from __future__ import annotations

import multiprocessing as mp
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ExecutionResult:
    success: bool
    rows: list[tuple[Any, ...]] | None = None
    error: str | None = None
    timed_out: bool = False


def extract_sql(completion: str) -> str:
    """Extract the final SQL query from a model completion.

    Handles optional <think>...</think> blocks, ```sql fences, or raw SQL.
    """
    if not completion:
        return ""

    # Strip reasoning blocks if present
    text = re.sub(r"<think>.*?</think>", "", completion, flags=re.DOTALL).strip()

    # Prefer the last fenced ```sql ... ``` (or generic ``` ... ```) block
    fenced = re.findall(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced[-1].strip()

    return text.strip()


def _sqlite_worker(db_path: str, sql: str, result_queue: mp.Queue) -> None:
    """Execute a single read-only SQL query in an isolated child process."""
    conn = None
    try:
        uri = f"file:{db_path}?mode=ro&immutable=1"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        result_queue.put(ExecutionResult(success=True, rows=rows))
    except Exception as exc:
        result_queue.put(ExecutionResult(success=False, error=f"{type(exc).__name__}: {exc}"))
    finally:
        if conn is not None:
            conn.close()

"""
def execute_sql(
    db_path: str | Path,
    sql: str,
    timeout_s: float = 5.0,
) -> ExecutionResult:
    #Run SQL against a read-only SQLite DB with a hard process timeout.
    sql = sql.strip()
    if not sql:
        return ExecutionResult(success=False, error="Empty SQL query")

    resolved_path = str(Path(db_path).resolve())
    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()
    proc = ctx.Process(target=_sqlite_worker, args=(resolved_path, sql, queue))
    proc.start()
    proc.join(timeout=timeout_s)

    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=1.0)
        if proc.is_alive():
            proc.kill()
            proc.join()
        return ExecutionResult(success=False, error="Query timed out", timed_out=True)

    if not queue.empty():
        return queue.get()

    return ExecutionResult(success=False, error="Worker exited without returning a result")
"""

from queue import Empty  # add to imports at top of file


def execute_sql(
    db_path: str | Path,
    sql: str,
    timeout_s: float = 5.0,
) -> ExecutionResult:
    """Run SQL against a read-only SQLite DB with a hard process timeout."""
    sql = sql.strip()
    if not sql:
        return ExecutionResult(success=False, error="Empty SQL query")

    resolved_path = str(Path(db_path).resolve())
    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()
    proc = ctx.Process(target=_sqlite_worker, args=(resolved_path, sql, queue))
    proc.start()

    try:
        result = queue.get(timeout=timeout_s)
        proc.join(timeout=1.0)
        return result
    except Empty:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=1.0)
            if proc.is_alive():
                proc.kill()
                proc.join()
        return ExecutionResult(success=False, error="Query timed out", timed_out=True)


from collections import Counter

def execution_match(
    pred_rows: list[tuple[Any, ...]] | None,
    gold_rows: list[tuple[Any, ...]] | None,
    allow_duplicates: bool = True,
) -> bool:
    if pred_rows is None or gold_rows is None:
        return False
    if allow_duplicates:
        return set(pred_rows) == set(gold_rows)  # Official BIRD EX
    return Counter(pred_rows) == Counter(gold_rows)  # Strict multiset (catches join fan-out)


def grade_completion(
    completion: str,
    gold_sql: str,
    db_path: str | Path,
    timeout_s: float = 5.0,
    allow_duplicates: bool = False,
) -> dict[str, Any]:
    """Grade a single model completion against gold_sql on a BIRD SQLite DB.

    Returns a dict with binary `reward` (1.0 or 0.0) plus diagnostics.
    """
    pred_sql = extract_sql(completion)
    if not pred_sql:
        return {
            "reward": 0.0,
            "pred_sql": "",
            "pred_error": "No SQL extracted",
            "timed_out": False,
        }

    pred_res = execute_sql(db_path, pred_sql, timeout_s=timeout_s)
    if not pred_res.success:
        return {
            "reward": 0.0,
            "pred_sql": pred_sql,
            "pred_error": pred_res.error,
            "timed_out": pred_res.timed_out,
        }

    gold_res = execute_sql(db_path, gold_sql, timeout_s=timeout_s)
    if not gold_res.success:
        return {
            "reward": 0.0,
            "pred_sql": pred_sql,
            "pred_error": f"Gold SQL failed: {gold_res.error}",
            "timed_out": gold_res.timed_out,
        }

    is_match = execution_match(pred_res.rows, gold_res.rows, 
                               allow_duplicates=allow_duplicates)
    return {
        "reward": 1.0 if is_match else 0.0,
        "pred_sql": pred_sql,
        "pred_error": None,
        "timed_out": False,
    }


if __name__ == "__main__":
    # Built-in grader validation (OpenEnv-style 3-invariant sanity check + timeout test)
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        test_db = Path(tmpdir) / "test.sqlite"
        conn = sqlite3.connect(test_db)
        conn.execute("CREATE TABLE items (id INT, name TEXT, price REAL);")
        conn.executemany(
            "INSERT INTO items VALUES (?, ?, ?);",
            [(1, "apple", 1.5), (2, "banana", 0.75), (3, "cherry", 3.0)],
        )
        conn.commit()
        conn.close()

        gold = "SELECT name FROM items WHERE price > 1.0;"

        # 1. Oracle / gold solution must score 1.0
        oracle_out = f"<think>Filter price > 1.0</think>\n```sql\n{gold}\n```"
        r_oracle = grade_completion(oracle_out, gold, test_db)
        assert r_oracle["reward"] == 1.0, f"Oracle failed: {r_oracle}"

        # 2. Empty / garbage completion must score 0.0
        r_empty = grade_completion("", gold, test_db)
        assert r_empty["reward"] == 0.0, f"Empty failed: {r_empty}"

        # 3. Known-wrong SQL must score 0.0
        r_wrong = grade_completion("```sql\nSELECT name FROM items WHERE price < 1.0;\n```", gold, test_db)
        assert r_wrong["reward"] == 0.0, f"Wrong SQL failed: {r_wrong}"

        # 4. Runaway query must time out cleanly
        infinite_cte = (
            "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt) "
            "SELECT count(*) FROM cnt;"
        )
        r_timeout = grade_completion(infinite_cte, gold, test_db, timeout_s=0.5)
        assert r_timeout["reward"] == 0.0 and r_timeout["timed_out"], f"Timeout failed: {r_timeout}"

        #5. Test duplicate handling
        r_duplicate = grade_completion("```sql\nSELECT name FROM items WHERE price > 1.0 UNION ALL SELECT name FROM items WHERE price > 1.0;\n```", gold, test_db, allow_duplicates=False)
        assert r_duplicate["reward"] == 0.0, f"Duplicate SQL detected: {r_duplicate}"

        print("All 5 sqlite_executor sanity checks passed.")