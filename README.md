# Signal Density × Optimizer Geometry in Post-Training (Text-to-SQL)

An independent post-training research project investigating two coupled questions on the **BIRD Text-to-SQL** benchmark (`Qwen3.5-4B` student, `Qwen3.5-32B` teacher):

1. **Signal Density:** How much feedback density is actually needed to solve long-horizon credit assignment in single-turn SQL generation—Binary RLVR, programmatic CTE process rewards + reference-anchored rubric judging, or per-token On-Policy Distillation (OPD)?
2. **Optimizer Geometry:** Do orthogonalized optimizers (`Muon` / `Hopper`) hit an entropy floor in RL simply because binary outcome rewards have too low a signal-to-noise ratio—and does increasing signal density unlock their convergence advantage over `AdamW`?

---

## Motivation & Design Trade-offs

### 1. Why Single-Turn Text-to-SQL (BIRD) Is Still a Frontier Testbed
* **Credit assignment is the core bottleneck:** Outside of distributed systems and infra, the hardest open problem in post-training RL is *long-horizon credit assignment*. Even in a single-turn setting, assigning credit to intermediate reasoning/execution steps is mathematically analogous—and directly extensible—to assigning credit across turns in multi-turn agentic RL, without the confounding variance of multi-turn environment harnesses.
* **Outcome rewards vs. programmatic process rewards:** Real-world data engineers rarely write a monolithic SQL query in one shot; they break complex logic into small intermediate tables and verify each piece. Modeling queries as Common Table Expressions (`WITH c1 AS (...), c2 AS (...) SELECT ...`) turns that workflow into a clean testbed for **outcome rewards vs. stepwise process rewards** using deterministic, zero-cost local SQLite execution.
* **Active 4B frontier:** 4B models are actively competitive on the BIRD Single Trained Model Track (~75–77% Test EX), while still leaving a ~15-point gap to human performance (92.96%).

### 2. Deliberate Engineering & Resource Trade-offs
* **Boring, dense architecture by design (`Qwen3.5-4B`):** MoE models introduce severe orthogonal systems headaches in RL—most notably discrete router divergence between trainer and inference engines (requiring Rollout Routing Replay). Keeping the policy a dense 4B model eliminates routing noise so we can cleanly isolate signal-density and optimizer dynamics; architecture ablations are intentionally parked for later work.
* **LLM-generated vs. human-annotated rubrics:** Because this is a resource-constrained independent study, we generate reference-anchored rubrics offline using a 32B teacher + gold SQL rather than human annotators. Comparing LLM-generated rubrics against expert human-annotated rubrics (e.g., as explored in Snorkel's *Training Agents for Professional Work When Success Is Rare*) is an important data-efficiency question in its own right and a natural extension of this setup.
* **Reward hacking & judge reliability as a first-class concern:** Moving beyond pure binary execution rewards immediately opens the door to Goodhart's Law—policies exploiting rubric loopholes or judge biases. Treating observability (tracking training rubric scores against held-out SQLite execution accuracy and auditing disagreement samples) as part of the core loop is essential; our lightweight W&B diagnostic suite is detailed in Phase 1 below.

### 3. Explicit Scope Boundary
* **In Scope:** Training-time weight capability, Pass@1 execution accuracy, stepwise credit assignment, reward-hacking diagnostics, and optimizer dynamics.
* **Out of Scope:** Test-time scaling (majority voting / pivot tournaments), FP4 serving quantization, MoE routing replay, and multi-turn agent harnesses.

---

## The 3-Level Signal Density Ladder

| Level | Method | Advantage Granularity | Role in Study |
| :--- | :--- | :--- | :--- |
| **1. Sparse** | **Binary RLVR** | Constant scalar across all $T$ tokens (final SQLite EX match) | Baseline; exposes zero-variance groups & optimizer entropy floor |
| **2. Medium** | **Span-Masked CTE RL + Rubric Judge** | Piecewise-constant per CTE span ($S_1, \dots, S_K$) via local SQLite checks + cross-family Reference-Anchored Rubric Judge | Tests if programmatic + rubric partial credit solves credit assignment without a live teacher |
| **3. Dense** | **On-Policy Distillation (OPD)** | Per-token reverse-KL advantage at every token $t$ against `Qwen3.5-32B` logprobs | Upper bound on signal density; tests RL vs. distillation trade-offs |

---

## Plan of Attack 😈

### Phase 0: Data Hygiene & Numerical Precision Lock
* **Models:** `Qwen3.5-4B` (policy/student), `Qwen3.5-32B` (offline rubric generator & online OPD teacher), separate model family (e.g., `Gemma-3-12B-IT` or API judge) for online rubric grading to avoid self-preference bias.
* **Pass-Rate Filtering:** Run 8 rollouts per BIRD training prompt with the base `Qwen3.5-4B` model and retain only prompts with **1/8 to 7/8** pass rates (discarding trivial 8/8 and impossible 0/8 prompts so GRPO advantages do not collapse).
* **Offline Rubric Generation:** Generate and freeze a 3–4 item binary checklist (**Essential**, **Important**, **Pitfall** penalties) per prompt using `(question, schema, gold_sql)` with `Qwen3.5-32B`.
* **Precision Lock:** Cast `lm_head` (sampler logits) and RoPE to **FP32** across both trainer and rollout engine from day one to prevent BF16 rounding floors from masking small policy updates.

### Phase 1: Signal Density & Reward-Hacking Prototyping (`AdamW` Only)
* Implement and compare all three rungs of the Signal Density Ladder using `AdamW` on top of Hugging Face `trl` (`GRPOTrainer` + vLLM).
* **W&B Anti-Hacking Diagnostics (logged every eval step):**
  1. **Goodhart Gap:** Training Rubric Score vs. Held-Out **BIRD Mini-Dev (500 SQLite)** Execution Accuracy (EX).
  2. **Signal Health:** `% groups retained` (non-zero variance groups per batch).
  3. **Structural Gaming:** Mean completion length and mean CTE count per rollout.
  4. **Disagreement Table:** 10 sampled rollouts per checkpoint where `Rubric Score = High` but `SQLite EX = 0` (and vice versa) for rapid manual inspection.

### Phase 2: Optimizer Geometry × Signal Density (`AdamW` vs. `Muon` vs. `Hopper`)
* Hold the Phase 1 data, precision lock, and reward functions fixed.
* Run `AdamW`, `Muon`, and `Hopper` across the three signal density rungs.
* Track policy entropy, singular-value spectra / update norms, and Pass@1 convergence speed to determine the exact signal-density threshold where orthogonalized optimizers outperform `AdamW` without collapsing to an entropy floor.

### Phase 3 (Stretch): Lightweight 1-Step Execution Repair
* Extend the winning single-turn checkpoint with a single local SQLite error-feedback turn (generate SQL $\rightarrow$ execute $\rightarrow$ feed syntax/empty-table error back once) to test transfer to minimal multi-turn repair.

---

## Minimal Repo Layout

```text
sql-signal-density/
├── README.md
├── configs/
│   ├── phase1_rlvr_adamw.yaml          # Binary RLVR baseline
│   ├── phase1_cte_rubric_adamw.yaml    # Span-masked CTE + Rubric Judge
│   ├── phase1_opd_adamw.yaml           # Per-token OPD (Qwen3.5-32B teacher)
│   └── phase2_optimizers.yaml          # AdamW / Muon / Hopper sweeps
├── data/
│   ├── filter_bird_passrate.py         # 1-7/8 pass-rate filter on BIRD train
│   └── generate_rubrics.py             # Offline 32B rubric generation (JSONL)
├── sql_env/
│   ├── sqlite_executor.py              # Sandboxed sqlite3 runner with strict timeout
│   ├── cte_parser.py                   # sqlglot CTE splitter & token-span mapper
│   ├── rubric_judge.py                 # Async cross-family binary rubric client
│   └── reward_router.py                # Combines SQLite EX + CTE checks + Rubric
├── trainers/
│   ├── custom_grpo_trainer.py          # Subclasses trl.GRPOTrainer (span-masked advantages, OPD loss, FP32 head/RoPE)
│   └── optimizers.py                   # Phase 2 registry (AdamW, Muon, Hopper)
├── eval/
│   └── eval_bird_minidev.py            # Pass@1 Execution Accuracy + W&B Disagreement Table
└── train.py                            # Main entrypoint