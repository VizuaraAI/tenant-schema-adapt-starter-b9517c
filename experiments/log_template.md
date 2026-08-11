# Experiment log

One row per run. The rows here map directly onto the rows of the paper's
results tables, so that when you write the paper you are transcribing, not
reconstructing. Copy the block at the bottom for each new experiment.

Rule: an experiment that is not logged did not happen. Including the ones that
failed, especially the ones that failed.

---

## Table 1: main results

Fill this in from `runs/results/results.jsonl`. Rows map to the paper's Table 1.

| # | Date | Method | Base model | Adapter | Tenants (seen/unseen) | Schema-valid acc. seen | Schema-valid acc. unseen | Hallucinated fields | Prompt tokens | p95 latency (ms) | Commit | Notes |
|---|------|--------|-----------|---------|----------------------|------------------------|--------------------------|---------------------|---------------|------------------|--------|-------|
| 1 |      | full_json | | none | | | | | | | | |
| 2 |      | full_cards | | none | | | | | | | | |
| 3 |      | retrieval (top-k) | | none | | | | | | | | |
| 4 |      | compressed | | none | | | | | | | | |
| 5 |      | single shared LoRA | | r=8 | | | | | | | | |
| 6 |      | tasa, org only | | r=8 | | | | | | | | |
| 7 |      | tasa, org + team | | r=8 | | | | | | | | |
| 8 |      | tasa, full hierarchy | | r=8 | | | | | | | | |
| 9 |      | per-tenant full FT | | full | | | | | | | | |

## Table 2: ablations

| # | Date | Axis | Setting | Schema-valid acc. | Δ vs full | Post-drift acc. | Commit | Notes |
|---|------|------|---------|-------------------|-----------|-----------------|--------|-------|
| 1 |      | canonicalization | cards off (raw JSON) | | | | | |
| 2 |      | canonicalization | alias table off | | | | | |
| 3 |      | bootstrapping | 50 examples | | | | | |
| 4 |      | bootstrapping | validator filter off | | | | | |
| 5 |      | composition | uniform sum | | | | | |
| 6 |      | composition | gradient-free search | | | | | |
| 7 |      | adapter rank | r = 4 | | | | | |
| 8 |      | adapter rank | r = 32 | | | | | |
| 9 |      | drift path | training-free only | | | | | |
| 10 |     | drift path | unconstrained update | | | | | |
| 11 |     | base model | 0.5B | | | | | |
| 12 |     | base model | 3B | | | | | |

## Cold-start curve (figure)

| Examples per tenant | Schema-valid acc. (unseen) | GPU-minutes per adapter | Date | Commit |
|---------------------|----------------------------|-------------------------|------|--------|
| 0 (metadata only) | | | | |
| 50 | | | | |
| 100 | | | | |
| 200 | | | | |
| 300 | | | | |
| 500 | | | | |

## Drift timeline (figure, panel b)

| Drift step | Edit kind | Method | Acc. on changed fields | Acc. retained on unchanged fields | Wall-clock to recover | Date |
|------------|-----------|--------|------------------------|-----------------------------------|-----------------------|------|
| 0 (pre-drift) | none | | | | | |
| 1 | add_field | | | | | |
| 2 | rename_field | | | | | |
| 3 | extend_picklist | | | | | |
| 4 | make_required | | | | | |

---

## Run block, copy per experiment

### Run NN, YYYY-MM-DD

- **Question.** What am I trying to find out? One sentence. If you cannot write
  it, do not start the run.
- **Hypothesis.** What do I expect, and roughly how big? Write the number down
  before you look.
- **Command.**
  ```bash
  ```
- **Config diff from `configs/default.yaml`.**
- **Commit.**
- **Result.** The numbers, and which table row they fill.
- **Verdict.** Confirmed / refuted / inconclusive. Be willing to write refuted.
- **What surprised me.** The most valuable line in this template. Surprises are
  where the paper's actual contribution usually hides.
- **Next.** The single next run this implies.
