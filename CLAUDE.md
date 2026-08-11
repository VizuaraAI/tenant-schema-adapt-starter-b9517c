# CLAUDE.md

Instructions for the coding agent working in this repository with Gaurav.

## What this project is

A research project, not a product. The deliverable is a paper: **TASA,
Tenant-Aware Schema Adaptation**, on tool calling with small language models
against per-tenant CRM schemas that drift. Target venue is a top workshop at a
major ML conference; the timeline is eight weeks of self-paced work.

The three open questions the project attacks, in priority order:

1. **Cold start.** Can a per-tenant adapter be learned from a few hundred
   examples, or from schema metadata alone when there are no logs at all?
2. **Composition.** Can org-level, team-level and user-level adaptations be
   composed at serving time instead of trained jointly?
3. **Drift.** When an administrator adds or renames a field mid-deployment, can
   the system recover in minutes with a targeted low-rank update instead of a
   full retrain, without forgetting the rest of the schema?

The serving side of multi-tenancy is a solved problem (S-LoRA, Punica). Do not
spend time there. The contribution is on the learning side.

## Layout

```
src/schema.py       TenantSchema, Field, CrmObject, canonicalization, schema cards, validate()
src/tenants.py      make_tenant(), make_population(), apply_drift(), drift_timeline()
src/data.py         bootstrap_tenant(): schema-grounded synthetic supervision
src/metrics.py      score() -> Scores; the columns of the paper's results table
src/baselines.py    full_schema_prompt, BM25Retriever, compressed_schema_prompt
src/model.py        load_base(), attach_new_adapter(), plan_for_tenant(), compose()
src/drift.py        diff(), refresh_cards(), drift_training_set(), orthogonality_penalty()
src/train.py        CLI: one adapter, one level
src/eval.py         CLI: one method, one row
scripts/sanity_check.py   fast assertions, no GPU
configs/default.yaml
experiments/log_template.md
```

## Conventions

- **Heavy imports go inside functions.** `torch`, `transformers`, `peft` and
  `datasets` are imported lazily so that `schema.py`, `tenants.py`, `data.py`,
  `metrics.py` and `baselines.py` stay importable in under a second on a laptop
  with no GPU. Keep it that way: the fast loop is what makes the benchmark work
  tractable.
- **Every number in the paper comes from a function in `metrics.py`.** If you
  need a new number, add a function there and a check for it in
  `scripts/sanity_check.py`. Do not compute metrics inline in `eval.py`.
- **The validator is authoritative.** A tool call is correct only if
  `validate(call, live_schema)` returns valid. Never relax it to make a number
  look better; if it is wrong, fix it and say so in the experiment log.
- **Determinism.** Tenant generation and drift are seeded from the tenant id, so
  `make_tenant("t0007")` is identical everywhere. Do not introduce unseeded
  randomness into anything that defines the benchmark.
- **Results are append-only JSONL** in `runs/results/results.jsonl`, one row per
  (method, tenant, drift step). Never overwrite; the history is the record.
- Type hints on public functions, dataclasses for structured values, no
  single-letter names outside comprehensions, docstrings that say why rather
  than what.
- No em dashes in prose. Use commas, colons, parentheses or semicolons.

## How to work with Gaurav

- He is on the SLM Bootcamp track and is doing this alongside other commitments.
  Prefer small, runnable, reviewable changes over large refactors.
- When adding an experiment, add the script and the log row together. An
  experiment that is not logged did not happen.
- When a result surprises you, suspect the harness before the model. Run
  `python scripts/sanity_check.py` and the `--dry-run` evals first.
- If a baseline beats the method, say so plainly. A well-tuned retrieval
  baseline beating a learned adapter is a publishable finding, not a failure.

## Next steps, in order

1. **Strengthen the benchmark.** Right now the utterance templates in `data.py`
   are mechanical. Wire a real teacher model behind the `teacher_fn` hook and
   check the validator acceptance rate; report it as a diagnostic.
2. **Get the baselines honest.** Run `scripts/run_baselines.sh` with a real
   model and record the numbers. Add a dense retriever alongside BM25 and a real
   prompt compressor alongside the truncation stand-in. Do not train anything
   until these numbers exist.
3. **Train the first org adapters** with `scripts/train_org_adapters.sh` and
   compare against the baselines on seen and unseen tenants.
4. **Cold-start curve.** Sweep `--n-examples` over {50, 100, 200, 300, 500} and
   find the elbow. This is the most practically useful plot in the paper.
5. **Composition.** Implement team and user adapters, then compare uniform
   summation, LoraHub-style gradient-free weight search, and a learned router.
   Expect the differences to be small; report them honestly either way.
6. **Drift.** Run `scripts/run_drift_study.sh`, then implement the orthogonal
   update path (`--orthogonal`) with a replay buffer and measure both post-drift
   accuracy on changed fields and retained accuracy on unchanged fields.
7. **External validity.** Move a subset of experiments onto CRMArena so the
   claims are not only about synthetic tenants, and check on the Berkeley
   Function Calling Leaderboard that specialization has not destroyed general
   tool-calling competence.

## Things not to do

- Do not add a web UI, a serving layer, or a Docker setup. None of it goes in
  the paper.
- Do not commit datasets or model weights.
- Do not silently change the tenant generation logic once experiments have
  started. If it must change, bump a version in `tenants.py` and rerun the
  affected rows.
