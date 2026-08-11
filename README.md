# tenant-schema-adapt-starter

Starter code for **TASA: Tenant-Aware Schema Adaptation**, a research project on
making small language models call tools correctly against a CRM schema that is
private to one tenant and keeps changing.

Author: Gaurav, Vizuara SLM Bootcamp.

## The problem in one paragraph

Most tool-calling research assumes a fixed, modest, shared tool inventory. CRM
breaks that assumption harder than anything else: every organization defines its
own custom objects, its own custom fields and its own picklist semantics, often
thousands of them, and an administrator can add a field on a Tuesday afternoon
without telling anyone. Recent work argues you should adapt the tool schema to
the small model rather than the model to the tools. This project takes that idea
to the case where the schema is a private, per-tenant, drifting artifact, and
asks the three questions the literature has not settled: how do you learn a
per-tenant adapter from a few hundred examples (cold start), how do you compose
org-level, team-level and user-level adaptations (composition), and what happens
when the schema changes mid-deployment (drift)?

## What is in here

```
src/schema.py       tenant schemas, canonicalization, compact schema cards, the validator
src/tenants.py      procedural generation of a multi-tenant population, plus a drift timeline
src/data.py         schema-grounded synthetic supervision, filtered by the validator
src/metrics.py      every number the paper's results table reports
src/baselines.py    the training-free comparisons: full prompt, BM25 retrieval, compression
src/model.py        frozen base model, hierarchical LoRA adapters, weighted composition
src/drift.py        schema diffing, the training-free refresh, the orthogonal update
src/train.py        train one adapter at one level
src/eval.py         evaluate one method, print one table row
configs/default.yaml
scripts/            baseline sweep, adapter sweep, drift study, sanity check
experiments/log_template.md
```

No data files are committed. The tenant population is generated procedurally
and is bit-identical on every machine; the public corpora download on demand.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install pyyaml                    # enough for everything below
pip install -r requirements.txt       # add torch/transformers/peft when you train
```

## The first three things to run

**1. Prove the plumbing works (10 seconds, no GPU).**

```bash
python scripts/sanity_check.py
```

Eighteen assertions covering determinism, schema round-tripping, the validator,
the metrics and the drift timeline. Everything else in the repo assumes these
hold.

**2. Look at what a tenant actually is (no GPU).**

```bash
python -c "
from src.tenants import make_tenant
from src.schema import schema_cards, json_schema_view
s = make_tenant('t0000')
print(schema_cards(s))
print('card chars:', len(schema_cards(s)), 'json chars:', len(json_schema_view(s)))
"
```

That ratio, roughly four to one, is the token argument for schema cards. It is
also your first ablation.

**3. Run the metric pipeline end to end without a model (no GPU).**

```bash
python -m src.eval --method full_cards --tenants t0000 t0001 --dry-run
python -m src.eval --method full_cards --tenants t0000 --drift-step 3 --dry-run
```

The first command scores the gold targets against themselves and should print
1.0 everywhere. The second scores those same gold targets against the schema
*after* four administrator edits, and accuracy drops while the
hallucinated-field rate rises. Nothing was learned and nothing was forgotten:
the schema simply moved underneath the calls. That is the whole problem, visible
in one command.

## Then, with a GPU

```bash
# baselines first, so you know what you have to beat
CONFIG=configs/default.yaml bash scripts/run_baselines.sh

# one org adapter per tenant
N_TENANTS=8 bash scripts/train_org_adapters.sh

# the adapted system
python -m src.eval --method tasa --tenants t0000 t0001 t0002

# recovery after an administrator edits the schema
TENANT=t0000 bash scripts/run_drift_study.sh
```

Every run appends a row to `runs/results/results.jsonl`. Those rows map
one-to-one onto the rows of the paper's results table, and
`experiments/log_template.md` is where you record what you changed and why.

## Things worth knowing before you start

- **The validator is the load-bearing component.** Synthetic supervision is only
  safe because every generated call is type-checked against the tenant schema
  before it enters the training set. If you weaken the validator, you will train
  on hallucinations and the numbers will look great and mean nothing.
- **`--dry-run` is not a toy.** It is how you separate a metric bug from a model
  failure. Use it every time you change `metrics.py` or `drift.py`.
- **Templates stand in for a teacher model** in `data.py` so the repo runs
  offline on day one. Swap in a real teacher via the `teacher_fn` argument; the
  validator filter and everything downstream stay the same.
- **Seen and unseen tenants must stay separated.** An unseen tenant may never
  contribute training data to any adapter. This is the tool-calling counterpart
  of Spider's cross-database split, and it is the number reviewers will care
  about most.
