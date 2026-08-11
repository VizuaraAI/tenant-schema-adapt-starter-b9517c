"""Evaluate a method on one or more tenants.

    python -m src.eval --method full_cards --tenants t0000 t0001 --dry-run
    python -m src.eval --method tasa --tenants t0000 --drift-step 1

Methods:
  full_json    every object rendered as an OpenAI-style function definition
  full_cards   every object rendered as a compact schema card
  retrieval    BM25 over per-object cards, top-k in the prompt
  compressed   cards truncated to the first N fields
  tasa         composed org / team / user adapters, cards in the prompt

`--dry-run` scores the gold targets against themselves, which sounds useless
but is not: it proves the metric plumbing, the validator and the drift logic
agree with each other before you spend a GPU-hour on them.
"""

from __future__ import annotations

import argparse
import json
import os

from .baselines import BM25Retriever, compressed_schema_prompt, full_schema_prompt, retrieved_schema_prompt
from .data import PROMPT_TEMPLATE, bootstrap_tenant
from .drift import diff
from .metrics import score
from .model import compose, generate, load_base, plan_for_tenant
from .schema import TenantSchema, schema_cards
from .tenants import drift_timeline, make_tenant
from .utils import append_result, load_config, print_table, set_seed

METHODS = ("full_json", "full_cards", "retrieval", "compressed", "tasa")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a method on tenant schemas.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--method", default="full_cards", choices=METHODS)
    parser.add_argument("--tenants", nargs="+", default=["t0000"])
    parser.add_argument("--drift-step", type=int, default=0,
                        help="0 is the original schema; higher values apply that many admin edits")
    parser.add_argument("--n-eval", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--out", default=None)
    parser.add_argument("--dry-run", action="store_true", help="score gold against gold, no model")
    return parser


def build_prompt(method: str, schema: TenantSchema, utterance: str, retriever, top_k: int) -> str:
    if method == "retrieval":
        return retrieved_schema_prompt(schema, utterance, retriever, top_k=top_k)
    if method == "compressed":
        return compressed_schema_prompt(schema, utterance)
    if method == "full_json":
        return full_schema_prompt(schema, utterance, style="json")
    # full_cards and tasa share the same compact prompt; they differ in the weights.
    return PROMPT_TEMPLATE.format(cards=schema_cards(schema), utterance=utterance)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    n_eval = args.n_eval if args.n_eval is not None else cfg["eval"]["n_eval_examples"]
    out_path = args.out or os.path.join(cfg["paths"]["results_root"], "results.jsonl")

    model = tokenizer = None
    rows = []

    for tenant_id in args.tenants:
        base_schema = make_tenant(tenant_id, n_custom=cfg["data"]["n_custom_fields"])
        schemas = drift_timeline(base_schema, cfg["drift"]["n_steps"])
        step = min(args.drift_step, len(schemas) - 1)
        live_schema = schemas[step]

        # Examples are written against the ORIGINAL schema; they are scored
        # against the LIVE one. That gap is the whole drift experiment.
        examples = bootstrap_tenant(base_schema, n_examples=n_eval, seed=cfg["seed"] + 1)
        retriever = BM25Retriever(live_schema) if args.method == "retrieval" else None
        prompts = [build_prompt(args.method, live_schema, e.utterance, retriever, args.top_k)
                   for e in examples]
        golds = [e.target for e in examples]

        if args.dry_run:
            predictions = list(golds)
        else:
            if model is None:
                model, tokenizer = load_base(cfg["model"]["name"], dtype=cfg["model"]["dtype"])
                if args.method == "tasa":
                    plan = plan_for_tenant(cfg["paths"]["adapter_root"], tenant_id,
                                           rank=cfg["adapter"]["rank"])
                    model = compose(model, plan)
            predictions = generate(model, tokenizer, prompts,
                                   max_new_tokens=cfg["eval"]["max_new_tokens"],
                                   batch_size=cfg["eval"]["batch_size"])

        scores = score(predictions, golds, [live_schema] * len(golds))
        changes = diff(base_schema, live_schema)
        row = {
            "method": args.method,
            "tenant": tenant_id,
            "drift_step": step,
            "schema_fields": live_schema.n_fields(),
            "n_changes": len(changes),
            "mean_prompt_chars": round(sum(len(p) for p in prompts) / max(len(prompts), 1), 1),
            **scores.as_row(),
        }
        rows.append(row)
        append_result(out_path, row)

    print_table(rows, ["method", "tenant", "drift_step", "schema_valid_accuracy",
                       "tool_name_accuracy", "argument_f1", "hallucinated_field_rate",
                       "mean_prompt_chars"])
    print(f"\nAppended {len(rows)} row(s) to {out_path}")
    if args.dry_run:
        print("Dry run: predictions were the gold targets, so accuracy near 1.0 is expected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
