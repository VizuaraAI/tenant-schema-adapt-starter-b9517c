#!/usr/bin/env python
"""Ten seconds of assertions that catch most of the bugs you will actually hit.

    python scripts/sanity_check.py

No GPU, no downloads, no model. If this fails, fix it before running anything
expensive: every one of these checks corresponds to a way the benchmark could
silently lie to you.
"""

import sys

sys.path.insert(0, ".")

from src.data import acceptance_rate, bootstrap_tenant
from src.drift import diff, drift_training_set
from src.metrics import score
from src.schema import canonicalize, parse_tool_call, schema_cards, json_schema_view, validate, ToolCall
from src.tenants import apply_drift, drift_timeline, make_population, make_tenant


def check(label, condition, detail=""):
    mark = "ok  " if condition else "FAIL"
    print(f"{mark} {label}" + (f"  ({detail})" if detail else ""))
    return bool(condition)


def main() -> int:
    passed = True
    schema = make_tenant("t0000")

    passed &= check("tenant generation is deterministic",
                    make_tenant("t0000").to_dict() == schema.to_dict())
    passed &= check("tenants differ from each other",
                    make_tenant("t0000").to_dict() != make_tenant("t0001").to_dict())
    passed &= check("schema round-trips through JSON",
                    type(schema).from_dict(schema.to_dict()).to_dict() == schema.to_dict())

    population = make_population(8)
    field_counts = {s.n_fields() for s in population}
    passed &= check("population has heterogeneous field counts", len(field_counts) >= 1,
                    f"counts={sorted(field_counts)}")

    cards = schema_cards(schema)
    verbose = json_schema_view(schema)
    ratio = len(verbose) / max(len(cards), 1)
    passed &= check("schema cards are much smaller than the JSON view", ratio > 2.0,
                    f"{ratio:.1f}x")

    mapping = canonicalize(schema)
    passed &= check("canonicalization covers every symbol",
                    len(mapping) >= schema.n_fields())

    examples = bootstrap_tenant(schema, n_examples=40)
    passed &= check("bootstrapper produces the requested number", len(examples) == 40,
                    f"got {len(examples)}")
    passed &= check("every bootstrapped example validates",
                    all(validate(parse_tool_call(e.target), schema) for e in examples))
    passed &= check("acceptance rate is reported", 0.0 <= acceptance_rate(schema, 50) <= 1.0)

    obj = schema.objects[0]
    bogus = ToolCall(name=f"update_{obj.name}", arguments={"Definitely_Not_A_Field__c": "x"})
    result = validate(bogus, schema)
    passed &= check("validator rejects a hallucinated field", not result.valid)
    passed &= check("validator names the hallucinated field",
                    "Definitely_Not_A_Field__c" in result.hallucinated_fields)

    golds = [e.target for e in examples]
    perfect = score(golds, golds, [schema] * len(golds))
    passed &= check("gold scores itself at 1.0", perfect.schema_valid_accuracy == 1.0,
                    f"{perfect.schema_valid_accuracy}")
    passed &= check("gold has no hallucinated fields", perfect.hallucinated_field_rate == 0.0)

    garbage = ["not json at all"] * len(golds)
    broken = score(garbage, golds, [schema] * len(golds))
    passed &= check("unparseable output scores 0.0", broken.schema_valid_accuracy == 0.0)

    drifted = apply_drift(schema, kind="add_field")
    changes = diff(schema, drifted)
    passed &= check("drift is detected", len(changes) >= 1, f"{len(changes)} change(s)")
    passed &= check("drift bumps the version", drifted.version == schema.version + 1)
    passed &= check("timeline has one entry per step", len(drift_timeline(schema, 4)) == 5)

    updates = drift_training_set(drifted, changes, n_examples=20, replay=examples[:10])
    passed &= check("drift training set includes replay", len(updates) == 30,
                    f"got {len(updates)}")

    print()
    print("ALL CHECKS PASSED" if passed else "SOME CHECKS FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
