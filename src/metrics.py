"""Metrics. These map one-to-one onto the columns of the paper's results table.

Keep this file honest: every number the paper reports should come from a
function here, and every function here should be covered by an assertion in
`tests/test_metrics.py` before you trust a single run.
"""

from __future__ import annotations

from dataclasses import dataclass

from .schema import TenantSchema, ToolCall, parse_tool_call, validate


@dataclass
class Scores:
    n: int
    parse_rate: float
    tool_name_accuracy: float
    argument_f1: float
    schema_valid_accuracy: float
    exact_match: float
    hallucinated_field_rate: float

    def as_row(self) -> dict[str, float]:
        return {
            "n": self.n,
            "parse_rate": round(self.parse_rate, 4),
            "tool_name_accuracy": round(self.tool_name_accuracy, 4),
            "argument_f1": round(self.argument_f1, 4),
            "schema_valid_accuracy": round(self.schema_valid_accuracy, 4),
            "exact_match": round(self.exact_match, 4),
            "hallucinated_field_rate": round(self.hallucinated_field_rate, 4),
        }


def argument_f1(pred: ToolCall, gold: ToolCall) -> float:
    """F1 over (field, value) pairs. Values are compared as strings."""
    pred_pairs = {(k, str(v)) for k, v in pred.arguments.items()}
    gold_pairs = {(k, str(v)) for k, v in gold.arguments.items()}
    if not pred_pairs and not gold_pairs:
        return 1.0
    overlap = len(pred_pairs & gold_pairs)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_pairs)
    recall = overlap / len(gold_pairs)
    return 2 * precision * recall / (precision + recall)


def score(
    predictions: list[str],
    golds: list[str],
    schemas: list[TenantSchema],
) -> Scores:
    """Score a batch. `schemas[i]` is the LIVE schema for prediction i.

    Passing the live (post-drift) schema is deliberate: a call that was valid
    yesterday can be invalid today, and that is exactly what the drift
    experiments are measuring.
    """
    if not (len(predictions) == len(golds) == len(schemas)):
        raise ValueError("predictions, golds and schemas must be the same length")

    n = len(predictions)
    if n == 0:
        return Scores(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    parsed = 0
    name_hits = 0
    f1_total = 0.0
    valid = 0
    exact = 0
    calls_with_hallucination = 0

    for raw_pred, raw_gold, schema in zip(predictions, golds, schemas):
        gold = parse_tool_call(raw_gold)
        if gold is None:
            raise ValueError(f"gold target is not parseable: {raw_gold!r}")
        pred = parse_tool_call(raw_pred)
        if pred is None:
            continue

        parsed += 1
        if pred.name == gold.name:
            name_hits += 1
        f1_total += argument_f1(pred, gold)

        result = validate(pred, schema)
        if result.valid and pred.name == gold.name:
            valid += 1
        if result.hallucinated_fields:
            calls_with_hallucination += 1
        if pred.to_json() == gold.to_json():
            exact += 1

    return Scores(
        n=n,
        parse_rate=parsed / n,
        tool_name_accuracy=name_hits / n,
        argument_f1=f1_total / n,
        schema_valid_accuracy=valid / n,
        exact_match=exact / n,
        hallucinated_field_rate=calls_with_hallucination / n,
    )


def forgetting(pre_drift: float, post_drift: float) -> float:
    """Drop on unchanged fields after a schema edit. Lower is better."""
    return pre_drift - post_drift
