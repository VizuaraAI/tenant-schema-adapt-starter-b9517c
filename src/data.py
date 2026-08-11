"""Building training and evaluation data for tenant-specific adaptation.

Two sources:

1. `bootstrap_tenant` : schema-grounded synthetic examples. Templates stand in
   for a teacher model so the repo runs offline on day one. Swap in a real
   teacher (`teacher_fn`) once you have API access; the validator filter and
   the rest of the pipeline stay the same.
2. `load_public_toolcalls` : public function-calling corpora used to train the
   shared base adapter. Downloads on demand, nothing is vendored.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from typing import Callable, Iterable

from .schema import CrmObject, Field, TenantSchema, ToolCall, schema_cards, validate

PROMPT_TEMPLATE = """You are a CRM assistant. Emit exactly one tool call as JSON.

Available objects and fields:
{cards}

Request: {utterance}
Tool call:"""


@dataclass
class Example:
    tenant_id: str
    schema_version: int
    utterance: str
    prompt: str
    target: str
    object_name: str

    def to_json(self) -> str:
        return json.dumps(asdict(self))


# --------------------------------------------------------------------------
# Utterance templates, one per field type
# --------------------------------------------------------------------------

_TEMPLATES: dict[str, tuple[str, ...]] = {
    "string": ("set the {label} on the {obj} to {value}", "change {label} to {value} for this {obj}"),
    "number": ("update the {label} on this {obj} to {value}", "bump {label} to {value}"),
    "boolean": ("mark this {obj} as {label}", "flip the {label} flag on the {obj}"),
    "date": ("push the {label} on this {obj} out to {value}", "set {label} to {value}"),
    "picklist": ("move this {obj} to {value}", "set its {label} to {value}", "this {obj} is {value} now"),
    "reference": ("reassign the {label} on this {obj}", "hand this {obj} over to another owner"),
}

_SAMPLE_STRINGS = ("Acme Corp", "Northwind Traders", "Globex", "Initech", "Umbra Labs")
_SAMPLE_DATES = ("2026-03-31", "2026-06-30", "2026-09-30", "2026-12-31")


def _humanize(name: str) -> str:
    base = name.replace("__c", "").replace("_", " ").strip()
    return base.lower()


def _sample_value(fld: Field, rng: random.Random):
    if fld.type == "picklist":
        return rng.choice(fld.picklist)
    if fld.type == "number":
        return rng.choice([1000, 25000, 120000, 750000])
    if fld.type == "boolean":
        return True
    if fld.type == "date":
        return rng.choice(_SAMPLE_DATES)
    if fld.type == "reference":
        return f"{fld.references or 'Record'}-{rng.randint(1000, 9999)}"
    return rng.choice(_SAMPLE_STRINGS)


def _template_example(
    schema: TenantSchema, obj: CrmObject, fld: Field, rng: random.Random
) -> tuple[str, ToolCall]:
    value = _sample_value(fld, rng)
    template = rng.choice(_TEMPLATES[fld.type])
    utterance = template.format(label=_humanize(fld.name), obj=obj.label or obj.name, value=value)
    arguments = {fld.name: value}
    # Required fields must always be present or the validator rejects the call.
    for required in obj.fields:
        if required.required and required.name not in arguments:
            arguments[required.name] = _sample_value(required, rng)
    return utterance, ToolCall(name=f"update_{obj.name}", arguments=arguments)


def bootstrap_tenant(
    schema: TenantSchema,
    n_examples: int = 300,
    seed: int = 0,
    max_card_fields: int | None = None,
    teacher_fn: Callable[[TenantSchema, CrmObject, Field], tuple[str, ToolCall]] | None = None,
) -> list[Example]:
    """Generate schema-grounded examples, keeping only the ones that validate.

    `teacher_fn` lets you plug a real LLM in place of the templates. Its output
    goes through exactly the same validator, which is the point: the filter is
    what makes synthetic supervision safe to train on.
    """
    rng = random.Random(seed)
    cards = schema_cards(schema, max_fields=max_card_fields)
    kept: list[Example] = []
    attempts = 0
    max_attempts = n_examples * 6

    while len(kept) < n_examples and attempts < max_attempts:
        attempts += 1
        obj = rng.choice(schema.objects)
        fld = rng.choice(obj.fields)
        if teacher_fn is not None:
            utterance, call = teacher_fn(schema, obj, fld)
        else:
            utterance, call = _template_example(schema, obj, fld, rng)

        if not validate(call, schema):
            continue

        kept.append(
            Example(
                tenant_id=schema.tenant_id,
                schema_version=schema.version,
                utterance=utterance,
                prompt=PROMPT_TEMPLATE.format(cards=cards, utterance=utterance),
                target=call.to_json(),
                object_name=obj.name,
            )
        )

    return kept


def acceptance_rate(schema: TenantSchema, n_trials: int = 200, seed: int = 0) -> float:
    """Diagnostic reported in the paper: what fraction of proposals validate."""
    rng = random.Random(seed)
    accepted = 0
    for _ in range(n_trials):
        obj = rng.choice(schema.objects)
        fld = rng.choice(obj.fields)
        _, call = _template_example(schema, obj, fld, rng)
        accepted += int(bool(validate(call, schema)))
    return accepted / max(n_trials, 1)


def write_jsonl(examples: Iterable[Example], path: str) -> int:
    count = 0
    with open(path, "w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(example.to_json() + "\n")
            count += 1
    return count


def read_jsonl(path: str) -> list[Example]:
    examples = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                examples.append(Example(**json.loads(line)))
    return examples


def load_public_toolcalls(name: str = "Salesforce/xlam-function-calling-60k", split: str = "train"):
    """Public function-calling data for the shared base adapter.

    Downloaded on demand. Some of these datasets are gated on the Hugging Face
    Hub and need `huggingface-cli login` first; the error message will say so.
    """
    from datasets import load_dataset  # imported lazily: heavy dependency

    return load_dataset(name, split=split)
