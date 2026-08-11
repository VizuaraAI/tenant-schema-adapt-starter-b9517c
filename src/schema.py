"""Tenant CRM schema: representation, canonicalization, schema cards, validation.

This is the heart of the project. Everything else (data generation, training,
evaluation, drift) is written against the small set of types defined here, so
read this file first.

A tenant schema is a set of objects (Account, Opportunity, a custom object like
Deal_Review__c), each with fields. A field has a type, a cardinality, optional
picklist values, and a required flag. The model never sees this raw structure:
it sees a "schema card", a compact rendering that is cheap in tokens and easy
for a small model to attend to.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field as dc_field
from typing import Any, Iterable

FIELD_TYPES = ("string", "number", "boolean", "date", "picklist", "reference")


@dataclass(frozen=True)
class Field:
    name: str
    type: str
    required: bool = False
    picklist: tuple[str, ...] = ()
    references: str | None = None
    description: str = ""
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.type not in FIELD_TYPES:
            raise ValueError(f"unknown field type {self.type!r} for field {self.name!r}")
        if self.type == "picklist" and not self.picklist:
            raise ValueError(f"picklist field {self.name!r} has no values")


@dataclass(frozen=True)
class CrmObject:
    name: str
    fields: tuple[Field, ...]
    label: str = ""

    def field_map(self) -> dict[str, Field]:
        return {f.name: f for f in self.fields}


@dataclass
class TenantSchema:
    """One tenant's private, drifting CRM schema."""

    tenant_id: str
    objects: tuple[CrmObject, ...]
    industry: str = "generic"
    version: int = 0

    def object_map(self) -> dict[str, CrmObject]:
        return {o.name: o for o in self.objects}

    def n_fields(self) -> int:
        return sum(len(o.fields) for o in self.objects)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "industry": self.industry,
            "version": self.version,
            "objects": [
                {
                    "name": o.name,
                    "label": o.label,
                    "fields": [
                        {
                            "name": f.name,
                            "type": f.type,
                            "required": f.required,
                            "picklist": list(f.picklist),
                            "references": f.references,
                            "description": f.description,
                            "aliases": list(f.aliases),
                        }
                        for f in o.fields
                    ],
                }
                for o in self.objects
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TenantSchema":
        objects = []
        for obj in payload["objects"]:
            fields = tuple(
                Field(
                    name=f["name"],
                    type=f["type"],
                    required=bool(f.get("required", False)),
                    picklist=tuple(f.get("picklist") or ()),
                    references=f.get("references"),
                    description=f.get("description", ""),
                    aliases=tuple(f.get("aliases") or ()),
                )
                for f in obj["fields"]
            )
            objects.append(CrmObject(name=obj["name"], fields=fields, label=obj.get("label", "")))
        return cls(
            tenant_id=payload["tenant_id"],
            objects=tuple(objects),
            industry=payload.get("industry", "generic"),
            version=int(payload.get("version", 0)),
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def load(cls, path: str) -> "TenantSchema":
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


# --------------------------------------------------------------------------
# Canonicalization
# --------------------------------------------------------------------------

_CUSTOM_SUFFIX = re.compile(r"__c$", flags=re.IGNORECASE)
_SEPARATORS = re.compile(r"[_\s\-]+")

#: Hand-written seed ontology. The canonicalizer maps tenant-specific names to
#: these when it can, so that the shared base adapter transfers across tenants.
CANONICAL_ALIASES: dict[str, str] = {
    "acct": "account",
    "company": "account",
    "org": "account",
    "opp": "opportunity",
    "deal": "opportunity",
    "pipeline_item": "opportunity",
    "lead": "lead",
    "prospect": "lead",
    "contact": "contact",
    "person": "contact",
    "ticket": "case",
    "case": "case",
    "issue": "case",
    "amt": "amount",
    "value": "amount",
    "revenue": "amount",
    "stage": "stage",
    "status": "stage",
    "phase": "stage",
    "close_date": "close_date",
    "expected_close": "close_date",
    "owner": "owner",
    "rep": "owner",
    "assigned_to": "owner",
}


def normalize_token(name: str) -> str:
    """Lowercase, strip the custom-object suffix, collapse separators."""
    base = _CUSTOM_SUFFIX.sub("", name)
    base = _SEPARATORS.sub("_", base).strip("_").lower()
    return base


def canonical_name(name: str) -> str:
    """Map a tenant-specific object or field name onto the shared ontology.

    Falls back to the normalized token when there is no known alias, which is
    the common case: most custom fields have no canonical counterpart.
    """
    token = normalize_token(name)
    if token in CANONICAL_ALIASES:
        return CANONICAL_ALIASES[token]
    for part in token.split("_"):
        if part in CANONICAL_ALIASES:
            return CANONICAL_ALIASES[part]
    return token


def canonicalize(schema: TenantSchema) -> dict[str, str]:
    """Return a mapping from tenant name to canonical name for every symbol."""
    mapping: dict[str, str] = {}
    for obj in schema.objects:
        mapping[obj.name] = canonical_name(obj.name)
        for fld in obj.fields:
            mapping[f"{obj.name}.{fld.name}"] = f"{canonical_name(obj.name)}.{canonical_name(fld.name)}"
    return mapping


# --------------------------------------------------------------------------
# Schema cards: the model-facing view
# --------------------------------------------------------------------------


def render_field(fld: Field, max_picklist: int = 6) -> str:
    parts = [f"{fld.name}:{fld.type}"]
    if fld.required:
        parts.append("!")
    if fld.type == "picklist":
        shown = list(fld.picklist[:max_picklist])
        if len(fld.picklist) > max_picklist:
            shown.append("...")
        parts.append("{" + "|".join(shown) + "}")
    if fld.references:
        parts.append(f"->{fld.references}")
    return " ".join(parts)


def schema_card(obj: CrmObject, max_fields: int | None = None, max_picklist: int = 6) -> str:
    """Render one object as a compact card.

    The card is deliberately terse. A JSON Schema rendering of the same object
    costs roughly three to four times as many tokens, and small models attend
    worse to it. Measuring that trade-off is one of the paper's ablations.
    """
    fields = list(obj.fields)
    truncated = False
    if max_fields is not None and len(fields) > max_fields:
        fields = fields[:max_fields]
        truncated = True
    body = "; ".join(render_field(f, max_picklist) for f in fields)
    if truncated:
        body += f"; (+{len(obj.fields) - len(fields)} more fields)"
    header = obj.name if not obj.label else f"{obj.name} ({obj.label})"
    return f"[{header}] {body}"


def schema_cards(
    schema: TenantSchema,
    objects: Iterable[str] | None = None,
    max_fields: int | None = None,
) -> str:
    selected = schema.objects
    if objects is not None:
        wanted = set(objects)
        selected = tuple(o for o in schema.objects if o.name in wanted)
    return "\n".join(schema_card(o, max_fields=max_fields) for o in selected)


def json_schema_view(schema: TenantSchema, objects: Iterable[str] | None = None) -> str:
    """The verbose baseline rendering: OpenAI-style function definitions."""
    selected = schema.objects
    if objects is not None:
        wanted = set(objects)
        selected = tuple(o for o in schema.objects if o.name in wanted)
    tools = []
    for obj in selected:
        properties = {}
        required = []
        for fld in obj.fields:
            prop: dict[str, Any] = {"type": "string" if fld.type != "number" else "number"}
            if fld.description:
                prop["description"] = fld.description
            if fld.type == "picklist":
                prop["enum"] = list(fld.picklist)
            properties[fld.name] = prop
            if fld.required:
                required.append(fld.name)
        tools.append(
            {
                "name": f"update_{obj.name}",
                "description": f"Update a {obj.label or obj.name} record.",
                "parameters": {"type": "object", "properties": properties, "required": required},
            }
        )
    return json.dumps(tools, indent=2)


# --------------------------------------------------------------------------
# Validation: does a predicted tool call type-check against this tenant?
# --------------------------------------------------------------------------


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = dc_field(default_factory=dict)

    @property
    def object_name(self) -> str:
        """`update_Opportunity` -> `Opportunity`."""
        return self.name.split("_", 1)[1] if "_" in self.name else self.name

    def to_json(self) -> str:
        return json.dumps({"name": self.name, "arguments": self.arguments}, sort_keys=True)


@dataclass
class ValidationResult:
    valid: bool
    errors: tuple[str, ...] = ()
    hallucinated_fields: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.valid


def parse_tool_call(text: str) -> ToolCall | None:
    """Parse the model's output. Tolerant of code fences and stray prose."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or "name" not in payload:
        return None
    args = payload.get("arguments") or payload.get("parameters") or {}
    if not isinstance(args, dict):
        args = {}
    return ToolCall(name=str(payload["name"]), arguments=args)


def validate(call: ToolCall, schema: TenantSchema) -> ValidationResult:
    """Type-check a tool call against a tenant schema.

    Returns the specific errors as well as the list of hallucinated field
    names, which the paper reports as its own metric.
    """
    errors: list[str] = []
    hallucinated: list[str] = []
    objects = schema.object_map()
    obj = objects.get(call.object_name)
    if obj is None:
        return ValidationResult(False, (f"unknown object {call.object_name!r}",), ())

    fields = obj.field_map()
    for key, value in call.arguments.items():
        fld = fields.get(key)
        if fld is None:
            hallucinated.append(key)
            errors.append(f"unknown field {key!r} on {obj.name}")
            continue
        if fld.type == "picklist" and str(value) not in fld.picklist:
            errors.append(f"value {value!r} not in picklist for {key!r}")
        elif fld.type == "number" and not _is_number(value):
            errors.append(f"value {value!r} is not a number for {key!r}")
        elif fld.type == "boolean" and not isinstance(value, bool):
            errors.append(f"value {value!r} is not a boolean for {key!r}")
        elif fld.type == "date" and not _is_date(value):
            errors.append(f"value {value!r} is not an ISO date for {key!r}")

    for fld in obj.fields:
        if fld.required and fld.name not in call.arguments:
            errors.append(f"missing required field {fld.name!r}")

    return ValidationResult(not errors, tuple(errors), tuple(hallucinated))


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    try:
        float(str(value).replace(",", ""))
    except ValueError:
        return False
    return True


def _is_date(value: Any) -> bool:
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(value)))
