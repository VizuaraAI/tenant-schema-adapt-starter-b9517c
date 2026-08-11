"""Schema diffing and the two drift responses.

The training-free path (`refresh_cards`) is instant and always fires. The
low-rank path (`drift_training_set`) generates fresh supervision for the
changed fields only, which is what keeps the update cheap.
"""

from __future__ import annotations

from dataclasses import dataclass

from .data import Example, bootstrap_tenant
from .schema import Field, TenantSchema, schema_cards


@dataclass(frozen=True)
class SchemaChange:
    kind: str  # added_field | removed_field | type_changed | picklist_changed | required_changed
    object_name: str
    field_name: str
    detail: str = ""

    def key(self) -> str:
        return f"{self.object_name}.{self.field_name}"


def diff(old: TenantSchema, new: TenantSchema) -> list[SchemaChange]:
    """Every difference an administrator could have introduced."""
    changes: list[SchemaChange] = []
    old_objects = old.object_map()
    new_objects = new.object_map()

    for name, new_obj in new_objects.items():
        old_obj = old_objects.get(name)
        if old_obj is None:
            for fld in new_obj.fields:
                changes.append(SchemaChange("added_field", name, fld.name, "object is new"))
            continue

        old_fields = old_obj.field_map()
        new_fields = new_obj.field_map()

        for fname, fld in new_fields.items():
            previous = old_fields.get(fname)
            if previous is None:
                changes.append(SchemaChange("added_field", name, fname, f"type={fld.type}"))
                continue
            if previous.type != fld.type:
                changes.append(SchemaChange("type_changed", name, fname, f"{previous.type} -> {fld.type}"))
            if previous.picklist != fld.picklist:
                added = tuple(v for v in fld.picklist if v not in previous.picklist)
                removed = tuple(v for v in previous.picklist if v not in fld.picklist)
                changes.append(
                    SchemaChange("picklist_changed", name, fname, f"added={added} removed={removed}")
                )
            if previous.required != fld.required:
                changes.append(
                    SchemaChange("required_changed", name, fname, f"required={fld.required}")
                )

        for fname in old_fields:
            if fname not in new_fields:
                changes.append(SchemaChange("removed_field", name, fname))

    for name in old_objects:
        if name not in new_objects:
            changes.append(SchemaChange("removed_field", name, "*", "object removed"))

    return changes


def changed_field_keys(changes: list[SchemaChange]) -> set[str]:
    return {c.key() for c in changes}


def refresh_cards(schema: TenantSchema, max_fields: int | None = None) -> str:
    """The training-free response: regenerate the model-facing view. Seconds."""
    return schema_cards(schema, max_fields=max_fields)


def drift_training_set(
    new_schema: TenantSchema,
    changes: list[SchemaChange],
    n_examples: int = 60,
    replay: list[Example] | None = None,
    replay_size: int = 60,
    seed: int = 0,
) -> list[Example]:
    """Fresh examples touching the changed fields, plus a replay buffer.

    The replay buffer is the cheap defence against forgetting. The orthogonal
    subspace constraint (see `train.py --orthogonal`) is the other half.
    """
    touched = changed_field_keys(changes)
    generated = bootstrap_tenant(new_schema, n_examples=n_examples * 4, seed=seed)

    focused = [
        example
        for example in generated
        if any(key.startswith(f"{example.object_name}.") and _mentions(example, key) for key in touched)
    ]
    if len(focused) < n_examples:
        # Not enough targeted hits: top up with general examples so the update
        # still sees the rest of the schema.
        seen = {id(e) for e in focused}
        focused.extend(e for e in generated if id(e) not in seen)
    focused = focused[:n_examples]

    if replay:
        focused.extend(replay[:replay_size])
    return focused


def _mentions(example: Example, key: str) -> bool:
    field_name = key.split(".", 1)[1]
    return field_name in example.target


def orthogonality_penalty(new_a, previous_as, scale: float = 0.5):
    """O-LoRA style regularizer: keep this update off previous subspaces.

    `new_a` is the current LoRA A matrix; `previous_as` are the frozen A
    matrices from earlier drift steps. Add the return value to the loss.
    """
    import torch

    if not previous_as:
        return torch.zeros((), device=new_a.device, dtype=new_a.dtype)
    penalty = torch.zeros((), device=new_a.device, dtype=new_a.dtype)
    for old in previous_as:
        overlap = new_a @ old.detach().transpose(-1, -2)
        penalty = penalty + overlap.pow(2).sum()
    return scale * penalty
