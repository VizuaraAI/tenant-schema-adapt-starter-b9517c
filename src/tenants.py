"""Procedural generation of a multi-tenant CRM benchmark, with drift.

No public dataset gives you a thousand real tenant schemas: they are private by
definition. So week 2 of the roadmap builds a synthetic population instead. A
base ontology is perturbed per tenant (renames, custom fields, picklist
re-labelling, object splits), which gives you controlled heterogeneity and,
crucially, a ground-truth mapping you can measure against.

Everything here is seeded, so `make_tenant("t0007")` is the same schema on
every machine and in every run.
"""

from __future__ import annotations

import random
from dataclasses import replace

from .schema import CrmObject, Field, TenantSchema

INDUSTRIES = ("saas", "manufacturing", "healthcare", "logistics", "financial-services", "nonprofit")

BASE_OBJECTS: tuple[CrmObject, ...] = (
    CrmObject(
        name="Account",
        label="customer account",
        fields=(
            Field("Name", "string", required=True, description="Legal name of the account."),
            Field("Industry", "picklist", picklist=INDUSTRIES),
            Field("AnnualRevenue", "number", description="Reported annual revenue in USD."),
            Field("OwnerId", "reference", references="User"),
            Field("IsActive", "boolean"),
        ),
    ),
    CrmObject(
        name="Contact",
        label="person at an account",
        fields=(
            Field("LastName", "string", required=True),
            Field("Email", "string"),
            Field("Title", "string"),
            Field("AccountId", "reference", references="Account"),
        ),
    ),
    CrmObject(
        name="Opportunity",
        label="sales opportunity",
        fields=(
            Field("Name", "string", required=True),
            Field("Amount", "number"),
            Field("StageName", "picklist", required=True,
                  picklist=("Prospecting", "Qualification", "Proposal", "Negotiation", "Closed Won", "Closed Lost")),
            Field("CloseDate", "date"),
            Field("AccountId", "reference", references="Account"),
        ),
    ),
    CrmObject(
        name="Case",
        label="support case",
        fields=(
            Field("Subject", "string", required=True),
            Field("Priority", "picklist", picklist=("Low", "Medium", "High", "Critical")),
            Field("Status", "picklist", picklist=("New", "Working", "Escalated", "Closed")),
            Field("ContactId", "reference", references="Contact"),
        ),
    ),
)

_CUSTOM_FIELD_POOL: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("Risk_Tier__c", "picklist", ("Green", "Amber", "Red")),
    ("Renewal_Quarter__c", "picklist", ("Q1", "Q2", "Q3", "Q4")),
    ("Health_Score__c", "number", ()),
    ("Onboarding_Complete__c", "boolean", ()),
    ("Territory__c", "picklist", ("NA", "EMEA", "APAC", "LATAM")),
    ("Contract_Start__c", "date", ()),
    ("Segment__c", "picklist", ("SMB", "Mid-Market", "Enterprise", "Strategic")),
    ("Legacy_Ref__c", "string", ()),
    ("Escalation_Owner__c", "reference", ()),
    ("Compliance_Flag__c", "boolean", ()),
    ("Forecast_Category__c", "picklist", ("Pipeline", "Best Case", "Commit", "Closed")),
    ("Churn_Reason__c", "picklist", ("Price", "Product Gap", "Support", "Merger", "Other")),
)

_RENAME_POOL: dict[str, tuple[str, ...]] = {
    "Amount": ("Deal_Value__c", "ContractValue__c", "TCV__c"),
    "StageName": ("Pipeline_Stage__c", "Deal_Phase__c", "SalesStage__c"),
    "CloseDate": ("Expected_Close__c", "Target_Date__c"),
    "Industry": ("Vertical__c", "Sector__c"),
    "Priority": ("Severity__c", "Urgency__c"),
    "AnnualRevenue": ("ARR__c", "Reported_Revenue__c"),
}

_STAGE_DIALECTS: tuple[tuple[str, ...], ...] = (
    ("Discovery", "Scoping", "Business Case", "Contracting", "Won", "Lost"),
    ("Stage 1", "Stage 2", "Stage 3", "Stage 4", "Stage 5", "Stage 6"),
    ("Intro", "Demo", "Pilot", "Redlines", "Signed", "No Decision"),
)

_OBJECT_RENAMES: tuple[tuple[str, str], ...] = (
    ("Opportunity", "Deal__c"),
    ("Case", "Ticket__c"),
    ("Account", "Client__c"),
)


def make_tenant(tenant_id: str, n_custom: int = 6, seed: int | None = None) -> TenantSchema:
    """Build one tenant schema by perturbing the base ontology."""
    rng = random.Random(seed if seed is not None else _stable_seed(tenant_id))
    industry = rng.choice(INDUSTRIES)
    objects: list[CrmObject] = []

    rename_objects = dict(rng.sample(_OBJECT_RENAMES, k=rng.randint(0, 2)))
    stage_dialect = rng.choice(_STAGE_DIALECTS) if rng.random() < 0.5 else None

    for base in BASE_OBJECTS:
        fields: list[Field] = []
        for fld in base.fields:
            new = fld
            options = _RENAME_POOL.get(fld.name)
            if options and rng.random() < 0.4:
                new = replace(new, name=rng.choice(options), aliases=(fld.name,))
            if fld.name == "StageName" and stage_dialect is not None:
                new = replace(new, picklist=stage_dialect)
            fields.append(new)

        # Vary the count per object: real tenants are heterogeneous in how many
        # custom fields they define, not only in what they call them.
        k = min(rng.randint(max(1, n_custom - 3), n_custom + 3), len(_CUSTOM_FIELD_POOL))
        for name, ftype, picklist in rng.sample(_CUSTOM_FIELD_POOL, k=k):
            fields.append(
                Field(
                    name=name,
                    type=ftype,
                    picklist=picklist,
                    references="User" if ftype == "reference" else None,
                    description=f"Tenant-defined field for {industry} operations.",
                )
            )

        objects.append(
            CrmObject(
                name=rename_objects.get(base.name, base.name),
                label=base.label,
                fields=tuple(fields),
            )
        )

    return TenantSchema(tenant_id=tenant_id, objects=tuple(objects), industry=industry, version=0)


def make_population(n_tenants: int = 64, n_custom: int = 6) -> list[TenantSchema]:
    return [make_tenant(f"t{i:04d}", n_custom=n_custom) for i in range(n_tenants)]


# --------------------------------------------------------------------------
# Drift: what happens when an admin edits the schema mid-deployment
# --------------------------------------------------------------------------

DRIFT_KINDS = ("add_field", "rename_field", "extend_picklist", "make_required")


def apply_drift(schema: TenantSchema, kind: str = "add_field", seed: int | None = None) -> TenantSchema:
    """Return a new schema version with one administrator-style edit applied."""
    if kind not in DRIFT_KINDS:
        raise ValueError(f"unknown drift kind {kind!r}, expected one of {DRIFT_KINDS}")
    rng = random.Random(seed if seed is not None else _stable_seed(schema.tenant_id) + schema.version + 1)
    objects = list(schema.objects)
    index = rng.randrange(len(objects))
    target = objects[index]
    fields = list(target.fields)

    if kind == "add_field":
        existing = {f.name for f in fields}
        pool = [c for c in _CUSTOM_FIELD_POOL if c[0] not in existing]
        if pool:
            name, ftype, picklist = rng.choice(pool)
            fields.append(
                Field(
                    name=name,
                    type=ftype,
                    picklist=picklist,
                    references="User" if ftype == "reference" else None,
                    description="Added by an administrator after deployment.",
                )
            )
    elif kind == "rename_field":
        pos = rng.randrange(len(fields))
        old = fields[pos]
        fields[pos] = replace(old, name=f"{old.name.rstrip('_c').rstrip('_')}_v2__c", aliases=old.aliases + (old.name,))
    elif kind == "extend_picklist":
        picklists = [i for i, f in enumerate(fields) if f.type == "picklist"]
        if picklists:
            pos = rng.choice(picklists)
            fields[pos] = replace(fields[pos], picklist=fields[pos].picklist + ("Under Review",))
    elif kind == "make_required":
        optional = [i for i, f in enumerate(fields) if not f.required]
        if optional:
            pos = rng.choice(optional)
            fields[pos] = replace(fields[pos], required=True)

    objects[index] = CrmObject(name=target.name, fields=tuple(fields), label=target.label)
    return TenantSchema(
        tenant_id=schema.tenant_id,
        objects=tuple(objects),
        industry=schema.industry,
        version=schema.version + 1,
    )


def drift_timeline(schema: TenantSchema, n_steps: int = 4) -> list[TenantSchema]:
    """A sequence of schema versions, one administrator edit at a time."""
    timeline = [schema]
    current = schema
    for step in range(n_steps):
        kind = DRIFT_KINDS[step % len(DRIFT_KINDS)]
        current = apply_drift(current, kind=kind)
        timeline.append(current)
    return timeline


def _stable_seed(tenant_id: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(tenant_id))
