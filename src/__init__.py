"""TASA: tenant-aware schema adaptation for tool calling with small models.

Read the modules in this order:

    schema.py    tenant schemas, canonicalization, schema cards, the validator
    tenants.py   the synthetic multi-tenant population and its drift timeline
    data.py      schema-grounded synthetic supervision
    metrics.py   every number the paper reports
    baselines.py the training-free comparisons you have to beat
    model.py     the frozen base model and the composable adapter hierarchy
    drift.py     schema diffing and the two drift responses
    train.py     one adapter, one command
    eval.py      one method, one table row
"""

__version__ = "0.1.0"
