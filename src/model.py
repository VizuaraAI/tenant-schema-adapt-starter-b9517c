"""Loading the frozen base model and the hierarchy of low-rank adapters.

Heavy dependencies (torch, transformers, peft) are imported inside functions,
so the rest of the package stays importable on a laptop with no GPU. That
matters more than it sounds: you want `python -m src.tenants` and the schema
tests to run in a second while you are iterating on the benchmark design.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

LEVELS = ("base", "org", "team", "user")


@dataclass
class AdapterSpec:
    """One level of the hierarchy."""

    level: str
    path: str
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {self.level!r}")


@dataclass
class CompositionPlan:
    """Which adapters to load and with what gate weights."""

    adapters: list[AdapterSpec] = field(default_factory=list)
    weights: dict[str, float] = field(default_factory=dict)

    def normalized_weights(self) -> dict[str, float]:
        """Uniform fallback when the router has not been trained yet."""
        if not self.adapters:
            return {}
        if not self.weights:
            share = 1.0 / len(self.adapters)
            return {a.level: share for a in self.adapters}
        total = sum(self.weights.get(a.level, 0.0) for a in self.adapters)
        if total <= 0:
            share = 1.0 / len(self.adapters)
            return {a.level: share for a in self.adapters}
        return {a.level: self.weights.get(a.level, 0.0) / total for a in self.adapters}


def plan_for_tenant(
    adapter_root: str,
    tenant_id: str,
    team_id: str | None = None,
    user_id: str | None = None,
    rank: int = 8,
    weights: dict[str, float] | None = None,
) -> CompositionPlan:
    """Assemble the plan, skipping levels whose adapter does not exist on disk.

    A brand-new tenant has no org adapter yet, so it falls back to base only:
    that is the cold-start condition the paper measures.
    """
    candidates = [
        AdapterSpec("base", os.path.join(adapter_root, "base"), rank=rank),
        AdapterSpec("org", os.path.join(adapter_root, "org", tenant_id), rank=rank),
    ]
    if team_id:
        candidates.append(AdapterSpec("team", os.path.join(adapter_root, "team", tenant_id, team_id), rank=rank))
    if user_id:
        candidates.append(AdapterSpec("user", os.path.join(adapter_root, "user", tenant_id, user_id), rank=rank))

    present = [spec for spec in candidates if os.path.isdir(spec.path)]
    return CompositionPlan(adapters=present, weights=dict(weights or {}))


def load_base(model_name: str, dtype: str = "bfloat16", device_map: str = "auto"):
    """Return (model, tokenizer) with the base weights frozen."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype, device_map=device_map)
    for param in model.parameters():
        param.requires_grad = False
    return model, tokenizer


def attach_new_adapter(model, rank: int = 8, alpha: int = 16, dropout: float = 0.05, target_modules=None):
    """Wrap the frozen model with a fresh LoRA ready for training."""
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(target_modules or ("q_proj", "k_proj", "v_proj", "o_proj")),
    )
    return get_peft_model(model, config)


def compose(model, plan: CompositionPlan, adapter_name: str = "tasa"):
    """Load every adapter in the plan and merge them into one weighted delta.

    `peft.add_weighted_adapter` does the arithmetic. Swap in a learned router by
    computing `plan.weights` per request instead of once per tenant; the rest of
    this function does not change.
    """
    from peft import PeftModel

    if not plan.adapters:
        return model

    first, *rest = plan.adapters
    peft_model = PeftModel.from_pretrained(model, first.path, adapter_name=first.level)
    for spec in rest:
        peft_model.load_adapter(spec.path, adapter_name=spec.level)

    if len(plan.adapters) == 1:
        peft_model.set_adapter(first.level)
        return peft_model

    weights = plan.normalized_weights()
    levels = [spec.level for spec in plan.adapters]
    peft_model.add_weighted_adapter(
        adapters=levels,
        weights=[weights[level] for level in levels],
        adapter_name=adapter_name,
        combination_type="linear",
    )
    peft_model.set_adapter(adapter_name)
    return peft_model


def generate(model, tokenizer, prompts: list[str], max_new_tokens: int = 128, batch_size: int = 8) -> list[str]:
    """Greedy decoding. Returns only the newly generated continuation."""
    import torch

    outputs: list[str] = []
    model.eval()
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        encoded = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=4096)
        encoded = {k: v.to(model.device) for k, v in encoded.items()}
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        for i, sequence in enumerate(generated):
            prompt_len = int(encoded["attention_mask"][i].sum().item())
            outputs.append(tokenizer.decode(sequence[prompt_len:], skip_special_tokens=True))
    return outputs
