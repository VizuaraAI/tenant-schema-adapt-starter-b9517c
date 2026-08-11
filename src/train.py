"""Train one adapter (base, org, team or user level).

    python -m src.train --level org --tenant t0003 --config configs/default.yaml

Deliberately small: a single supervised fine-tuning loop with no trainer
abstraction, so you can read it, then break it on purpose.
"""

from __future__ import annotations

import argparse
import json
import os

from .data import bootstrap_tenant, read_jsonl, write_jsonl
from .tenants import make_tenant
from .utils import ensure_dir, load_config, set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a TASA adapter.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--level", default="org", choices=("base", "org", "team", "user"))
    parser.add_argument("--tenant", default="t0000")
    parser.add_argument("--team", default=None)
    parser.add_argument("--user", default=None)
    parser.add_argument("--data", default=None, help="JSONL of examples; bootstrapped if omitted")
    parser.add_argument("--n-examples", type=int, default=None)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--orthogonal", action="store_true", help="O-LoRA style drift update")
    parser.add_argument("--dry-run", action="store_true", help="build data, skip the GPU work")
    return parser


def resolve_output_dir(cfg: dict, args: argparse.Namespace) -> str:
    root = cfg["paths"]["adapter_root"]
    if args.out:
        return args.out
    if args.level == "base":
        return os.path.join(root, "base")
    if args.level == "org":
        return os.path.join(root, "org", args.tenant)
    if args.level == "team":
        return os.path.join(root, "team", args.tenant, args.team or "default")
    return os.path.join(root, "user", args.tenant, args.user or "default")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    rank = args.rank if args.rank is not None else cfg["adapter"]["rank"]
    epochs = args.epochs if args.epochs is not None else cfg["train"]["epochs"]
    lr = args.lr if args.lr is not None else cfg["train"]["lr"]
    n_examples = args.n_examples if args.n_examples is not None else cfg["data"]["n_examples_per_tenant"]

    schema = make_tenant(args.tenant, n_custom=cfg["data"]["n_custom_fields"])

    if args.data:
        examples = read_jsonl(args.data)
    else:
        examples = bootstrap_tenant(schema, n_examples=n_examples, seed=cfg["seed"])
        cache_dir = os.path.join(cfg["paths"]["data_root"], args.tenant)
        ensure_dir(cache_dir)
        write_jsonl(examples, os.path.join(cache_dir, f"bootstrap_v{schema.version}.jsonl"))

    out_dir = resolve_output_dir(cfg, args)
    ensure_dir(out_dir)

    print(
        json.dumps(
            {
                "level": args.level,
                "tenant": args.tenant,
                "schema_fields": schema.n_fields(),
                "examples": len(examples),
                "rank": rank,
                "epochs": epochs,
                "lr": lr,
                "output": out_dir,
                "orthogonal": args.orthogonal,
            },
            indent=2,
        )
    )

    if args.dry_run:
        print("Dry run: data built, training skipped.")
        return 0

    _train(cfg, args, examples, rank, epochs, lr, out_dir)
    print(f"Adapter written to {out_dir}")
    return 0


def _train(cfg, args, examples, rank, epochs, lr, out_dir) -> None:
    """The actual fine-tune. Imports torch lazily so --dry-run needs no GPU."""
    import torch
    from torch.utils.data import DataLoader

    from .model import attach_new_adapter, load_base

    model, tokenizer = load_base(cfg["model"]["name"], dtype=cfg["model"]["dtype"])
    model = attach_new_adapter(
        model,
        rank=rank,
        alpha=cfg["adapter"]["alpha"],
        dropout=cfg["adapter"]["dropout"],
        target_modules=cfg["adapter"]["target_modules"],
    )
    model.print_trainable_parameters()

    def collate(batch):
        texts = [f"{e.prompt} {e.target}{tokenizer.eos_token}" for e in batch]
        encoded = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg["train"]["max_length"],
        )
        encoded["labels"] = encoded["input_ids"].clone()
        encoded["labels"][encoded["attention_mask"] == 0] = -100
        return encoded

    loader = DataLoader(
        examples,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        collate_fn=collate,
    )
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    previous_as = _load_previous_a_matrices(out_dir) if args.orthogonal else []

    model.train()
    for epoch in range(epochs):
        running = 0.0
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            loss = model(**batch).loss
            if args.orthogonal and previous_as:
                from .drift import orthogonality_penalty

                for name, param in model.named_parameters():
                    if "lora_A" in name and param.requires_grad:
                        loss = loss + orthogonality_penalty(param, previous_as, cfg["drift"]["ortho_scale"])
                        break
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            running += float(loss.item())
            if step % cfg["train"]["log_every"] == 0:
                print(f"epoch {epoch + 1} step {step} loss {running / step:.4f}")
        print(f"epoch {epoch + 1} mean loss {running / max(len(loader), 1):.4f}")

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)


def _load_previous_a_matrices(out_dir: str) -> list:
    """Frozen LoRA A matrices from earlier drift steps, if any were saved."""
    import torch

    path = os.path.join(out_dir, "previous_lora_A.pt")
    if not os.path.exists(path):
        return []
    return list(torch.load(path, map_location="cpu").values())


if __name__ == "__main__":
    raise SystemExit(main())
