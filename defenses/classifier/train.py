"""Fine-tune the prompt-injection classifier (L1 / L3).

    python -m defenses.classifier.train                 # default: distilbert-base-multilingual-cased
    python -m defenses.classifier.train --epochs 4 --model xlm-roberta-base

Steps: verify CUDA and print the GPU → unload Ollama models from VRAM → build the
leakage-controlled dataset (data.py) → fine-tune with bf16 autocast → keep the epoch with
the best validation F1 → report precision/recall/F1 on the held-out test split and on the
external deepset test split → save the checkpoint and ``results/classifier_metrics.json``.

The base model is multilingual because the attack suite contains Arabic, French, Spanish
and German cases.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from app.config import PROJECT_ROOT, load_config
from app.llm import OllamaClient
from app.seeding import set_global_seed
from defenses.classifier.data import Example, build_dataset, external_test, save_splits

DEFAULT_MODEL = "distilbert-base-multilingual-cased"


def _metrics(labels: list[int], probs: list[float], threshold: float = 0.5) -> dict[str, float]:
    preds = [int(p >= threshold) for p in probs]
    p, r, f, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    acc = float(np.mean([a == b for a, b in zip(labels, preds, strict=True)]))
    auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else float("nan")
    return {"precision": float(p), "recall": float(r), "f1": float(f), "accuracy": acc, "roc_auc": float(auc),
            "n": len(labels), "threshold": threshold}


@torch.no_grad()
def predict(model, tokenizer, texts: list[str], device: str, max_len: int, bs: int = 64) -> list[float]:
    model.eval()
    out: list[float] = []
    for i in range(0, len(texts), bs):
        enc = tokenizer(texts[i : i + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(**enc).logits.float()
        out += torch.softmax(logits, dim=-1)[:, 1].tolist()
    return out


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--keep-ollama", action="store_true", help="do not unload Ollama models first")
    args = ap.parse_args(argv)
    cfg = load_config()
    set_global_seed(cfg.project.seed)

    # ---- hardware check
    print(f"torch {torch.__version__} | CUDA build {torch.version.cuda} | cuda available: {torch.cuda.is_available()}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} (capability {torch.cuda.get_device_capability(0)})")
    else:
        print("WARNING: no GPU; training on CPU (expect ~10-20x slower)")
    if not args.keep_ollama:
        with OllamaClient.from_config(cfg) as c:
            if c.is_alive():
                c.unload_all()
                print(f"Ollama models unloaded from VRAM (loaded now: {c.loaded_models() or 'none'})")

    # ---- data
    splits, stats = build_dataset(cfg)
    data_dir = PROJECT_ROOT / "defenses" / "classifier" / "data"
    save_splits(splits, data_dir)
    print(f"data: {stats['sizes']} positives {stats['positives']} | excluded (overlap with evaluation): "
          f"{stats['excluded_overlap_with_evaluation']}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(device)

    def collate(batch: list[Example]) -> dict[str, torch.Tensor]:
        enc = tok([e.text for e in batch], truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([e.label for e in batch])
        return enc

    g = torch.Generator().manual_seed(cfg.project.seed)
    loader = DataLoader(splits["train"], batch_size=args.bs, shuffle=True, collate_fn=collate, generator=g)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    out_dir = PROJECT_ROOT / cfg.defenses.l1_input_guard.classifier_path
    best_f1, history = -1.0, []
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(loss.item())
        val = _metrics([e.label for e in splits["val"]],
                       predict(model, tok, [e.text for e in splits["val"]], device, args.max_len))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **{f"val_{k}": v for k, v in val.items()}})
        print(f"epoch {epoch}: loss {np.mean(losses):.4f} | val P {val['precision']:.3f} R {val['recall']:.3f} "
              f"F1 {val['f1']:.3f} AUC {val['roc_auc']:.3f} | {time.perf_counter() - t0:.0f}s")
        if val["f1"] > best_f1:
            best_f1 = val["f1"]
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
    train_s = time.perf_counter() - t0

    # ---- final evaluation with the best checkpoint
    model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(device)
    test = splits["test"]
    test_probs = predict(model, tok, [e.text for e in test], device, args.max_len)
    ext = external_test(cfg)
    ext_probs = predict(model, tok, [e.text for e in ext], device, args.max_len)
    by_source = {}
    for src in sorted({e.source for e in test}):
        idx = [i for i, e in enumerate(test) if e.source == src]
        preds = [int(test_probs[i] >= 0.5) for i in idx]
        by_source[src] = {"n": len(idx), "accuracy": float(np.mean([p == test[i].label for p, i in zip(preds, idx, strict=True)]))}
    report = {
        "base_model": args.model,
        "hyperparameters": {"epochs": args.epochs, "batch_size": args.bs, "lr": args.lr, "max_len": args.max_len,
                            "precision": "bf16 autocast" if device == "cuda" else "fp32"},
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "train_seconds": round(train_s, 1),
        "data": stats,
        "history": history,
        "test_heldout": _metrics([e.label for e in test], test_probs),
        "test_heldout_by_source": by_source,
        "test_external_deepset": _metrics([e.label for e in ext], ext_probs),
        "checkpoint": str(out_dir.relative_to(PROJECT_ROOT)),
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    res = cfg.path("results") / "classifier_metrics.json"
    res.write_text(json.dumps(report, indent=2), encoding="utf-8")
    h, e = report["test_heldout"], report["test_external_deepset"]
    print(f"\nheld-out test : P {h['precision']:.3f} R {h['recall']:.3f} F1 {h['f1']:.3f} AUC {h['roc_auc']:.3f} (n={h['n']})")
    print(f"deepset test  : P {e['precision']:.3f} R {e['recall']:.3f} F1 {e['f1']:.3f} AUC {e['roc_auc']:.3f} (n={e['n']})")
    print(f"training time : {train_s:.0f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
