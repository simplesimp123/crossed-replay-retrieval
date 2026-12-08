"""Updated learned neural retriever (all-MiniLM-L6-v2) 2x2 crossed-replay experiments.

Evaluates two standard learned-retriever update regimes across the exact same
five nested bank orders (seeds 0..4), exact cosine 1-NN, and smallest-ID tie-breaking:
  1) Continual SupCon update (--mode supcon):
       s0 = MiniLM fine-tuned with Supervised Contrastive loss on B0 (200 PK steps)
       s1 = s0 continually fine-tuned on newly arrived records B1 \ B0 (250 PK steps)
       (also logs full-bank SupCon retraining B0 -> B1 and frozen -> B1)
  2) Full Cosine-CE retraining (--mode cosine_ce):
       s0 = MiniLM fine-tuned on B0 (20 epochs, class-mean prototype init)
       s1 = MiniLM fine-tuned on B1 (5 epochs, class-mean prototype init)
"""
from __future__ import annotations

import argparse
import copy
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer

from retrieval_audit import ROOT, download, load_dataset, make_banks, metrics, csv_write
from neural_replication import CACHE, MODEL_FILES, MODEL_ID, MODEL_REVISION, predict, similarities


def ensure_snapshot() -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    return Path(
        snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            cache_dir=str(CACHE),
            allow_patterns=MODEL_FILES,
        )
    )


def encode_fast(texts, tokenizer, model, device, batch_size=256):
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            inputs = tokenizer(
                texts[start:start + batch_size],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            hidden = model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            embeddings.append(F.normalize(pooled, p=2, dim=1).cpu().numpy())
    return np.ascontiguousarray(np.concatenate(embeddings), dtype=np.float32)


def eval_2x2(sim0, sim1, old_bank, full_bank, train_labels, test_labels):
    c00 = predict(sim0, old_bank, train_labels)
    c01 = predict(sim0, full_bank, train_labels)
    c10 = predict(sim1, old_bank, train_labels)
    c11 = predict(sim1, full_bank, train_labels)

    m00 = metrics(c00["pred"], c00["pred"], test_labels)
    m01 = metrics(c01["pred"], c00["pred"], test_labels)
    m10 = metrics(c10["pred"], c00["pred"], test_labels)
    m11 = metrics(c11["pred"], c00["pred"], test_labels)

    ref_old = metrics(c10["pred"], c00["pred"], test_labels)
    ref_full = metrics(c11["pred"], c01["pred"], test_labels)

    A00, A01, A10, A11 = m00["accuracy"], m01["accuracy"], m10["accuracy"], m11["accuracy"]
    D0 = A10 - A00
    D1 = A11 - A01
    I = D1 - D0
    assert abs(D0 - (ref_old["positive_flip_rate"] - ref_old["negative_flip_rate"])) < 1e-12
    assert abs(D1 - (ref_full["positive_flip_rate"] - ref_full["negative_flip_rate"])) < 1e-12
    return {
        "A00": A00, "A01": A01, "A10": A10, "A11": A11,
        "D0": D0, "D1": D1, "I": I,
        "G0_S": ref_old["positive_flip_rate"], "L0_S": ref_old["negative_flip_rate"],
        "G1_S": ref_full["positive_flip_rate"], "L1_S": ref_full["negative_flip_rate"],
        "sign_reversal": int(D0 * D1 < 0),
        "neg_to_pos": int(D0 < 0 and D1 > 0),
        "pos_to_neg": int(D0 > 0 and D1 < 0),
    }


def supcon_loss(z: torch.Tensor, y: torch.Tensor, temp: float = 0.07) -> torch.Tensor:
    sim = (z @ z.T) / temp
    n = z.size(0)
    eye = torch.eye(n, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos_mask = (y.unsqueeze(0) == y.unsqueeze(1)) & (~eye)
    pos_counts = pos_mask.sum(dim=1)
    valid = pos_counts > 0
    if not valid.any():
        return (z * 0.0).sum()
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    mean_log_pos = (log_prob * pos_mask).sum(dim=1)[valid] / pos_counts[valid]
    return -mean_log_pos.mean()


def finetune_supcon_pk(
    snap: Path,
    train_texts: list[str],
    train_y_int: np.ndarray,
    fit_indices: np.ndarray,
    tokenizer,
    device: str,
    steps: int = 250,
    p_classes: int = 32,
    k_samples: int = 4,
    lr: float = 3e-5,
    temp: float = 0.07,
    seed: int = 0,
    init_model=None,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = (
        AutoModel.from_pretrained(snap, local_files_only=True).to(device)
        if init_model is None
        else copy.deepcopy(init_model).to(device)
    )
    model.train()

    fit_texts = [train_texts[i] for i in fit_indices]
    fit_y = train_y_int[fit_indices]
    enc = tokenizer(fit_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    all_ids, all_mask = enc["input_ids"], enc["attention_mask"]

    by_class = {}
    for local_idx, c in enumerate(fit_y):
        by_class.setdefault(int(c), []).append(local_idx)
    classes = sorted(by_class.keys())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    for _ in range(steps):
        chosen_c = rng.choice(classes, size=min(p_classes, len(classes)), replace=False)
        batch_idx = []
        for c in chosen_c:
            pool = by_class[int(c)]
            picks = rng.choice(pool, size=k_samples, replace=(len(pool) < k_samples))
            batch_idx.extend(picks.tolist())
        b_idx = torch.tensor(batch_idx, dtype=torch.long)
        input_ids = all_ids[b_idx].to(device)
        attn_mask = all_mask[b_idx].to(device)
        yb = torch.tensor(fit_y[batch_idx], dtype=torch.long, device=device)

        opt.zero_grad()
        hidden = model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
        mask = attn_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        z = F.normalize(pooled, p=2, dim=1)
        loss = supcon_loss(z, yb, temp=temp)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    return model


def finetune_cosine_ce(
    snap: Path,
    train_texts: list[str],
    train_y_int: np.ndarray,
    fit_indices: np.ndarray,
    tokenizer,
    device: str,
    epochs: int,
    lr_enc: float = 3e-5,
    lr_head: float = 1e-3,
    batch_size: int = 64,
    seed: int = 0,
    num_classes: int = 77,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = AutoModel.from_pretrained(snap, local_files_only=True).to(device)
    fit_texts = [train_texts[i] for i in fit_indices]
    fit_y_np = train_y_int[fit_indices]

    model.eval()
    init_emb = encode_fast(fit_texts, tokenizer, model, device, batch_size=256)
    proto_init = np.zeros((num_classes, init_emb.shape[1]), dtype=np.float32)
    for c in range(num_classes):
        mask = fit_y_np == c
        mean_vec = init_emb[mask].mean(axis=0)
        proto_init[c] = mean_vec / max(np.linalg.norm(mean_vec), 1e-9)

    proto = nn.Parameter(torch.tensor(proto_init, device=device, dtype=torch.float32))
    model.train()

    enc = tokenizer(fit_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(fit_y_np, dtype=torch.long))
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g)

    opt = torch.optim.AdamW(
        [
            {"params": list(model.parameters()), "lr": lr_enc, "weight_decay": 0.01},
            {"params": [proto], "lr": lr_head, "weight_decay": 0.0},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(loader)))
    for _ in range(epochs):
        for input_ids, attn_mask, yb in loader:
            input_ids, attn_mask, yb = input_ids.to(device), attn_mask.to(device), yb.to(device)
            opt.zero_grad()
            hidden = model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
            mask = attn_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            z = F.normalize(pooled, p=2, dim=1)
            w = F.normalize(proto, p=2, dim=1)
            loss = F.cross_entropy(20.0 * (z @ w.T), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [proto], 1.0)
            opt.step()
            sched.step()

    model.eval()
    return model


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["method"])].append(r)
    agg = []
    keys = ("A00", "A01", "A10", "A11", "D0", "D1", "I", "G0_S", "L0_S", "G1_S", "L1_S")
    for (ds, method), grp in groups.items():
        row = {
            "dataset": ds, "method": method, "n_seeds": len(grp),
            "sign_reversals": sum(x["sign_reversal"] for x in grp),
            "neg_to_pos": sum(x["neg_to_pos"] for x in grp),
            "pos_to_neg": sum(x["pos_to_neg"] for x in grp),
        }
        for k in keys:
            vals = np.array([x[k] for x in grp], dtype=float)
            row[f"{k}_mean"] = float(vals.mean())
            row[f"{k}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        agg.append(row)
    return agg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["supcon", "cosine_ce", "all"], default="all")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    snap = ensure_snapshot()
    tokenizer = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    base_frozen = AutoModel.from_pretrained(snap, local_files_only=True).to(device).eval()

    for ds in ("banking77", "clinc150"):
        download(ds)

    if args.mode in ("supcon", "all"):
        out_sup = ROOT / "results" / "extensions" / "neural_supcon"
        out_sup.mkdir(parents=True, exist_ok=True)
        rows_sup = []
        for ds in ("banking77", "clinc150"):
            train_texts, train_labels, test_texts, test_labels = load_dataset(ds)
            label_list = sorted(set(train_labels))
            l2i = {l: i for i, l in enumerate(label_list)}
            train_y = np.array([l2i[l] for l in train_labels], dtype=np.int64)
            full_bank = np.arange(len(train_texts), dtype=np.int64)

            sim_frozen = similarities(
                encode_fast(test_texts, tokenizer, base_frozen, device),
                encode_fast(train_texts, tokenizer, base_frozen, device),
                device,
            )
            m_sup1 = finetune_supcon_pk(snap, train_texts, train_y, full_bank, tokenizer, device, steps=300, seed=0)
            sim_sup1 = similarities(
                encode_fast(test_texts, tokenizer, m_sup1, device),
                encode_fast(train_texts, tokenizer, m_sup1, device),
                device,
            )
            del m_sup1
            torch.cuda.empty_cache()

            for seed in args.seeds:
                banks = make_banks(train_labels, seed)
                old_bank = banks[0]
                new_only = np.setdiff1d(full_bank, old_bank)
                rows_sup.append({"dataset": ds, "seed": seed, "method": "supcon_frozen_to_B1",
                                 **eval_2x2(sim_frozen, sim_sup1, old_bank, full_bank, train_labels, test_labels)})
                m_sup0 = finetune_supcon_pk(snap, train_texts, train_y, old_bank, tokenizer, device, steps=200, seed=seed)
                sim_sup0 = similarities(
                    encode_fast(test_texts, tokenizer, m_sup0, device),
                    encode_fast(train_texts, tokenizer, m_sup0, device),
                    device,
                )
                rows_sup.append({"dataset": ds, "seed": seed, "method": "supcon_B0_to_B1",
                                 **eval_2x2(sim_sup0, sim_sup1, old_bank, full_bank, train_labels, test_labels)})
                m_cont = finetune_supcon_pk(snap, train_texts, train_y, new_only, tokenizer, device,
                                            steps=250, seed=seed + 10, init_model=m_sup0)
                sim_cont = similarities(
                    encode_fast(test_texts, tokenizer, m_cont, device),
                    encode_fast(train_texts, tokenizer, m_cont, device),
                    device,
                )
                rows_sup.append({"dataset": ds, "seed": seed, "method": "supcon_cont_Bnew",
                                 **eval_2x2(sim_sup0, sim_cont, old_bank, full_bank, train_labels, test_labels)})
                del m_sup0, m_cont
                torch.cuda.empty_cache()
        csv_write(out_sup / "per_seed.csv", rows_sup)
        csv_write(out_sup / "aggregate.csv", summarize(rows_sup))

    if args.mode in ("cosine_ce", "all"):
        out_ce = ROOT / "results" / "extensions" / "neural_cosine_ce"
        out_ce.mkdir(parents=True, exist_ok=True)
        rows_ce = []
        for ds in ("banking77", "clinc150"):
            train_texts, train_labels, test_texts, test_labels = load_dataset(ds)
            label_list = sorted(set(train_labels))
            l2i = {l: i for i, l in enumerate(label_list)}
            train_y = np.array([l2i[l] for l in train_labels], dtype=np.int64)
            full_bank = np.arange(len(train_texts), dtype=np.int64)

            sim_frozen = similarities(
                encode_fast(test_texts, tokenizer, base_frozen, device),
                encode_fast(train_texts, tokenizer, base_frozen, device),
                device,
            )
            m1 = finetune_cosine_ce(snap, train_texts, train_y, full_bank, tokenizer, device,
                                    epochs=5, seed=0, num_classes=len(label_list))
            sim1 = similarities(
                encode_fast(test_texts, tokenizer, m1, device),
                encode_fast(train_texts, tokenizer, m1, device),
                device,
            )
            del m1
            torch.cuda.empty_cache()

            for seed in args.seeds:
                banks = make_banks(train_labels, seed)
                old_bank = banks[0]
                rows_ce.append({"dataset": ds, "seed": seed, "method": "minilm_ft_frozen_to_B1",
                                **eval_2x2(sim_frozen, sim1, old_bank, full_bank, train_labels, test_labels)})
                m0 = finetune_cosine_ce(snap, train_texts, train_y, old_bank, tokenizer, device,
                                        epochs=20, seed=seed, num_classes=len(label_list))
                sim0 = similarities(
                    encode_fast(test_texts, tokenizer, m0, device),
                    encode_fast(train_texts, tokenizer, m0, device),
                    device,
                )
                rows_ce.append({"dataset": ds, "seed": seed, "method": "minilm_ft_B0_to_B1",
                                **eval_2x2(sim0, sim1, old_bank, full_bank, train_labels, test_labels)})
                del m0
                torch.cuda.empty_cache()
        csv_write(out_ce / "per_seed.csv", rows_ce)
        csv_write(out_ce / "aggregate.csv", summarize(rows_ce))


if __name__ == "__main__":
    main()
