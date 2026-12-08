"""Frozen MiniLM exact top-1 replication of the nested retrieval-bank audit.

Run: python experiments/neural_replication.py
Embeddings are computed once, saved and hashed, then reused for every seed/stage.
No encoder training, validation selection, or test-set fitting is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

from retrieval_audit import (DATA, FRACTIONS, ROOT, SOURCES, aggregate, bank_hash,
                             csv_write, json_write, load_dataset, make_banks,
                             metrics, sha256)

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
OUT = ROOT / "results" / "neural"
CACHE = ROOT / "models" / "hf_cache"
MODEL_FILES = ["config.json", "model.safetensors", "tokenizer_config.json",
               "tokenizer.json", "special_tokens_map.json", "vocab.txt",
               "modules.json", "1_Pooling/config.json", "sentence_bert_config.json",
               "README.md"]


def array_hash(array):
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(array.dtype.str.encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def encode(texts, tokenizer, model, device, batch_size):
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            inputs = tokenizer(texts[start:start + batch_size], padding=True,
                               truncation=True, max_length=256,
                               return_tensors="pt").to(device)
            hidden = model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            embeddings.append(F.normalize(pooled, p=2, dim=1).cpu().numpy())
            if start % (batch_size * 40) == 0:
                print(f"  encoded {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
    result = np.ascontiguousarray(np.concatenate(embeddings), dtype=np.float32)
    assert np.isfinite(result).all()
    assert np.allclose(np.linalg.norm(result, axis=1), 1.0, atol=1e-6)
    result.setflags(write=False)
    return result


def similarities(queries, training, device, batch_size=256):
    # Every candidate is scored exactly once with the same frozen representation.
    # Subset selection below cannot introduce bank-size-dependent roundoff.
    scores = np.empty((len(queries), len(training)), dtype=np.float32)
    with torch.inference_mode():
        bank = torch.tensor(training, device=device)
        for start in range(0, len(queries), batch_size):
            query = torch.tensor(queries[start:start + batch_size], device=device)
            scores[start:start + len(query)] = (query @ bank.T).cpu().numpy()
    assert np.isfinite(scores).all()
    scores.setflags(write=False)
    return scores


def predict(sim, bank_ids, train_labels, batch_size=256):
    """Exhaustive normalized-dot-product argmax, smallest row id for exact ties."""
    assert np.all(bank_ids[:-1] < bank_ids[1:])
    indices, scores, ties = [], [], []
    for start in range(0, len(sim), batch_size):
        values = sim[start:start + batch_size, bank_ids]
        selected = values.argmax(axis=1)
        best = values[np.arange(len(selected)), selected]
        indices.append(bank_ids[selected])
        scores.append(best)
        ties.append(np.count_nonzero(values == best[:, None], axis=1))
    neighbor = np.concatenate(indices)
    return {"pred": train_labels[neighbor], "neighbor": neighbor,
            "score": np.concatenate(scores), "ties": np.concatenate(ties)}


def validate_tie_policy():
    sim = np.asarray([[0.2, 0.9, 0.9, 0.1], [0, 0, 0, 0]], dtype=np.float32)
    labels = np.asarray(["a", "b", "c", "d"])
    result = predict(sim, np.asarray([1, 2, 3]), labels)
    assert np.array_equal(result["neighbor"], [1, 1])
    assert np.array_equal(result["ties"], [2, 3])


def experiment(dataset, seeds, tokenizer, model, device, batch_size, revision):
    start = time.perf_counter()
    train_texts, train_labels, test_texts, test_labels = load_dataset(dataset)
    directory = OUT / dataset
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Encoding {dataset}: {len(train_texts)} train, {len(test_texts)} test", flush=True)
    train_embedding = encode(train_texts, tokenizer, model, device, batch_size)
    test_embedding = encode(test_texts, tokenizer, model, device, batch_size)
    embedding_seconds = time.perf_counter() - start
    np.save(directory / "train_embeddings.npy", train_embedding, allow_pickle=False)
    np.save(directory / "test_embeddings.npy", test_embedding, allow_pickle=False)
    hashes = {"train_array_sha256": array_hash(train_embedding),
              "test_array_sha256": array_hash(test_embedding),
              "train_npy_sha256": file_hash(directory / "train_embeddings.npy"),
              "test_npy_sha256": file_hash(directory / "test_embeddings.npy")}
    source_records = [{"file": str((DATA / dataset / name).relative_to(ROOT)),
                       "source_url": url, "sha256": file_hash(DATA / dataset / name)}
                      for name, url in SOURCES[dataset].items()]
    score_start = time.perf_counter()
    sim = similarities(test_embedding, train_embedding, device)
    score_seconds = time.perf_counter() - score_start
    sim_hash = array_hash(sim)
    rows, trajectories, manifests = [], [], []
    full_bank_neighbor = None
    for seed in seeds:
        banks = make_banks(train_labels, seed)
        baseline = predict(sim, banks[0], train_labels)
        initial_correct = baseline["pred"] == test_labels
        ever_lost = np.zeros(len(test_labels), dtype=bool)
        previous = baseline
        previous_bank = banks[0]
        preds, neighbors, corrects = [], [], []
        for stage, (fraction, bank) in enumerate(zip(FRACTIONS, banks)):
            state = predict(sim, bank, train_labels)
            current_correct = state["pred"] == test_labels
            ever_lost |= initial_correct & ~current_correct
            changed = state["neighbor"] != previous["neighbor"]
            assert not np.isin(state["neighbor"][changed], previous_bank).any()
            assert np.all(state["score"] >= previous["score"])
            tied_change = changed & (state["score"] == previous["score"])
            assert np.all(state["neighbor"][tied_change] < previous["neighbor"][tied_change])
            m = metrics(state["pred"], baseline["pred"], test_labels)
            rows.append({"dataset": dataset, "seed": seed, "stage": stage,
                         "fraction": fraction, "bank_size": len(bank),
                         "test_size": len(test_labels), **m,
                         "initial_correct_count": int(initial_correct.sum()),
                         "ever_lost_initial_correct": int(ever_lost.sum()),
                         "ever_lost_rate_all_queries": float(ever_lost.mean()),
                         "ever_lost_rate_initial_correct": float(ever_lost.sum() / initial_correct.sum()),
                         "tied_top_queries": int(np.count_nonzero(state["ties"] > 1))})
            np.savez_compressed(directory / f"seed{seed}_stage{stage}_predictions.npz",
                                test_labels=test_labels, bank_ids=bank,
                                initial_correct=initial_correct,
                                ever_lost_initial_correct=ever_lost.copy(), **state)
            manifests.append({"seed": seed, "stage": stage, "fraction": fraction,
                              "bank_size": len(bank),
                              "bank_sha256": bank_hash(bank, train_texts, train_labels)})
            preds.append(state["pred"])
            neighbors.append(state["neighbor"])
            corrects.append(current_correct)
            previous, previous_bank = state, bank
            print(f"{dataset} seed={seed} fraction={fraction:.2f} accuracy={m['accuracy']:.5f} "
                  f"negative={m['negative_flips']} positive={m['positive_flips']} "
                  f"ever_lost={ever_lost.sum()}", flush=True)
        replay = predict(sim, banks[0], train_labels)
        assert all(np.array_equal(replay[key], baseline[key]) for key in baseline)
        if full_bank_neighbor is None:
            full_bank_neighbor = previous["neighbor"].copy()
        else:
            assert np.array_equal(full_bank_neighbor, previous["neighbor"])
        final_correct = previous["pred"] == test_labels
        trajectories.append({"dataset": dataset, "seed": seed,
                             "initial_accuracy": float(initial_correct.mean()),
                             "final_accuracy": float(final_correct.mean()),
                             "initial_correct": int(initial_correct.sum()),
                             "final_negative_flips": int(np.count_nonzero(initial_correct & ~final_correct)),
                             "final_positive_flips": int(np.count_nonzero(~initial_correct & final_correct)),
                             "ever_lost_initial_correct": int(ever_lost.sum()),
                             "ever_lost_rate_all_queries": float(ever_lost.mean()),
                             "ever_lost_rate_initial_correct": float(ever_lost.sum() / initial_correct.sum()),
                             "recovered_after_loss": int(np.count_nonzero(ever_lost & final_correct))})
        np.savez_compressed(directory / f"seed{seed}_trajectory.npz",
                            fractions=np.asarray(FRACTIONS), test_labels=test_labels,
                            predictions=np.stack(preds), neighbors=np.stack(neighbors),
                            correct=np.stack(corrects), ever_lost_initial_correct=ever_lost)
    assert array_hash(train_embedding) == hashes["train_array_sha256"]
    assert array_hash(test_embedding) == hashes["test_array_sha256"]
    assert array_hash(sim) == sim_hash
    json_write(directory / "embedding_manifest.json", {
        "dataset": dataset, "model": MODEL_ID, "model_revision": revision,
        "train_shape": list(train_embedding.shape), "test_shape": list(test_embedding.shape),
        "dtype": str(train_embedding.dtype), **hashes,
        "full_similarity_sha256": sim_hash,
        "immutability_checks_passed": True, "stable_replay_checks_passed": True,
        "all_seed_final_neighbors_identical": True, "sources": source_records,
        "embedding_seconds": embedding_seconds, "scoring_seconds": score_seconds,
        "total_seconds": time.perf_counter() - start})
    csv_write(directory / "summary.csv", rows)
    csv_write(directory / "trajectories.csv", trajectories)
    json_write(directory / "bank_manifest.json", manifests)
    return rows, trajectories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    validate_tie_policy()
    print(f"Loading {MODEL_ID} on {device}", flush=True)
    snapshot = Path(snapshot_download(repo_id=MODEL_ID, revision=args.revision,
                                     cache_dir=str(CACHE), allow_patterns=MODEL_FILES,
                                     local_files_only=args.offline))
    revision = snapshot.name
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModel.from_pretrained(snapshot, local_files_only=True).to(device).eval()
    model.requires_grad_(False)
    files = [{"file": str(p.relative_to(snapshot)), "sha256": file_hash(p),
              "bytes": p.stat().st_size} for p in sorted(snapshot.rglob("*")) if p.is_file()]
    json_write(OUT / "environment.json", {
        "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
        "transformers": transformers.__version__, "numpy": np.__version__,
        "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "cuda": torch.version.cuda, "model": MODEL_ID, "model_revision": revision,
        "model_card": "https://huggingface.co/" + MODEL_ID,
        "model_files": files, "max_length": 256, "batch_size": args.batch_size,
        "pooling": "attention-mask-aware mean pooling followed by L2 normalization",
        "encoder_dtype": "float32", "similarity_dtype": "float32", "tf32": False,
        "deterministic_algorithms": True, "seeds": args.seeds, "fractions": FRACTIONS,
        "script_sha256": sha256(Path(__file__).read_bytes()),
        "bank_script_sha256": file_hash(Path(__file__).with_name("retrieval_audit.py")),
        "protocol": "fixed label set; nested stratified training banks; official in-scope test set; frozen encoder",
        "tie_policy": "smallest original training row id among exactly equal float32 scores",
        "scope": "neural retrieval diagnostic, not generative LLM or full HCL replication",
        "pretraining_contamination": "pretrained encoder overlap with benchmark text was not audited"})
    rows, trajectories = [], []
    for dataset in args.datasets:
        current, paths = experiment(dataset, args.seeds, tokenizer, model, device,
                                    args.batch_size, revision)
        rows.extend(current)
        trajectories.extend(paths)
    csv_write(OUT / "aggregate.csv", aggregate(rows, ["dataset", "stage", "fraction"],
              ["accuracy", "negative_flips", "positive_flips", "negative_flip_rate", "positive_flip_rate",
               "ever_lost_initial_correct", "ever_lost_rate_all_queries", "ever_lost_rate_initial_correct"]))
    csv_write(OUT / "trajectory_aggregate.csv", aggregate(trajectories, ["dataset"],
              ["initial_accuracy", "final_accuracy", "initial_correct", "final_negative_flips",
               "final_positive_flips", "ever_lost_initial_correct", "ever_lost_rate_all_queries",
               "ever_lost_rate_initial_correct", "recovered_after_loss"]))
    json_write(OUT / "runtime.json", {"total_elapsed_seconds": time.perf_counter() - start,
                                      "all_checks_passed": True})
    print("All frozen-embedding, nesting, paired-flip, tie, replay, and final-bank checks passed.", flush=True)


if __name__ == "__main__":
    main()
