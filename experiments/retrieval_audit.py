"""A paired, reproducible retrieval-bank growth audit on two public intent datasets.

This is a lexical nearest-neighbour diagnostic, not an LLM or HCL reproduction.
Run from the workspace: python experiments/retrieval_audit.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FRACTIONS = (0.1, 0.25, 0.5, 0.75, 1.0)
SOURCES = {
    "clinc150": {
        "data_full.json": "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json",
    },
    "banking77": {
        "train.csv": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
        "test.csv": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
    },
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def csv_write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def download(dataset):
    directory = DATA / dataset
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for filename, url in SOURCES[dataset].items():
        path = directory / filename
        if not path.exists():
            print(f"Downloading {url}", flush=True)
            request = urllib.request.Request(url, headers={"User-Agent": "retrieval-diagnostic/1.0"})
            with urllib.request.urlopen(request, timeout=180) as response:
                chunks = []
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
                blob = b''.join(chunks)
            path.write_bytes(blob)
        blob = path.read_bytes()
        records.append({"file": str(path.relative_to(ROOT)), "source_url": url,
                        "sha256": sha256(blob), "bytes": len(blob)})
    return records


def load_dataset(dataset):
    directory = DATA / dataset
    if dataset == "clinc150":
        source = json.loads((directory / "data_full.json").read_text(encoding="utf-8"))
        # The original benchmark's in-scope train/test partitions only. Validation
        # and out-of-scope data are not used to fit, select, or evaluate this audit.
        train, test = source["train"], source["test"]
    else:
        def read(name):
            with (directory / name).open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            return [(row["text"], row["category"]) for row in rows]
        train, test = read("train.csv"), read("test.csv")
    return ([x[0] for x in train], np.asarray([x[1] for x in train], dtype=str),
            [x[0] for x in test], np.asarray([x[1] for x in test], dtype=str))


def normalize_duplicate(text):
    return re.sub(r"\s+", " ", text.strip().casefold())


def duplicate_audit(train_texts, train_labels, test_texts, test_labels):
    train_map = defaultdict(list)
    test_map = defaultdict(list)
    for i, text in enumerate(train_texts):
        train_map[normalize_duplicate(text)].append(i)
    for i, text in enumerate(test_texts):
        test_map[normalize_duplicate(text)].append(i)
    overlap = sorted(set(train_map) & set(test_map))
    details = []
    for text in overlap:
        train_ids, test_ids = train_map[text], test_map[text]
        train_labs = sorted(set(train_labels[train_ids]))
        test_labs = sorted(set(test_labels[test_ids]))
        details.append({"normalized_text": text, "train_indices": train_ids,
                        "test_indices": test_ids, "train_labels": train_labs,
                        "test_labels": test_labs,
                        "label_conflict": len(set(train_labs + test_labs)) > 1})
    return {"normalization": "casefold, strip, collapse whitespace; no examples removed",
            "train_duplicate_extra_rows": sum(len(v) - 1 for v in train_map.values()),
            "test_duplicate_extra_rows": sum(len(v) - 1 for v in test_map.values()),
            "overlapping_unique_texts": len(overlap),
            "overlapping_test_rows": sum(len(test_map[t]) for t in overlap),
            "overlap_label_conflicts": sum(x["label_conflict"] for x in details),
            "overlap_details": details}


def make_banks(labels, seed):
    rng = np.random.default_rng(seed)
    class_orders = [rng.permutation(np.flatnonzero(labels == label))
                    for label in sorted(set(labels))]
    banks = []
    for fraction in FRACTIONS:
        bank = np.sort(np.concatenate([
            order[:max(1, int(np.ceil(fraction * len(order))))]
            for order in class_orders])).astype(np.int64)
        banks.append(bank)
    assert all(set(banks[i]).issubset(banks[i + 1]) for i in range(len(banks) - 1))
    assert all(set(labels[bank]) == set(labels) for bank in banks)
    return banks


def vectorizer():
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                           lowercase=True, norm="l2", max_features=30000,
                           min_df=1, dtype=np.float32)


def predict(query_matrix, bank_matrix, bank_ids, train_labels, batch_size=128):
    """Exact cosine argmax; ties resolved to smallest original training row id.

    bank_ids are sorted so numpy's first-index argmax gives the specified tie
    policy, including all-zero similarities. No approximate search is used.
    """
    assert np.all(bank_ids[:-1] < bank_ids[1:])
    choices, scores, ties = [], [], []
    for start in range(0, query_matrix.shape[0], batch_size):
        sim = (query_matrix[start:start + batch_size] @ bank_matrix.T).toarray()
        selected = sim.argmax(axis=1)
        best = sim[np.arange(len(selected)), selected]
        choices.append(bank_ids[selected])
        scores.append(best)
        ties.append(np.sum(sim == best[:, None], axis=1))
    indices = np.concatenate(choices)
    return {"pred": train_labels[indices], "neighbor": indices,
            "score": np.concatenate(scores), "ties": np.concatenate(ties)}


def metrics(pred, base, labels):
    correct = pred == labels
    initial_correct = base == labels
    loss = np.count_nonzero(initial_correct & ~correct)
    gain = np.count_nonzero(~initial_correct & correct)
    # This integer identity checks paired bookkeeping without rounding errors.
    assert int(correct.sum() - initial_correct.sum()) == int(gain - loss)
    return {"accuracy": float(correct.mean()), "correct_count": int(correct.sum()),
            "negative_flips": int(loss), "positive_flips": int(gain),
            "negative_flip_rate": float(loss / len(labels)),
            "positive_flip_rate": float(gain / len(labels)),
            "prediction_changes": int(np.count_nonzero(pred != base))}


def bank_hash(bank, texts, labels):
    payload = [(int(i), texts[i], str(labels[i])) for i in bank]
    return sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode())


def experiment(dataset, seeds, source_records):
    start = time.perf_counter()
    train_texts, train_labels, test_texts, test_labels = load_dataset(dataset)
    out = RESULTS / dataset
    out.mkdir(parents=True, exist_ok=True)
    duplicate = duplicate_audit(train_texts, train_labels, test_texts, test_labels)
    json_write(out / "dataset_audit.json", {
        "dataset": dataset, "train_rows": len(train_texts), "test_rows": len(test_texts),
        "train_class_counts": dict(sorted(Counter(train_labels).items())),
        "test_class_counts": dict(sorted(Counter(test_labels).items())),
        "sources": source_records, "duplicates": duplicate,
        "unused_partitions": ["validation", "out-of-scope"] if dataset == "clinc150" else [],
    })
    summary, factorial, examples, manifests = [], [], [], []
    for seed in seeds:
        seed_start = time.perf_counter()
        banks = make_banks(train_labels, seed)
        old_bank = banks[0]
        old_hash = bank_hash(old_bank, train_texts, train_labels)
        old_vec = vectorizer().fit([train_texts[i] for i in old_bank])
        old_train = old_vec.transform(train_texts)
        old_test = old_vec.transform(test_texts)
        baseline = predict(old_test, old_train[old_bank], old_bank, train_labels)
        for stage, (fraction, bank) in enumerate(zip(FRACTIONS, banks)):
            stage_start = time.perf_counter()
            assert old_hash == bank_hash(old_bank, train_texts, train_labels)
            # Re-evaluate 00 to verify that repeated identical retrieval is stable.
            s00 = predict(old_test, old_train[old_bank], old_bank, train_labels)
            assert np.array_equal(s00["pred"], baseline["pred"])
            assert np.array_equal(s00["neighbor"], baseline["neighbor"])
            s01 = predict(old_test, old_train[bank], bank, train_labels)
            new_vec = vectorizer().fit([train_texts[i] for i in bank])
            new_train = new_vec.transform(train_texts)
            new_test = new_vec.transform(test_texts)
            s10 = predict(new_test, new_train[old_bank], old_bank, train_labels)
            s11 = predict(new_test, new_train[bank], bank, train_labels)
            states = {"00": s00, "01": s01, "10": s10, "11": s11}
            if stage == 0:
                assert all(np.array_equal(s00["pred"], s["pred"]) for s in states.values())
            # Under a frozen scorer, a changed winning row must be a newly added
            # row. If it ties the old maximum, it must win the documented id tie.
            changed = s01["neighbor"] != s00["neighbor"]
            assert not np.isin(s01["neighbor"][changed], old_bank).any()
            assert np.all(s01["score"] >= s00["score"] - 1e-6)
            ties_changed = changed & (s01["score"] == s00["score"])
            assert np.all(s01["neighbor"][ties_changed] < s00["neighbor"][ties_changed])
            vals = {}
            arrays = {"test_labels": test_labels, "old_bank_ids": old_bank, "bank_ids": bank}
            for code, state in states.items():
                m = metrics(state["pred"], baseline["pred"], test_labels)
                vals[code] = m["accuracy"]
                summary.append({"dataset": dataset, "seed": seed, "stage": stage,
                                "fraction": fraction, "state": code,
                                "bank_size": len(old_bank) if code[1] == "0" else len(bank),
                                "old_bank_size": len(old_bank), "new_bank_size": len(bank),
                                "vocabulary_size": len(old_vec.vocabulary_) if code[0] == "0" else len(new_vec.vocabulary_),
                                "test_size": len(test_labels), **m,
                                "zero_similarity_queries": int(np.count_nonzero(state["score"] == 0)),
                                "tied_top_queries": int(np.count_nonzero(state["ties"] > 1))})
                for key, value in state.items():
                    arrays[f"{code}_{key}"] = value
            factorial.append({"dataset": dataset, "seed": seed, "stage": stage,
                              "fraction": fraction, "A00": vals["00"], "A01": vals["01"],
                              "A10": vals["10"], "A11": vals["11"],
                              "bank_effect_frozen_scorer": vals["01"] - vals["00"],
                              "refresh_effect_old_bank": vals["10"] - vals["00"],
                              "interaction": vals["11"] - vals["10"] - vals["01"] + vals["00"],
                              "total_change": vals["11"] - vals["00"]})
            check = factorial[-1]
            assert abs(check["total_change"] - check["bank_effect_frozen_scorer"]
                       - check["refresh_effect_old_bank"] - check["interaction"]) < 1e-12
            np.savez_compressed(out / f"seed{seed}_stage{stage}_predictions.npz", **arrays)
            manifests.append({"seed": seed, "stage": stage, "fraction": fraction,
                              "old_bank_sha256": old_hash,
                              "current_bank_sha256": bank_hash(bank, train_texts, train_labels),
                              "old_bank_size": len(old_bank), "current_bank_size": len(bank),
                              "stage_elapsed_seconds": time.perf_counter() - stage_start})
            # A transparent example sample: the first ten negative and first ten
            # positive flips by original test id, from seed 0 at the final stage.
            if seed == 0 and stage == len(FRACTIONS) - 1:
                for code in ("01", "10", "11"):
                    state = states[code]
                    bcorrect = baseline["pred"] == test_labels
                    ncorrect = state["pred"] == test_labels
                    for flip, mask in (("negative", bcorrect & ~ncorrect),
                                       ("positive", ~bcorrect & ncorrect)):
                        for q in np.flatnonzero(mask)[:10]:
                            old_id, new_id = baseline["neighbor"][q], state["neighbor"][q]
                            examples.append({"dataset": dataset, "seed": seed, "state": code,
                                             "flip": flip, "test_index": int(q),
                                             "query": test_texts[q], "gold": test_labels[q],
                                             "old_prediction": baseline["pred"][q],
                                             "new_prediction": state["pred"][q],
                                             "old_neighbor_index": int(old_id),
                                             "new_neighbor_index": int(new_id),
                                             "old_neighbor_text": train_texts[old_id],
                                             "new_neighbor_text": train_texts[new_id],
                                             "old_neighbor_cosine": float(baseline["score"][q]),
                                             "new_neighbor_cosine": float(state["score"][q])})
            print(f"{dataset} seed={seed} fraction={fraction:.2f} "
                  f"acc 00/01/10/11=" + "/".join(f"{vals[c]:.4f}" for c in states) +
                  f" fixed-scorer negative={summary[-3]['negative_flips']} "
                  f"elapsed={time.perf_counter()-stage_start:.1f}s", flush=True)
        print(f"{dataset} seed {seed} finished in {time.perf_counter()-seed_start:.1f}s", flush=True)
    csv_write(out / "summary.csv", summary)
    csv_write(out / "factorial.csv", factorial)
    csv_write(out / "flip_examples.csv", examples)
    json_write(out / "bank_manifest.json", manifests)
    json_write(out / "runtime.json", {"elapsed_seconds": time.perf_counter() - start,
                                      "seeds": seeds, "fractions": FRACTIONS})
    return summary, factorial


def aggregate(rows, fields, metrics_fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    result = []
    for key, group in sorted(groups.items()):
        row = dict(zip(fields, key))
        row["n_seeds"] = len(group)
        for metric in metrics_fields:
            values = np.asarray([x[metric] for x in group], dtype=float)
            row[metric + "_mean"] = float(values.mean())
            row[metric + "_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    provenance = {dataset: download(dataset) for dataset in args.datasets}
    json_write(DATA / "provenance.json", provenance)
    if args.download_only:
        return
    json_write(RESULTS / "environment.json", {
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        "script_sha256": sha256(Path(__file__).read_bytes()),
        "protocol": "fixed labels, nested stratified training bank growth; no test fitting or selection",
        "vectorizer": {"ngram_range": [1, 2], "sublinear_tf": True, "lowercase": True,
                       "norm": "l2", "max_features": 30000, "min_df": 1, "dtype": "float32"},
        "states": {"00": "initial scorer, initial bank", "01": "initial scorer, growing bank",
                   "10": "refitted scorer, initial bank", "11": "refitted scorer, growing bank"},
        "seed_unit": "stratified bank sample/order; same fixed test examples across all seeds and states",
        "tie_policy": "smallest original training row id among exact cosine ties",
    })
    summaries, factorials = [], []
    for dataset in args.datasets:
        summary, factorial = experiment(dataset, args.seeds, provenance[dataset])
        summaries.extend(summary)
        factorials.extend(factorial)
    csv_write(RESULTS / "aggregate.csv", aggregate(summaries, ["dataset", "stage", "fraction", "state"],
              ["accuracy", "negative_flip_rate", "positive_flip_rate", "negative_flips", "positive_flips"]))
    csv_write(RESULTS / "factorial_aggregate.csv", aggregate(factorials, ["dataset", "stage", "fraction"],
              ["bank_effect_frozen_scorer", "refresh_effect_old_bank", "interaction", "total_change"]))
    print("All paired identities, stable-replay checks, nesting checks, and tie checks passed.", flush=True)


if __name__ == "__main__":
    main()
