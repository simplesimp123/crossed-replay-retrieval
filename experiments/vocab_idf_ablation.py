"""Vocabulary vs. IDF decomposition in TF-IDF crossed replay.

Uses the exact same datasets, seeds (0..4), nested banks, tie-breaking, and
TfidfVectorizer settings as experiments/retrieval_audit.py.
Saves all outputs under results/extensions/vocab_idf/.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from retrieval_audit import (
    ROOT,
    FRACTIONS,
    download,
    load_dataset,
    make_banks,
    vectorizer,
    predict,
    metrics,
    csv_write,
    json_write,
)

OUT = ROOT / "results" / "extensions" / "vocab_idf"


def eval_pair(s0_test, s0_train, s1_test, s1_train, old_bank, full_bank, train_labels, test_labels):
    """Evaluate 2x2 crossed replay for a given (s0, s1) pair on (old_bank, full_bank)."""
    c00 = predict(s0_test, s0_train[old_bank], old_bank, train_labels)
    c01 = predict(s0_test, s0_train[full_bank], full_bank, train_labels)
    c10 = predict(s1_test, s1_train[old_bank], old_bank, train_labels)
    c11 = predict(s1_test, s1_train[full_bank], full_bank, train_labels)

    m00 = metrics(c00["pred"], c00["pred"], test_labels)
    m01 = metrics(c01["pred"], c00["pred"], test_labels)
    m10 = metrics(c10["pred"], c00["pred"], test_labels)
    m11 = metrics(c11["pred"], c00["pred"], test_labels)

    # Refresh-specific paired flips: 00 -> 10 (on B0) and 01 -> 11 (on B1)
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
        "sign_reversal": int(D0 < 0 and D1 > 0),
    }


def make_vec(**overrides):
    kwargs = dict(
        ngram_range=(1, 2),
        sublinear_tf=True,
        lowercase=True,
        norm="l2",
        max_features=30000,
        min_df=1,
        dtype=np.float32,
    )
    kwargs.update(overrides)
    return TfidfVectorizer(**kwargs)


def run_dataset(dataset: str, seeds=(0, 1, 2, 3, 4)):
    download(dataset)
    train_texts, train_labels, test_texts, test_labels = load_dataset(dataset)
    rows = []
    vocab_stats = []

    for seed in seeds:
        banks = make_banks(train_labels, seed)
        old_bank = banks[0]
        full_bank = banks[-1]
        old_texts = [train_texts[i] for i in old_bank]
        full_texts = [train_texts[i] for i in full_bank]

        # 1) s0 = (V0, IDF0) -- exact original vectorizer
        v0 = vectorizer().fit(old_texts)
        v0_train = v0.transform(train_texts)
        v0_test = v0.transform(test_texts)

        # 2) s1 = (V1, IDF1) -- exact original full refit
        v1 = vectorizer().fit(full_texts)
        v1_train = v1.transform(train_texts)
        v1_test = v1.transform(test_texts)

        # 3) s_idf = (V0, IDF1|_V0) -- fixed V0, IDF refitted on B1
        v_idf = make_vec(vocabulary=v0.vocabulary_, max_features=None).fit(full_texts)
        v_idf_train = v_idf.transform(train_texts)
        v_idf_test = v_idf.transform(test_texts)

        # 4) Vocab-only with IDF disabled (use_idf=False): V0 vs V1 (pure sublinear TF + L2)
        v0_noidf = make_vec(use_idf=False).fit(old_texts)
        v0_noidf_train = v0_noidf.transform(train_texts)
        v0_noidf_test = v0_noidf.transform(test_texts)
        v1_noidf = make_vec(use_idf=False).fit(full_texts)
        v1_noidf_train = v1_noidf.transform(train_texts)
        v1_noidf_test = v1_noidf.transform(test_texts)

        # 5) Vocab expansion keeping old IDF for V0∩V1 and B1 IDF for new terms V1\V0
        #    Plus also check uncapped max_features=None full refit
        v0_uncap = make_vec(max_features=None).fit(old_texts)
        v1_uncap = make_vec(max_features=None).fit(full_texts)
        v0_uncap_train, v0_uncap_test = v0_uncap.transform(train_texts), v0_uncap.transform(test_texts)
        v1_uncap_train, v1_uncap_test = v1_uncap.transform(train_texts), v1_uncap.transform(test_texts)
        v_idf_uncap = make_vec(vocabulary=v0_uncap.vocabulary_, max_features=None).fit(full_texts)
        v_idf_uncap_train, v_idf_uncap_test = v_idf_uncap.transform(train_texts), v_idf_uncap.transform(test_texts)

        # 6) Pure vocabulary expansion V0 -> V1_superset = V0 ∪ V1 (so no V0 terms dropped by 30k cap),
        #    using fixed B1 IDF vs fixed B0 IDF? Actually uncapped already has V0 ⊂ V1!
        set_v0 = set(v0.vocabulary_.keys())
        set_v1 = set(v1.vocabulary_.keys())
        set_v0_u = set(v0_uncap.vocabulary_.keys())
        set_v1_u = set(v1_uncap.vocabulary_.keys())
        vocab_stats.append({
            "dataset": dataset, "seed": seed,
            "V0": len(set_v0), "V1": len(set_v1),
            "V0_dropped_by_cap": len(set_v0 - set_v1),
            "V1_added": len(set_v1 - set_v0),
            "V0_uncapped": len(set_v0_u), "V1_uncapped": len(set_v1_u),
            "V0_u_subset_V1_u": int(set_v0_u.issubset(set_v1_u)),
        })

        # Evaluate each condition
        conditions = [
            ("full_refit", v0_test, v0_train, v1_test, v1_train),
            ("idf_only_fixed_V0", v0_test, v0_train, v_idf_test, v_idf_train),
            ("vocab_step_after_idf", v_idf_test, v_idf_train, v1_test, v1_train),
            ("vocab_only_no_idf", v0_noidf_test, v0_noidf_train, v1_noidf_test, v1_noidf_train),
            ("uncapped_full_refit", v0_uncap_test, v0_uncap_train, v1_uncap_test, v1_uncap_train),
            ("uncapped_idf_only", v0_uncap_test, v0_uncap_train, v_idf_uncap_test, v_idf_uncap_train),
            ("uncapped_vocab_after_idf", v_idf_uncap_test, v_idf_uncap_train, v1_uncap_test, v1_uncap_train),
        ]
        per_seed = {}
        for name, t0, tr0, t1, tr1 in conditions:
            res = eval_pair(t0, tr0, t1, tr1, old_bank, full_bank, train_labels, test_labels)
            per_seed[name] = res
            rows.append({"dataset": dataset, "seed": seed, "condition": name, **res})

        # Exact telescoping identity check: full_refit == idf_only_fixed_V0 + vocab_step_after_idf
        for k in ("D0", "D1", "I"):
            diff = abs(per_seed["full_refit"][k] - (per_seed["idf_only_fixed_V0"][k] + per_seed["vocab_step_after_idf"][k]))
            assert diff < 1e-12, f"Telescoping mismatch on {k}: {diff}"
            diff_u = abs(per_seed["uncapped_full_refit"][k] - (per_seed["uncapped_idf_only"][k] + per_seed["uncapped_vocab_after_idf"][k]))
            assert diff_u < 1e-12, f"Uncapped telescoping mismatch on {k}: {diff_u}"

    return rows, vocab_stats


def summarize(rows):
    from collections import defaultdict
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["condition"])].append(r)
    agg = []
    keys = ("A00", "A01", "A10", "A11", "D0", "D1", "I", "G0_S", "L0_S", "G1_S", "L1_S")
    for (ds, cond), grp in groups.items():
        row = {"dataset": ds, "condition": cond, "n_seeds": len(grp),
               "sign_reversals": sum(x["sign_reversal"] for x in grp)}
        for k in keys:
            vals = np.array([x[k] for x in grp], dtype=float)
            row[f"{k}_mean"] = float(vals.mean())
            row[f"{k}_sd"] = float(vals.std(ddof=1))
        row["D0_min"] = float(min(x["D0"] for x in grp))
        row["D0_max"] = float(max(x["D0"] for x in grp))
        row["D1_min"] = float(min(x["D1"] for x in grp))
        row["D1_max"] = float(max(x["D1"] for x in grp))
        agg.append(row)
    return agg


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows, all_vocab = [], []
    for ds in ("clinc150", "banking77"):
        r, v = run_dataset(ds)
        all_rows.extend(r)
        all_vocab.extend(v)
    agg = summarize(all_rows)
    csv_write(OUT / "per_seed.csv", all_rows)
    csv_write(OUT / "aggregate.csv", agg)
    csv_write(OUT / "vocab_stats.csv", all_vocab)

    print("=== VOCAB STATS ===")
    for ds in ("clinc150", "banking77"):
        sub = [x for x in all_vocab if x["dataset"] == ds]
        print(f"{ds}: V0={np.mean([x['V0'] for x in sub]):.0f}, V1={np.mean([x['V1'] for x in sub]):.0f}, "
              f"V0_dropped={np.mean([x['V0_dropped_by_cap'] for x in sub]):.1f}, "
              f"V1_added={np.mean([x['V1_added'] for x in sub]):.0f}, "
              f"V1_uncapped={np.mean([x['V1_uncapped'] for x in sub]):.0f}")

    print("\n=== AGGREGATE RESULTS (pp / %) ===")
    for r in agg:
        print(
            f"{r['dataset']:9s} | {r['condition']:24s} | "
            f"A00={100*r['A00_mean']:5.2f} A01={100*r['A01_mean']:5.2f} "
            f"A10={100*r['A10_mean']:5.2f} A11={100*r['A11_mean']:5.2f} | "
            f"D0={100*r['D0_mean']:+6.2f}±{100*r['D0_sd']:4.2f} "
            f"D1={100*r['D1_mean']:+6.2f}±{100*r['D1_sd']:4.2f} "
            f"I={100*r['I_mean']:+6.2f}±{100*r['I_sd']:4.2f} | "
            f"rev={r['sign_reversals']}/5 | "
            f"G0/L0={100*r['G0_S_mean']:4.2f}/{100*r['L0_S_mean']:4.2f} "
            f"G1/L1={100*r['G1_S_mean']:4.2f}/{100*r['L1_S_mean']:4.2f}"
        )


if __name__ == "__main__":
    main()
