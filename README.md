# Same Update, Opposite Effects: Crossed Replay for Continual Retrieval

Code, bank-generation manifests, saved per-query predictions, and extension analyses for **Same Update, Opposite Effects: Crossed Replay for Continual Retrieval**.

## Overview

When a retrieval system updates both its scorer and its external memory bank, evaluating a candidate scorer update against a single fixed companion bank can mischaracterize its deployed effect. This repository provides:

1. **Exact crossed-replay audit (`00`, `01`, `10`, `11`) and 5-checkpoint trajectory diagnostics** on official `CLINC150` (15,000 train / 4,500 test; 150 intents) and `BANKING77` (10,003 train / 3,080 test; 77 intents) across five deterministic nested bank orders (`seeds 0..4`).
2. **Saved per-query prediction archives (`.npz`) and bank manifests (`bank_manifest.json`)** verifying all 250 state summaries, paired positive/negative flip identities, and exact cosine tie-breaking checks without refitting.
3. **Additional mechanistic and learned-retriever analyses**:
   - **Updated learned neural retriever (`all-MiniLM-L6-v2`) crossed replay**: continual Supervised Contrastive (`SupCon`) updates on newly arrived records (`B1 \ B0`) and full `Cosine-CE` retraining (`B0 -> B1`).
   - **Exact Vocabulary vs. IDF decomposition**: additive split `(V0, IDF0) -> (V0, IDF1) -> (V1, IDF1)` isolating why BANKING77 reverses sign while CLINC150 does not.

## Deterministic Bank Orders & Seeds

All experiments share the exact same five nested bank orders (`seeds = [0, 1, 2, 3, 4]`), generated in `experiments/retrieval_audit.py` (`make_banks`):
- `rng = np.random.default_rng(seed)` permutes training indices independently within each sorted class label.
- At each checkpoint fraction `f in (0.10, 0.25, 0.50, 0.75, 1.00)`, the first `max(1, ceil(f * n_c))` records per class are retained and sorted by original zero-based training row ID (`B_0 subset B_1 ...`).
- Exact cosine top-1 retrieval resolves exact float32 score ties to the smallest original training row ID.
- SHA-256 hashes and sizes for every seed and stage are recorded in `results/banking77/bank_manifest.json`, `results/clinc150/bank_manifest.json`, and `results/neural/*/bank_manifest.json`.

## Quick Verification (No GPU or Download Needed)

To verify all 250 saved state summaries, paired flip accounting identities, shared lexical/neural bank IDs, and duplicate-overlap sensitivity directly from the archived `.npz` predictions:

```bash
python verify_results.py
```

## Full Reproduction from Scratch

Install recorded dependencies (Python 3.11+):

```bash
python -m pip install -r requirements.txt
```

### 1. Main Manuscript Experiments

The official `CLINC150` and `BANKING77` splits are downloaded automatically on first run and verified against `data/provenance.json`:

```bash
# Lexical TF-IDF 2x2 crossed replay and 5-checkpoint trajectories
python experiments/retrieval_audit.py

# Frozen all-MiniLM-L6-v2 (pinned revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41) trajectories
python experiments/neural_replication.py

# Recompute refresh flips, trajectory partitions, adjacent transitions, and audited query traces
python analyze_extensions.py
python analyze_extensions.py --refresh-only
python analyze_extensions.py --sample-cases
```

### 2. Extension Analyses (Updated Learned Retriever & Vocabulary/IDF Split)

```bash
# Separate Vocabulary vs. IDF updates: (V0, IDF0) -> (V0, IDF1) -> (V1, IDF1)
python experiments/vocab_idf_ablation.py

# End-to-end fine-tuned all-MiniLM-L6-v2 crossed replay (Continual SupCon & Full Cosine-CE)
python experiments/neural_retriever_updates.py --mode all
```

Precomputed 5-seed per-order and aggregate tables for these extensions are archived under:
- `results/extensions/vocab_idf/`
- `results/extensions/neural_supcon/`
- `results/extensions/neural_cosine_ce/`

## Repository Layout

- `experiments/retrieval_audit.py` — TF-IDF crossed replay and deterministic nested bank generator.
- `experiments/neural_replication.py` — Frozen `all-MiniLM-L6-v2` exact 1-NN replication.
- `experiments/vocab_idf_ablation.py` — Exact additive Vocabulary vs. IDF decomposition.
- `experiments/neural_retriever_updates.py` — Continual SupCon and full Cosine-CE fine-tuned `all-MiniLM-L6-v2` crossed replay.
- `verify_results.py` — Standalone audit verifying saved per-query predictions against summary tables.
- `analyze_extensions.py` — Refresh-flip, trajectory-partition, tie-attribution, and query-trace audits.
- `data/provenance.json` — Official dataset URLs and SHA-256 checksums.
- `results/` — Saved per-query `.npz` archives, bank manifests, and summary CSVs.
