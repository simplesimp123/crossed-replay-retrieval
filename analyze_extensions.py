"""Extend the bank-growth audit using saved predictions only.

Run from the workspace: python paper/analyze_extensions.py
No encoder inference, TF-IDF fitting, nearest-neighbor search, or data download
is performed. All row indices below are zero-based original dataset row IDs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments"))
from retrieval_audit import FRACTIONS, aggregate, csv_write, json_write, load_dataset

OUT = ROOT / "results" / "extended"
DATASETS = ("clinc150", "banking77")
SEEDS = tuple(range(5))
STATES = ("lexical01", "lexical10", "lexical11", "neural")
PATTERNS = ["1" + "".join(bits) for bits in itertools.product("01", repeat=4)]


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def count(mask):
    return int(np.count_nonzero(mask))


def summarize(rows, groups, metrics):
    return aggregate(rows, groups, metrics)


def save(name, rows):
    csv_write(OUT / f"{name}.csv", rows)


def trajectory_row(dataset, seed, state, correct):
    n = correct.shape[1]
    initial = correct[0]
    denominator = count(initial)
    ever_wrong = initial & np.any(~correct, axis=0)
    never_wrong = initial & np.all(correct, axis=0)
    recovered = ever_wrong & correct[-1]
    final_wrong = initial & ~correct[-1]
    categories = {"never_wrong": never_wrong, "recovered": recovered,
                  "final_wrong": final_wrong}
    assert np.array_equal(never_wrong | recovered | final_wrong, initial)
    assert not np.any(never_wrong & recovered | never_wrong & final_wrong | recovered & final_wrong)
    assert np.array_equal(ever_wrong, recovered | final_wrong)
    row = dict(dataset=dataset, seed=seed, state=state, test_size=n,
               initial_correct=denominator, initial_accuracy=float(initial.mean()),
               final_accuracy=float(correct[-1].mean()),
               final_positive_flips=count(~initial & correct[-1]),
               final_positive_flip_rate=float((~initial & correct[-1]).mean()))
    for key, mask in {**categories, "ever_wrong": ever_wrong}.items():
        row[key + "_count"] = count(mask)
        row[key + "_rate_all"] = count(mask) / n
        row[key + "_rate_initial"] = count(mask) / denominator
    assert sum(row[key + "_count"] for key in categories) == denominator
    assert row["ever_wrong_count"] == row["recovered_count"] + row["final_wrong_count"]
    assert count(correct[-1]) - denominator == row["final_positive_flips"] - row["final_wrong_count"]
    row["recovery_fraction_of_ever_wrong"] = count(recovered) / count(ever_wrong) if count(ever_wrong) else 0.0
    return row


def refresh_transition_row(dataset, seed, bank, gold, before, after):
    if gold.ndim != 1 or gold.size == 0 or before.shape != gold.shape or after.shape != gold.shape:
        raise ValueError('Refresh comparisons require paired, nonempty prediction vectors.')
    initial = before == gold
    refreshed = after == gold
    gained = ~initial & refreshed
    lost = initial & ~refreshed
    assert count(gained) - count(lost) == count(refreshed) - count(initial)
    return dict(dataset=dataset, seed=seed, bank=bank, test_size=len(gold),
                before_correct=count(initial), after_correct=count(refreshed),
                corrected=count(gained), newly_wrong=count(lost),
                correction_rate=100 * count(gained) / len(gold),
                new_error_rate=100 * count(lost) / len(gold),
                net_effect_pp=100 * (count(gained) - count(lost)) / len(gold))


def refresh_audit():
    OUT.mkdir(parents=True, exist_ok=True)
    transitions, sources, identities = [], [], []
    for dataset in DATASETS:
        with (ROOT / 'results' / dataset / 'factorial.csv').open(encoding='utf-8', newline='') as stream:
            reported = {int(row['seed']): row for row in csv.DictReader(stream) if int(row['stage']) == 4}
        for seed in SEEDS:
            path = ROOT / 'results' / dataset / f'seed{seed}_stage4_predictions.npz'
            with np.load(path, allow_pickle=False) as archive:
                gold = archive['test_labels']
                predictions = {state: archive[f'{state}_pred'] for state in ('00', '01', '10', '11')}
            sources.append(dict(file=path.relative_to(ROOT).as_posix(), sha256=file_sha256(path)))
            for state, prediction in predictions.items():
                assert abs(float((prediction == gold).mean()) - float(reported[seed]['A' + state])) < 1e-12
            initial = refresh_transition_row(dataset, seed, 'initial', gold, predictions['00'], predictions['10'])
            expanded = refresh_transition_row(dataset, seed, 'expanded', gold, predictions['01'], predictions['11'])
            transitions.extend([initial, expanded])
            gain_shift = expanded['correction_rate'] - initial['correction_rate']
            loss_shift = expanded['new_error_rate'] - initial['new_error_rate']
            interaction = expanded['net_effect_pp'] - initial['net_effect_pp']
            assert abs(interaction - gain_shift + loss_shift) < 1e-12
            identities.append(dict(dataset=dataset, seed=seed, correction_shift_pp=gain_shift,
                                   new_error_shift_pp=loss_shift, interaction_pp=interaction,
                                   sign_reversal=initial['net_effect_pp'] < 0 < expanded['net_effect_pp']))
    metrics = ['before_correct', 'after_correct', 'corrected', 'newly_wrong',
               'correction_rate', 'new_error_rate', 'net_effect_pp']
    aggregated = summarize(transitions, ['dataset', 'bank'], metrics)
    with (OUT / 'scorer_effects_final.csv').open(encoding='utf-8', newline='') as stream:
        expected = {row['dataset']: row for row in csv.DictReader(stream)}
    for row in aggregated:
        bank_key = 'old' if row['bank'] == 'initial' else 'new'
        for statistic in ['mean', 'sd']:
            assert abs(row['net_effect_pp_' + statistic] -
                       float(expected[row['dataset']][f'scorer_effect_{bank_key}_bank_pp_{statistic}'])) < 1e-10
    save('refresh_flip_seed', transitions)
    save('refresh_flip_aggregate', aggregated)
    verification = dict(
        status='passed', analysis_script_sha256=file_sha256(Path(__file__)),
        prediction_archives=len(sources), paired_refresh_comparisons=len(transitions),
        source_accuracy_matches=True, gain_minus_loss_identities=True,
        reference_states={'initial': '00 -> 10', 'expanded': '01 -> 11'},
        denominator='All test queries; rates in percent and net effects in percentage points.',
        aggregation='Mean and sample SD across the same five paired bank seeds, not independent datasets.',
        net_effects_match_previous_report=True, paired_interactions=identities,
        additional_model_calls=0, additional_vectorizer_fits=0, additional_retrieval_searches=0,
        sources=sources, limitation='A query-level accounting of the contrast, not separate attribution to vocabulary or IDF.')
    json_write(OUT / 'refresh_flip_verification.json', verification)
    print(json.dumps({'verification': verification['status'], 'comparisons': len(transitions),
                      'aggregate': aggregated, 'additional_model_calls': 0}, indent=2))
    return aggregated, verification


def crossed_query_masks(predictions, gold):
    if (gold.ndim != 1 or gold.size == 0 or set(predictions) != {'00', '01', '10', '11'}
            or any(value.shape != gold.shape for value in predictions.values())):
        raise ValueError('Crossed cases require four paired nonempty prediction vectors.')
    correct = {state: value == gold for state, value in predictions.items()}
    return {
        'old_loss_full_gain': correct['00'] & ~correct['10'] & ~correct['01'] & correct['11'],
        'old_gain_full_loss': ~correct['00'] & correct['10'] & correct['01'] & ~correct['11'],
    }


def sample_audit():
    dataset = 'banking77'
    train_texts, train_labels, test_texts, gold = load_dataset(dataset)
    loaded, sources, frequencies, cases, details = {}, [], [], [], []

    def read_pack(path):
        if path not in loaded:
            with np.load(path, allow_pickle=False) as archive:
                loaded[path] = {key: archive[key] for key in archive.files}
            assert np.array_equal(loaded[path]['test_labels'], gold)
            sources.append(dict(file=path.relative_to(ROOT).as_posix(), sha256=file_sha256(path)))
        return loaded[path]

    def describe(case_id, query, pack, prefix, state, stage, bank_ids):
        neighbor = int(pack[prefix + 'neighbor'][query])
        prediction = str(pack[prefix + 'pred'][query])
        assert prediction == str(train_labels[neighbor]) and neighbor in bank_ids
        return dict(case_id=case_id, dataset=dataset, seed=0, test_index=query,
                    query=test_texts[query], gold=str(gold[query]), state=state, stage=stage,
                    bank_size=len(bank_ids), prediction=prediction, correct=prediction == gold[query],
                    neighbor_index=neighbor, neighbor_text=train_texts[neighbor],
                    cosine=float(pack[prefix + 'score'][query]),
                    exact_top_tie_count=int(pack[prefix + 'ties'][query]))

    for seed in SEEDS:
        pack = read_pack(ROOT / 'results' / dataset / f'seed{seed}_stage4_predictions.npz')
        masks = crossed_query_masks({state: pack[state + '_pred'] for state in ('00', '01', '10', '11')}, gold)
        frequencies.append(dict(seed=seed, test_queries=len(gold),
                                **{name: count(mask) for name, mask in masks.items()}))
        if seed == 0:
            selected = np.flatnonzero(masks['old_loss_full_gain'])
            if not selected.size:
                raise ValueError('No matching query-level reversal exists at the fixed selection seed.')
            query = int(selected[0])
            initial_bank = read_pack(ROOT / 'results' / dataset / 'seed0_stage0_predictions.npz')['bank_ids']
            case_id = 'banking77_crossed_refresh_test' + str(query)
            records = [describe(case_id, query, pack, state + '_', state, 4,
                                initial_bank if state[1] == '0' else pack['bank_ids'])
                       for state in ('00', '10', '01', '11')]
            for record in records:
                record['neighbor_initially_available'] = record['neighbor_index'] in initial_bank
            assert [record['correct'] for record in records] == [True, False, False, True]
            cases.append(dict(case_id=case_id, kind='crossed_refresh_reversal', test_index=query,
                              query=test_texts[query], gold=str(gold[query]),
                              selection='seed 0; lowest test-row index with correctness 1001 in order 00,01,10,11',
                              records=records))
            details.extend(records)

    for family, kind in [('lexical01', 'final_regression'), ('neural', 'recovered')]:
        directory = ROOT / 'results' / dataset if family == 'lexical01' else ROOT / 'results/neural' / dataset
        packs = [read_pack(directory / f'seed0_stage{stage}_predictions.npz') for stage in range(5)]
        prefix = '01_' if family == 'lexical01' else ''
        correct = np.stack([pack[prefix + 'pred'] == gold for pack in packs])
        mask = correct[0] & (~correct[-1] if kind == 'final_regression' else np.any(~correct, axis=0) & correct[-1])
        selected = np.flatnonzero(mask)
        if not selected.size:
            raise ValueError(f'No query satisfies the fixed {kind} rule.')
        query = int(selected[0])
        case_id = f'{dataset}_{family}_{kind}_test{query}'
        records = [describe(case_id, query, pack, prefix, family, stage, pack['bank_ids'])
                   for stage, pack in enumerate(packs)]
        scores = [record['cosine'] for record in records]
        assert np.all(np.diff(scores) >= 0)
        for stage in range(1, 5):
            if records[stage]['neighbor_index'] != records[stage - 1]['neighbor_index']:
                assert records[stage]['neighbor_index'] not in packs[stage - 1]['bank_ids']
        cases.append(dict(case_id=case_id, kind=kind, test_index=query, query=test_texts[query],
                          gold=str(gold[query]), correctness_pattern=''.join('1' if value else '0' for value in correct[:, query]),
                          selection='seed 0; lowest original test-row index satisfying the archived event rule',
                          records=records))
        details.extend(records)
    report = dict(
        status='passed', dataset=dataset, analysis_script_sha256=file_sha256(Path(__file__)),
        selection_seed=0, selected_cases=len(cases), sampled_query_records=len(details),
        crossed_reversal_frequency_by_seed=frequencies, cases=cases, sources=sources,
        data_sources=[dict(file=(ROOT / 'data' / dataset / name).relative_to(ROOT).as_posix(),
                           sha256=file_sha256(ROOT / 'data' / dataset / name)) for name in ('train.csv', 'test.csv')],
        official_query_and_neighbor_labels_checked=True, bank_membership_checked=True,
        fixed_score_monotonicity_checked=True, changed_fixed_score_winners_are_new_records=True,
        additional_model_calls=0, additional_vectorizer_fits=0, additional_retrieval_searches=0,
        limitations=['Cases are event-selected illustrations, not representative samples.',
                     'The same test queries recur across seeds; summed seed/query counts are not unique queries.',
                     'Cosines from different refitted scorers are not calibrated against one another.',
                     'The crossed retrieval example is not evidence for the separate generative harness method.'])
    OUT.mkdir(parents=True, exist_ok=True)
    json_write(OUT / 'banking_sample_audit.json', report)
    columns = ['case_id', 'dataset', 'seed', 'test_index', 'query', 'gold', 'state', 'stage',
               'bank_size', 'prediction', 'correct', 'neighbor_index', 'neighbor_text', 'cosine', 'exact_top_tie_count']
    save('banking_sample_states', [{key: record[key] for key in columns} for record in details])
    print(json.dumps({'status': report['status'], 'cases': cases, 'counts_by_seed': frequencies,
                      'prediction_archives': len(sources), 'additional_model_calls': 0}, indent=2))
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    trajectories, adjacent, effects, strict_ties, patterns, diagnostics = [], [], [], [], [], []
    cases, case_stages, sources, protocol = [], [], [], []
    checks = dict(prediction_arrays=0, paired_adjacent_identities=0,
                  trajectory_partitions=0, pattern_partitions=0,
                  factorial_identities=0, fixed_scorer_cause_partitions=0,
                  retrieved_record_label_checks=0, bank_manifest_checks=0)
    case_rule = (
        "For each dataset at seed 0, choose the lowest original test-row index "
        "that is correct initially and wrong at the final stage, separately for "
        "lexical01 and neural. Also choose the lowest original test-row index "
        "in neural that is correct initially, wrong at one or more intermediate "
        "stages, and correct at the final stage. Include all five saved stages. "
        "These deterministic examples illustrate possible paths; they are not a "
        "representative sample or selected for a semantic theme."
    )
    for dataset in DATASETS:
        train_texts, train_labels, test_texts, gold = load_dataset(dataset)
        n = len(gold)
        lexical_manifest = json.loads((ROOT / "results" / dataset / "bank_manifest.json").read_text())
        neural_manifest = json.loads((ROOT / "results" / "neural" / dataset / "bank_manifest.json").read_text())
        sizes = sorted({(r["stage"], r["current_bank_size"]) for r in lexical_manifest})
        assert len(sizes) == 5
        protocol.append(dict(dataset=dataset, train_size=len(train_labels), test_size=n,
                             labels=len(set(train_labels)), seeds=list(SEEDS),
                             stages=list(range(5)), fractions=list(FRACTIONS),
                             bank_sizes=[size for stage, size in sizes],
                             lexical_prediction_files=25, neural_prediction_files=25,
                             lexical_state_query_stage_records=25 * n * 4,
                             neural_query_stage_records=25 * n))
        for seed in SEEDS:
            lexical, neural = [], []
            for stage in range(5):
                packs = []
                for family, folder in (("lexical", ROOT / "results" / dataset),
                                       ("neural", ROOT / "results" / "neural" / dataset)):
                    path = folder / f"seed{seed}_stage{stage}_predictions.npz"
                    sources.append(dict(file=str(path.relative_to(ROOT)).replace("\\", "/"),
                                        sha256=file_sha256(path)))
                    with np.load(path, allow_pickle=False) as archive:
                        packs.append({key: archive[key] for key in archive.files})
                    assert np.array_equal(packs[-1]["test_labels"], gold)
                lp, npack = packs
                assert np.array_equal(lp["bank_ids"], npack["bank_ids"])
                lm = next(r for r in lexical_manifest if r["seed"] == seed and r["stage"] == stage)
                nm = next(r for r in neural_manifest if r["seed"] == seed and r["stage"] == stage)
                assert lm["current_bank_sha256"] == nm["bank_sha256"]
                checks["bank_manifest_checks"] += 1
                if stage:
                    assert np.isin(lexical[-1]["bank_ids"], lp["bank_ids"]).all()
                lexical.append(lp)
                neural.append(npack)
                vals = {}
                for code in ("00", "01", "10", "11"):
                    pred = lp[f"{code}_pred"]
                    assert np.array_equal(pred, train_labels[lp[f"{code}_neighbor"]])
                    checks["retrieved_record_label_checks"] += n
                    checks["prediction_arrays"] += 1
                    vals[code] = float((pred == gold).mean())
                    if stage == 0:
                        assert np.array_equal(pred, lp["00_pred"])
                    assert np.array_equal(lp["00_pred"], lexical[0]["00_pred"])
                assert np.array_equal(npack["pred"], train_labels[npack["neighbor"]])
                checks["retrieved_record_label_checks"] += n
                checks["prediction_arrays"] += 1
                old_effect = (vals["10"] - vals["00"]) * 100
                new_effect = (vals["11"] - vals["01"]) * 100
                interaction = new_effect - old_effect
                bank_effect = (vals["01"] - vals["00"]) * 100
                total = (vals["11"] - vals["00"]) * 100
                assert abs(interaction - 100 * (vals["11"] - vals["10"] - vals["01"] + vals["00"])) < 1e-10
                assert abs(total - bank_effect - old_effect - interaction) < 1e-10
                checks["factorial_identities"] += 1
                effects.append(dict(dataset=dataset, seed=seed, stage=stage, fraction=FRACTIONS[stage],
                                    A00=vals["00"], A01=vals["01"], A10=vals["10"], A11=vals["11"],
                                    scorer_effect_old_bank_pp=old_effect,
                                    scorer_effect_new_bank_pp=new_effect,
                                    interaction_pp=interaction,
                                    bank_effect_frozen_scorer_pp=bank_effect,
                                    total_change_pp=total))
            for state in STATES:
                packs = neural if state == "neural" else lexical
                prefix = "" if state == "neural" else state[-2:] + "_"
                pred = np.stack([pack[prefix + "pred"] for pack in packs])
                correct = pred == gold[None, :]
                scores = np.stack([pack[prefix + "score"] for pack in packs])
                neighbors = np.stack([pack[prefix + "neighbor"] for pack in packs])
                ties = np.stack([pack[prefix + "ties"] for pack in packs])
                tr = trajectory_row(dataset, seed, state, correct)
                trajectories.append(tr)
                checks["trajectory_partitions"] += 1
                encoded = np.asarray(["".join("1" if b else "0" for b in column) for column in correct.T])
                pattern_sum = 0
                for pattern in PATTERNS:
                    total = count(encoded == pattern)
                    pattern_sum += total
                    category = "never_wrong" if pattern == "11111" else "recovered" if pattern[-1] == "1" else "final_wrong"
                    patterns.append(dict(dataset=dataset, seed=seed, state=state, pattern=pattern,
                                         category=category, test_size=n,
                                         initial_correct=tr["initial_correct"], count=total,
                                         rate_all=total / n, rate_initial=total / tr["initial_correct"]))
                assert pattern_sum == tr["initial_correct"]
                checks["pattern_partitions"] += 1
                for stage in range(5):
                    initial_lost = correct[0] & ~correct[stage]
                    diagnostics.append(dict(dataset=dataset, seed=seed, state=state,
                                            stage=stage, fraction=FRACTIONS[stage], test_size=n,
                                            zero_top_score_count=count(scores[stage] == 0),
                                            zero_top_score_rate=count(scores[stage] == 0) / n,
                                            tied_top_count=count(ties[stage] > 1),
                                            tied_top_rate=count(ties[stage] > 1) / n,
                                            initially_correct_current_wrong=count(initial_lost),
                                            regressions_with_zero_top_score=count(initial_lost & (scores[stage] == 0)),
                                            regressions_with_tied_top=count(initial_lost & (ties[stage] > 1))))
                    if stage == 0:
                        continue
                    loss = correct[stage - 1] & ~correct[stage]
                    gain = ~correct[stage - 1] & correct[stage]
                    assert count(gain) - count(loss) == count(correct[stage]) - count(correct[stage - 1])
                    checks["paired_adjacent_identities"] += 1
                    adjacent.append(dict(dataset=dataset, seed=seed, state=state,
                                         from_stage=stage - 1, to_stage=stage,
                                         from_fraction=FRACTIONS[stage - 1], to_fraction=FRACTIONS[stage],
                                         test_size=n, negative_flips=count(loss), positive_flips=count(gain),
                                         negative_flip_rate=count(loss) / n, positive_flip_rate=count(gain) / n,
                                         accuracy_before=float(correct[stage - 1].mean()),
                                         accuracy_after=float(correct[stage].mean()),
                                         accuracy_change_pp=100 * (count(gain) - count(loss)) / n,
                                         prediction_changes=count(pred[stage - 1] != pred[stage])))
                if state in ("lexical01", "neural"):
                    final_loss = correct[0] & ~correct[-1]
                    strict = final_loss & (scores[-1] > scores[0])
                    tie = final_loss & (scores[-1] == scores[0])
                    assert np.all(scores[-1] >= scores[0])
                    assert np.array_equal(strict | tie, final_loss)
                    assert not np.any(strict & tie)
                    assert np.all(neighbors[-1][tie] < neighbors[0][tie])
                    assert not np.isin(neighbors[-1][final_loss], packs[0]["bank_ids"]).any()
                    delta = scores[-1][final_loss].astype(np.float64) - scores[0][final_loss].astype(np.float64)
                    strict_ties.append(dict(dataset=dataset, seed=seed, state=state, test_size=n,
                                            final_regressions=count(final_loss),
                                            strict_higher_count=count(strict), exact_tie_count=count(tie),
                                            strict_higher_rate_all=count(strict) / n, exact_tie_rate_all=count(tie) / n,
                                            strict_fraction_of_regressions=count(strict) / count(final_loss),
                                            tie_fraction_of_regressions=count(tie) / count(final_loss),
                                            zero_initial_score_regressions=count(final_loss & (scores[0] == 0)),
                                            zero_final_score_regressions=count(final_loss & (scores[-1] == 0)),
                                            winner_score_increase_min=float(delta.min()),
                                            winner_score_increase_q25=float(np.quantile(delta, 0.25)),
                                            winner_score_increase_median=float(np.median(delta)),
                                            winner_score_increase_q75=float(np.quantile(delta, 0.75)),
                                            winner_score_increase_max=float(delta.max())))
                    checks["fixed_scorer_cause_partitions"] += 1
                    if seed == 0:
                        selections = [("final_regression", final_loss)]
                        if state == "neural":
                            selections.append(("recovered", correct[0] & np.any(~correct, axis=0) & correct[-1]))
                        for kind, mask in selections:
                            assert count(mask) > 0
                            q = int(np.flatnonzero(mask)[0])
                            case_id = f"{dataset}_{state}_{kind}_test{q}"
                            case = dict(case_id=case_id, dataset=dataset, state=state, seed=seed,
                                        kind=kind, test_index=q, query=test_texts[q], gold=str(gold[q]),
                                        correctness_pattern=str(encoded[q]), inclusion_rule=case_rule, stages=[])
                            for stage in range(5):
                                neighbor = int(neighbors[stage, q])
                                record = dict(case_id=case_id, dataset=dataset, state=state, seed=seed,
                                              kind=kind, test_index=q, query=test_texts[q], gold=str(gold[q]),
                                              correctness_pattern=str(encoded[q]), stage=stage,
                                              fraction=FRACTIONS[stage], bank_size=len(packs[stage]["bank_ids"]),
                                              correct=bool(correct[stage, q]), prediction=str(pred[stage, q]),
                                              neighbor_index=neighbor, neighbor_text=train_texts[neighbor],
                                              neighbor_label=str(train_labels[neighbor]),
                                              cosine=float(scores[stage, q]), exact_top_tie_count=int(ties[stage, q]))
                                case_stages.append(record)
                                case["stages"].append(record)
                            cases.append(case)

    trajectory_metrics = [key for key in trajectories[0] if key not in ("dataset", "seed", "state", "test_size")]
    ta = summarize(trajectories, ["dataset", "state"], trajectory_metrics)
    save("trajectory_partition_seed", trajectories)
    save("trajectory_partition_aggregate", ta)
    save("adjacent_flips_seed", adjacent)
    save("adjacent_flips_aggregate", summarize(adjacent, ["dataset", "state", "from_stage", "to_stage", "from_fraction", "to_fraction"],
                                             ["negative_flips", "positive_flips", "negative_flip_rate", "positive_flip_rate", "accuracy_change_pp", "prediction_changes"]))
    effect_metrics = [key for key in effects[0] if key not in ("dataset", "seed", "stage", "fraction")]
    ea = summarize(effects, ["dataset", "stage", "fraction"], effect_metrics)
    save("scorer_effects_seed", effects)
    save("scorer_effects_aggregate", ea)
    save("scorer_effects_final", [row for row in ea if row["stage"] == 4])
    tie_metrics = [key for key in strict_ties[0] if key not in ("dataset", "seed", "state", "test_size")]
    sta = summarize(strict_ties, ["dataset", "state"], tie_metrics)
    save("strict_tie_seed", strict_ties)
    save("strict_tie_aggregate", sta)
    save("correctness_patterns_seed", patterns)
    save("correctness_patterns_aggregate", summarize(patterns, ["dataset", "state", "pattern", "category"], ["count", "rate_all", "rate_initial"]))
    save("score_diagnostics_seed", diagnostics)
    save("score_diagnostics_aggregate", summarize(diagnostics, ["dataset", "state", "stage", "fraction"],
                                                 [key for key in diagnostics[0] if key not in ("dataset", "seed", "state", "stage", "fraction", "test_size")]))
    save("illustrative_case_stages", case_stages)
    json_write(OUT / "illustrative_cases.json", dict(inclusion_rule=case_rule, cases=cases))
    metadata = dict(
        analysis_script="analyze_extensions.py", analysis_script_sha256=file_sha256(Path(__file__)),
        python=sys.version, numpy=np.__version__, platform=platform.platform(),
        sources=sources, protocol=protocol,
        prediction_npz_files_read=len(sources), saved_prediction_arrays_checked=checks["prediction_arrays"],
        query_stage_prediction_records=sum(row["lexical_state_query_stage_records"] + row["neural_query_stage_records"] for row in protocol),
        additional_model_runs=0, additional_vectorizer_fits=0, additional_retrieval_searches=0,
        source_of_scores="Saved exact top-1 float32 cosine scores in prediction NPZ archives.",
        source_of_query_and_neighbor_text="retrieval_audit.load_dataset; official local train/test rows.",
        seeds=list(SEEDS), fractions=list(FRACTIONS),
        state_definitions={"lexical01": "initial TF-IDF scorer, growing bank", "lexical10": "refitted TF-IDF scorer, initial bank",
                           "lexical11": "refitted TF-IDF scorer, growing bank", "neural": "frozen MiniLM scorer, growing bank"},
        denominators={"rate_all": "all official test queries", "rate_initial": "queries correct at stage 0 within the same seed/state",
                      "negative_flip_rate": "all official test queries; adjacent-stage loss, never stage-0-relative",
                      "positive_flip_rate": "all official test queries; adjacent-stage gain, never stage-0-relative"},
        trajectory_partition={"never_wrong": "correct at every stage", "recovered": "initially correct, wrong at least once, final correct",
                              "final_wrong": "initially correct, final wrong (may include earlier recovery and later relapse)",
                              "ever_wrong": "recovered + final_wrong; union over five measured stages only"},
        aggregation="Unweighted mean and sample SD (ddof=1) across five seed-level values; no pooled rate substituted for mean conditional rate.",
        seed_unit="Within-class bank sample/order; same fixed test set. SD is bank-order variability, not independent-dataset confidence.",
        score_attribution="Strict higher and exact tie compare final winning score with initial winning score under a fixed scorer. Ties are exact stored float32 equality, not rounded display values.",
        margin_limitation="Winner-score increase is reported, not the class margin. Top-1 archives alone do not contain best-correct/best-incorrect or top-2 competitor scores; no class-margin distribution is inferred.",
        illustrative_case_rule=case_rule, checks=checks, all_assertions_passed=True,
        outputs=[path.name for path in sorted(OUT.glob("*.csv"))] + ["illustrative_cases.json", "metadata.json", "interpretation.md"],
    )
    json_write(OUT / "metadata.json", metadata)

    notes = ["# Saved-prediction extension audit", "",
             "All results below reuse existing predictions. No model inference, TF-IDF fitting, or retrieval search was run.", "",
             "## Trajectories among initially correct queries", "",
             "Never wrong, recovered, and final wrong form a disjoint exhaustive partition of stage-0-correct queries. "
             "Recovered means wrong at a measured intermediate stage but correct at the final stage. Final wrong includes any path ending wrong, "
             "including a possible earlier recovery and later relapse. Ever wrong = recovered + final wrong. "
             "The five measurements cannot detect errors between measured bank fractions.", "",
             "Rates below are mean ± sample SD across five bank orders. Percentage values have all queries as denominator unless explicitly conditional.", "",
             "| Dataset | State | Ever wrong (%) | Final wrong (%) | Recovered (%) | Ever wrong / initially correct (%) |",
             "|---|---|---:|---:|---:|---:|"]
    for row in ta:
        def pct(key):
            return f"{100 * row[key + '_mean']:.2f} ± {100 * row[key + '_sd']:.2f}"
        notes.append(f"| {row['dataset']} | {row['state']} | {pct('ever_wrong_rate_all')} | {pct('final_wrong_rate_all')} | {pct('recovered_rate_all')} | {pct('ever_wrong_rate_initial')} |")
    notes += ["", "## Scorer effects", "",
              "Old-bank scorer effect is 100(A10−A00); new-bank scorer effect is 100(A11−A01). "
              "Their difference is the factorial interaction. Values are paired within each seed before aggregation. "
              "The scorer refresh changes the vocabulary as well as IDF weights.", "",
              "| Dataset | Old-bank scorer effect (pp) | New-bank scorer effect (pp) | Interaction (pp) |",
              "|---|---:|---:|---:|"]
    for row in ea:
        if row["stage"] == 4:
            notes.append(f"| {row['dataset']} | {row['scorer_effect_old_bank_pp_mean']:.2f} ± {row['scorer_effect_old_bank_pp_sd']:.2f} | "
                         f"{row['scorer_effect_new_bank_pp_mean']:.2f} ± {row['scorer_effect_new_bank_pp_sd']:.2f} | "
                         f"{row['interaction_pp_mean']:.2f} ± {row['interaction_pp_sd']:.2f} |")
    notes += ["", "## Strict score increases versus exact ties", "",
              "This attribution is valid only for the fixed-scorer states lexical01 and neural. "
              "A final regression must select a newly added row. The new winner either has a strictly larger saved cosine than "
              "the initial winner, or ties exactly and wins by its smaller original row ID. Equality uses saved float32 values without rounding.", "",
              "| Dataset | State | Final regressions, mean count | Strict-higher, mean count | Exact-tie, mean count |",
              "|---|---|---:|---:|---:|"]
    for row in sta:
        notes.append(f"| {row['dataset']} | {row['state']} | {row['final_regressions_mean']:.1f} | {row['strict_higher_count_mean']:.1f} | {row['exact_tie_count_mean']:.1f} |")
    notes += ["", "The score-increase quantiles are per-seed distributions within final regressions. "
              "Their aggregate file averages the seed-level quantiles; it is not a pooled quantile. "
              "A score increase is not a class margin, because archived top-1 results omit best competing correct/incorrect scores.", "",
              "## Adjacent transitions and pattern counts", "",
              "Adjacent losses and gains compare actual predictions at stage t−1 and t. They use all queries as denominator. "
              "For each row, the accuracy change equals gains minus losses divided by test size. "
              "Summing adjacent losses counts loss events, not unique queries. "
              "All sixteen possible five-bit correctness patterns beginning with 1 are emitted, including zeros, so means and SDs use five seeds for each pattern.", "",
              "## Illustrative examples", "", case_rule, "",
              "Query and training-record text is copied from the local official split by original zero-based row index. "
              "Each prediction is checked against the corresponding training-record label. "
              "The file includes exact saved cosines and tie counts for every stage.", "",
              "## Verification and scope", "",
              f"Read {len(sources)} prediction archives and checked {checks['prediction_arrays']} state prediction arrays "
              f"({metadata['query_stage_prediction_records']:,} query-stage records, including the replay state 00). "
              "All partition, gain/loss, scorer-interaction, shared-bank, retrieval-label, and strict/tie attribution assertions passed. "
              "Source hashes and explicit denominators are in metadata.json. "
              "Observed variation is variation over five bank samples/orders, not a confidence interval over new datasets. "
              "This remains a retrieval diagnostic, not an LLM generation or full continual-learning benchmark.", ""]
    (OUT / "interpretation.md").write_text("\n".join(notes), encoding="utf-8")
    print(json.dumps({"output": str(OUT), "files": len(metadata["outputs"]), "checks": checks,
                      "query_stage_prediction_records": metadata["query_stage_prediction_records"],
                      "all_assertions_passed": True}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--refresh-only', action='store_true',
                      help='Decompose final scorer refresh into paired corrections and new errors only.')
    mode.add_argument('--sample-cases', action='store_true',
                      help='Audit fixed-rule BANKING77 crossed, persistent-regression, and recovery examples.')
    arguments = parser.parse_args()
    if arguments.refresh_only:
        refresh_audit()
    elif arguments.sample_cases:
        sample_audit()
    else:
        main()
