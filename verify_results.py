"""Check saved predictions against the reported summaries, without refitting."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
checked = 0
clean_rows = []
for dataset in ['clinc150', 'banking77']:
    audit = json.loads((ROOT/'results'/dataset/'dataset_audit.json').read_text())
    overlap = [j for row in audit['duplicates']['overlap_details'] for j in row['test_indices']]
    for neural in [False, True]:
        folder = ROOT/'results'/('neural' if neural else '')/dataset
        with (folder/'summary.csv').open() as handle:
            summary = list(csv.DictReader(handle))
        for seed in range(5):
            base = np.load(folder/f'seed{seed}_stage0_predictions.npz')
            baseline = base['pred' if neural else '00_pred']
            gold = base['test_labels']
            keep = np.ones(len(gold), dtype=bool)
            keep[overlap] = False
            for stage in range(5):
                pack = np.load(folder/f'seed{seed}_stage{stage}_predictions.npz')
                assert np.array_equal(gold, pack['test_labels'])
                for state in (['neural'] if neural else ['00','01','10','11']):
                    pred = pack['pred' if neural else f'{state}_pred']
                    c0, c1 = baseline == gold, pred == gold
                    gain, loss = np.count_nonzero(~c0 & c1), np.count_nonzero(c0 & ~c1)
                    assert gain-loss == int(c1.sum()-c0.sum())
                    matches = [r for r in summary if int(r['seed'])==seed and int(r['stage'])==stage and (neural or r['state']==state)]
                    assert len(matches)==1
                    row = matches[0]
                    assert int(row['negative_flips'])==loss and int(row['positive_flips'])==gain
                    assert abs(float(row['accuracy'])-c1.mean())<1e-12
                    checked += 1
                    if stage==4:
                        clean_rows.append(dict(dataset=dataset, seed=seed, state=state, n_clean=int(keep.sum()),
                            original_accuracy=float(c1.mean()), clean_accuracy=float(c1[keep].mean()),
                            original_negative_flip_rate=float((c0 & ~c1).mean()),
                            clean_negative_flip_rate=float((c0[keep] & ~c1[keep]).mean())))
        if neural:
            for seed in range(5):
                other=np.load(ROOT/'results'/dataset/f'seed{seed}_stage4_predictions.npz')
                current=np.load(folder/f'seed{seed}_stage4_predictions.npz')
                assert np.array_equal(other['bank_ids'],current['bank_ids'])
                initial=np.load(ROOT/'results'/dataset/f'seed{seed}_stage0_predictions.npz')
                ni=np.load(folder/f'seed{seed}_stage0_predictions.npz')
                assert np.array_equal(initial['bank_ids'],ni['bank_ids'])

with (ROOT/'results'/'overlap_sensitivity.csv').open('w', newline='') as handle:
    writer=csv.DictWriter(handle, fieldnames=list(clean_rows[0]))
    writer.writeheader(); writer.writerows(clean_rows)
max_acc=max(abs(r['clean_accuracy']-r['original_accuracy']) for r in clean_rows)*100
max_loss=max(abs(r['clean_negative_flip_rate']-r['original_negative_flip_rate']) for r in clean_rows)*100
record={'prediction_summary_checks':checked,'all_passed':True,
        'max_overlap_removal_accuracy_change_pp':max_acc,
        'max_overlap_removal_negative_flip_change_pp':max_loss}
(ROOT/'results'/'verification.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
