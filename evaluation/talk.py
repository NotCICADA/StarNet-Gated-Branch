"""Recompute the talk, initialization control and single-seed extension offline."""
from statistics import mean, stdev
import json
from .audit import audit, rows, root, eq


def main():
    audit()
    seeds = ['42', '43', '44']
    master = {(r['model'], r['seed']): r for r in rows('experiment_master')}
    original = {m: [int(master[m, s]['epoch200_correct']) for s in seeds]
                for m in 'SMWG'}
    for name, records in [('Independent', rows('independent', 'talk')),
                          ('Matched', rows('paired'))]:
        assert [r['seed'] for r in records] == seeds
        totals = {m: [int(r[m + '_correct']) for r in records] for m in 'MGD'}
        assert totals['M'] == original['M']
        if name == 'Independent':
            assert totals['G'] == original['G']
            totals.update(original)
        by_id = rows('original_by_id' if name == 'Independent' else 'matched_by_id', 'talk')
        assert len(by_id) == 15000
        for j, seed in enumerate(seeds):
            split = [r for r in by_id if r['seed'] == seed]
            assert len(split) == len({r['id'] for r in split}) == 5000
            for arm in ('GD' if name == 'Independent' else 'MGD'):
                assert sum(r[arm] == r['label'] for r in split) == totals[arm][j]
        print(name, 'CIFAR-10, BF16, epoch 200, seeds 42/43/44')
        for m, counts in totals.items():
            if m in 'MGD':
                for r, n in zip(records, counts):
                    eq(r[m+'_pct'], n / 50)
            print(m, [n/50 for n in counts], f'{mean(counts)/50:.2f} +/- {stdev(counts)/50:.2f}%')
        for a,b in ['GM','DM','GD'] + (['GW','DW','MS'] if 'W' in totals else []):
            diff = [(x-y)/50 for x,y in zip(totals[a],totals[b])]
            if a+b in ['GM','DM','GD']:
                for r, d in zip(records, diff):
                    eq(r[f'{a}_{b}_pp'], d)
            print(a+'-'+b, diff, f'{mean(diff):+.2f} +/- {stdev(diff):.2f} pp')

    pred = rows('predictions','talk')
    assert len(pred) == len({r['id'] for r in pred}) == 5000
    matched = {r['id']:r for r in by_id if r['seed']=='42'}
    assert all(r[k] == matched[r['id']][k] for r in pred for k in ('label','M','G','D'))
    counts = {k: sum(r[k] == r['label'] for r in pred)
              for k in pred[0] if k not in ('id','label')}
    for m in 'MGD':
        assert counts[m] == totals[m][0]
    for r in rows('pairs','talk'):
        a,b = r['candidate'],r['reference']
        eq((counts[a]-counts[b])/50, r['delta_pp'])
        eq(sum(t[a]!=t[b] for t in pred), r['changed_label'])
    cross = json.loads((root/'talk/crosscheck.json').read_text(encoding='utf8'))
    for m,r in cross['counts'].items():
        assert r['exact_bf16_logits'] and counts[m] == r['bf16_correct']
        eq(r['fp32_pct'], r['fp32_correct']/50)
    traj = rows('trajectory','talk')
    assert [int(t['epoch']) for t in traj] == list(range(1,201))
    eq(traj[-1]['L_val_pct'], counts['L']/50)
    print('Learnable strength study, matched seed 42, BF16')
    print({m:n/50 for m,n in counts.items()})
    print('Final strengths', [round(float(traj[-1][f'alpha_{i}']),3) for i in range(1,6)])


if __name__ == '__main__':
    main()
