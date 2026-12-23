"""Describe selection shift using X only; never materialize cached y arrays."""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np

OUT = Path('work/v33_fallback_validation')
ROOT = Path('data')


def group_share(mask, g):
    return {str(k): int(np.sum(mask & (g == k))) for k in range(1, 5)}


def feature_shift(F, names, a, b, G, target_weights=None):
    means = []
    for mask in [a, b]:
        if target_weights is None:
            means.append(F[mask].mean(axis=0, dtype=np.float64))
        else:
            means.append(sum(w * F[mask & (G == k)].mean(axis=0, dtype=np.float64)
                             for k, w in target_weights.items()))
    sd = F[b].std(axis=0, dtype=np.float64)
    smd = (means[0] - means[1]) / np.maximum(sd, 1e-9)
    idx = sorted(range(len(names)), key=lambda j: -abs(smd[j]))
    return [dict(feature=names[j], smd=float(smd[j]), a_mean=float(means[0][j]),
                 b_mean=float(means[1][j])) for j in idx if sd[j] > 1e-9][:15]


def main():
    m = np.load(OUT / 'validation_masks.npz')
    # np.load is lazy: access only the explicitly named X arrays, never z['y'].
    z = np.load('work/v33_fallback/train_features.npz')
    t = np.load('work/v33_fallback/test_features.npz')
    F, Ft, names = z['F'], t['F'], z['names'].tolist()
    assert np.array_equal(m['row_id'], z['row_id'])
    D, G, A = m['source_index'], m['group'], m['allocation_index']
    C, P, COMP = m['refined_chain'], m['refined_position'], m['component_id']
    primary, dense = m['mask_absent21_dense'], m['mask_terminal_proxy_dense']
    eligible = dense & m['mask_successor_available']
    testmask = m['test_fallback_mask']
    Tg, Td = t['group'], t['date']
    assert np.array_equal(t['row_id'], m['test_row_ids'])
    weights = {1: 350/1184, 2: 280/1184, 3: 350/1184, 4: 204/1184}
    # Source SV1 presence is an X-only marker of synchronized market sessions.
    sv1 = np.zeros(len(D), bool)
    sv1t = np.zeros(len(Td), bool)
    for file, ids, destination in [
        ('X_train_9xQjqvZ.csv', m['row_id'], sv1),
        ('X_test_1zTtEnD.csv', m['test_row_ids'], sv1t),
    ]:
        with (ROOT / file).open(newline='') as f:
            for i, row in enumerate(csv.DictReader(f)):
                assert int(row['ROW_ID']) == int(ids[i])
                v = row['SIGNED_VOLUME_1']
                destination[i] = bool(v) and np.isfinite(float(v))
    np.savez_compressed(OUT / 'x_only_sv1_presence.npz', train=sv1, test=sv1t)

    population = {}
    for label, mask in [('all_train', np.ones(len(D), bool)), ('dense', dense),
                        ('dense_with_successor21', eligible), ('primary_absent21_dense', primary)]:
        population[label] = dict(rows=int(mask.sum()), dates=len(np.unique(D[mask])),
                                 components=len(np.unique(COMP[mask])),
                                 group_counts=group_share(mask, G),
                                 source_sv1_present_fraction=float(sv1[mask].mean()))
    population['test_fallback'] = dict(rows=int(testmask.sum()), dates=len(np.unique(Td[testmask])),
                                       group_counts=group_share(testmask, Tg),
                                       source_sv1_present_fraction=float(sv1t[testmask].mean()))
    population['test_group_absent'] = dict(rows=int((m['test_fallback_reason'] == 'successor group absent').sum()),
                                         source_sv1_present_fraction=float(sv1t[m['test_fallback_reason'] == 'successor group absent'].mean()))

    # Date/group blocks rather than allocation rows avoid counting70 dependent
    # copies of a calendar event as70 independent observations.
    block = []
    for d in np.unique(D[eligible]):
        for g in range(1, 5):
            ix = np.flatnonzero((D == d) & (G == g))
            if len(ix) == 0:
                continue
            i = ix[0]
            block.append(dict(date=int(d), group=g, chain=int(C[i]), component=int(COMP[i]),
                              position=int(P[i]), phase=int(P[i] % 5),
                              absent=bool(primary[i]), rows=len(ix),
                              sv1_full=bool(sv1[ix].mean() >= .95),
                              sv1_present_fraction=float(sv1[ix].mean())))
    # Keep table as X-only reproducible evidence, no TARGET field.
    (OUT / 'x_only_eligible_blocks.json').write_text(json.dumps(block, indent=2))
    phase_tables = []
    for chain, group in sorted(set((b['chain'], b['group']) for b in block)):
        bs = [b for b in block if b['chain'] == chain and b['group'] == group]
        pos = sum(b['absent'] for b in bs)
        if not pos:
            continue
        den = [sum(b['phase'] == p for b in bs) for p in range(5)]
        num = [sum(b['phase'] == p and b['absent'] for b in bs) for p in range(5)]
        phase_tables.append(dict(chain=chain, group=group, eligible=len(bs), absent=pos,
                                 phase_eligible=den, phase_absent=num,
                                 occupied_phases=sum(n > 0 for n in num),
                                 maximum_phase_share=max(num) / pos))
    phase_rich = [x for x in phase_tables if x['absent'] >= 3]
    sv_blocks = {}
    for full in [False, True]:
        b = [x for x in block if x['sv1_full'] == full]
        sv_blocks[str(full)] = dict(blocks=len(b), absent_blocks=sum(x['absent'] for x in b),
                                    absent_rate=sum(x['absent'] for x in b)/len(b) if b else None)
    comps = []
    for c in np.unique(COMP[primary]):
        mask = COMP == c
        comps.append(dict(component=int(c), primary_rows=int((mask & primary).sum()),
                          dense_rows=int((mask & dense).sum()),
                          eligible_rows=int((mask & eligible).sum()),
                          absent_rate=float(primary[mask & eligible].mean())))
    comps.sort(key=lambda x: -x['primary_rows'])
    # X-only distribution comparison to TEST fallback; no outcome is involved.
    bmeans = sum(w * F[primary & (G == k)].mean(axis=0, dtype=np.float64) for k,w in weights.items())
    tprimary = m['test_fallback_reason'] == 'successor group absent'
    tmeans = Ft[tprimary].mean(axis=0, dtype=np.float64)
    sd = F[dense].std(axis=0, dtype=np.float64)
    delta = (tmeans - bmeans) / np.maximum(sd, 1e-9)
    tidx = sorted(range(len(names)), key=lambda j: -abs(delta[j]))
    test_shift = [dict(feature=names[j], smd=float(delta[j]), test_mean=float(tmeans[j]),
                       weighted_train_primary_mean=float(bmeans[j])) for j in tidx if sd[j] > 1e-9][:15]
    report = dict(target_arrays_accessed=False, additional_model_fits=0,
                  populations=population,
                  source_feature_shift_primary_vs_dense=feature_shift(F, names, primary, dense, G),
                  source_feature_shift_primary_vs_dense_group_standardized=feature_shift(F, names, primary, dense, G, weights),
                  source_feature_shift_test_absent_vs_train_primary_group_standardized=test_shift,
                  component_concentration=comps,
                  calendar=dict(eligible_date_group_blocks=len(block), absent_date_group_blocks=sum(x['absent'] for x in block),
                                source_sv1_full_blocks=sv_blocks,
                                chain_group_phase_tables=phase_tables,
                                chain_group_cells_with_at_least3_absences=len(phase_rich),
                                at_least3_absences_all_on_one_phase=sum(x['occupied_phases'] == 1 for x in phase_rich),
                                warning='Phase is position modulo5 within a reconstructed chain, not a true weekday. Local starts, omitted rows and irregular union sessions prevent global weekday identification. Many chain-group cells have only1-2 absences; phase concentration there is not evidence.'),
                  interpretation='X selection is a narrow dense-regime/calendar-conditioned subset. Strong X-only mean shift is evidence of covariate shift, not proof that conditional label distributions differ or that a model trained on this subset improves. Only fixed grouped OOF evaluation can test that.')
    (OUT / 'x_shift_audit.json').write_text(json.dumps(report, indent=2))
    brief={k: report[k] for k in ['populations','source_feature_shift_primary_vs_dense_group_standardized','source_feature_shift_test_absent_vs_train_primary_group_standardized']}
    brief['calendar_summary']={k:v for k,v in report['calendar'].items() if k!='chain_group_phase_tables'}
    brief['top5_components']=comps[:5]
    print(json.dumps(brief, indent=2))


if __name__ == '__main__':
    main()
