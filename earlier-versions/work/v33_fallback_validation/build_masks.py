"""Freeze v33 fallback validation geometry, without opening any target file.

All row arrays match the original X_train CSV order. Raw chronology is used
only for conservative fold grouping; masks use the refined +21 relation.
"""
import csv
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path('work/v33_fallback_validation')
XTRAIN = Path('data/X_train_9xQjqvZ.csv')
XTEST = Path('data/X_test_1zTtEnD.csv')
RAW = Path('work/chronology.pkl')
REFINED = Path('work/v25/refined.pkl')
META = Path('work/v32_validation/x_metadata.npz')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    z = np.load(META)
    rid_grid, groups = z['rid'], z['G']
    present = rid_grid >= 0
    dates_n, alloc_n = present.shape
    assert dates_n == 2522, 'Fold balancing must use TRAIN dates only.'
    allocations = list(z['allocations'])
    alloc_index = {str(a): k for k, a in enumerate(allocations)}
    dense = present.sum(axis=1) >= 250
    group_count = np.column_stack([present[:, groups == g].sum(axis=1)
                                   for g in range(1, 5)])
    raw = pickle.load(open(RAW, 'rb'))
    refined = pickle.load(open(REFINED, 'rb'))
    chains = [[int(d) - 1 for d in c] for c in refined['chains']]

    # Fold groups are connected components of whole raw AND refined chains.
    parent = list(range(dates_n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for bundle in (raw, refined):
        for c in bundle['chains']:
            values = [int(d) - 1 for d in c]
            for d in values[1:]:
                union(values[0], d)
    roots = sorted(set(find(d) for d in range(dates_n)))
    component_id = {r: k for k, r in enumerate(roots)}
    component = np.array([component_id[find(d)] for d in range(dates_n)], np.int32)
    n_components = len(roots)
    component_rows = np.bincount(component, weights=present.sum(axis=1), minlength=n_components).astype(int)
    component_dates = np.bincount(component, minlength=n_components)
    # Deterministic GroupKFold-style largest-first balance, tie by component ID.
    order = sorted(range(n_components), key=lambda k: (-component_rows[k], k))
    fold_loads = np.zeros(5, np.int64)
    component_fold = np.zeros(n_components, np.int8)
    for k in order:
        f = int(np.argmin(fold_loads))
        component_fold[k] = f
        fold_loads[f] += component_rows[k]
    date_fold = component_fold[component]
    for bundle in (raw, refined):
        for c in bundle['chains']:
            assert len(set(int(date_fold[int(d) - 1]) for d in c)) == 1

    refined_id = np.full(dates_n, -1, np.int16)
    refined_position = np.full(dates_n, -1, np.int16)
    successor = np.full(dates_n, -1, np.int16)
    is_chain_end = np.zeros(dates_n, bool)
    for ci, c in enumerate(chains):
        for k, d in enumerate(c):
            assert refined_id[d] == -1
            refined_id[d], refined_position[d] = ci, k
            if k + 21 < len(c):
                successor[d] = c[k + 21]
        is_chain_end[c[-1]] = True

    # Reading X CSV fixes alignment. ROW_ID is explicit; sorting is forbidden.
    row_ids, day_indices, allocation_indices = [], [], []
    with XTRAIN.open(newline='') as f:
        for row in csv.DictReader(f):
            d = int(row['TS'][5:]) - 1
            a = alloc_index[row['ALLOCATION']]
            r = int(row['ROW_ID'])
            assert rid_grid[d, a] == r
            assert int(row['GROUP']) == int(groups[a])
            row_ids.append(r)
            day_indices.append(d)
            allocation_indices.append(a)
    row_ids = np.asarray(row_ids, np.int64)
    days = np.asarray(day_indices, np.int16)
    alloc = np.asarray(allocation_indices, np.int16)
    g = groups[alloc].astype(np.int8)
    assert len(row_ids) == 527073 and len(set(row_ids.tolist())) == len(row_ids)
    dest = successor[days]
    dest_present = dest >= 0
    absent = np.zeros(len(row_ids), bool)
    absent[dest_present] = group_count[dest[dest_present], g[dest_present] - 1] == 0
    primary = dense[days] & absent
    terminal_proxy = dense[days]
    chain_end_diagnostic = dense[days] & is_chain_end[days]
    partial_destination_row = np.zeros(len(row_ids), bool)
    use = dest_present & ~absent
    partial_destination_row[use] = ~present[dest[use], alloc[use]]

    # Test mask is a description of frozen v31 fallbacks, not a score feature.
    test_rows = list(csv.DictReader(XTEST.open(newline='')))
    lookup = {(r['TS'], r['ALLOCATION']): r for r in test_rows}
    rule_path = Path('work/v32_forensics/v31_frozen_rules.json')
    rules = {(r['date'], int(r['group'])): r for r in json.load(open(rule_path))}
    reason_path = Path('work/v32_forensics/v31_fallback_reasons.json')
    reasons = {(r['date'], int(r['group'])): r['reason'] for r in json.load(open(reason_path))}
    test_counts = Counter()
    test_counts_group = Counter()
    test_masks, test_reasons = [], []
    for row in test_rows:
        rule = rules[row['TS'], int(row['GROUP'])]
        dest_row = lookup.get((rule['successor'], row['ALLOCATION']))
        if rule['mode'] == 'momentum':
            reason = reasons[row['TS'], int(row['GROUP'])]
        elif dest_row is None:
            reason = 'individual destination row absent'
        elif not dest_row[f"RET_{rule['lag']}"]:
            reason = 'destination return missing'
        else:
            reason = ''
        test_masks.append(bool(reason))
        test_reasons.append(reason)
        if reason:
            test_counts[reason] += 1
            test_counts_group[reason, int(row['GROUP'])] += 1
    assert sum(test_masks) == 1394

    arrays = dict(row_id=row_ids, fold=date_fold[days], row_ids=row_ids, source_index=days, allocation_index=alloc,
                  group=g, refined_chain=refined_id[days],
                  refined_position=refined_position[days],
                  component_id=component[days], fold_id=date_fold[days],
                  successor21_index=dest, mask_successor_available=dest_present,
                  mask_absent21=absent, mask_absent21_dense=primary,
                  mask_terminal_proxy_dense=terminal_proxy,
                  mask_chain_end_dense_diagnostic=chain_end_diagnostic,
                  mask_individual_destination_absent_dense=(dense[days] & partial_destination_row),
                  test_row_ids=np.array([int(r['ROW_ID']) for r in test_rows], np.int64),
                  test_fallback_mask=np.array(test_masks, bool),
                  test_fallback_reason=np.array(test_reasons, dtype='U40'))
    path = OUT / 'validation_masks.npz'
    np.savez_compressed(path, **arrays)
    folds = []
    for f in range(5):
        m = date_fold[days] == f
        folds.append(dict(fold=f, rows=int(m.sum()),
                          components=int((component_fold == f).sum()),
                          dates=int((date_fold == f).sum()),
                          absent21_dense_rows=int((m & primary).sum()),
                          absent21_dense_by_group={str(k): int((m & primary & (g == k)).sum()) for k in range(1, 5)},
                          terminal_proxy_dense_rows=int((m & terminal_proxy).sum()),
                          chain_end_dense_diagnostic_rows=int((m & chain_end_diagnostic).sum())))
    protocol = dict(
        version='v33_fallback_x_only_v1', frozen_before_performance_inspection=True,
        target_files_opened=False, row_count=len(row_ids),
        row_alignment='Original X_train_9xQjqvZ.csv row order; row_ids supplied and verified against X-only metadata. Never assume sorted ROW_ID.',
        source_only_model='Use source-row predictors only, with transformations fitted inside each training fold. No target-derived allocation hit rate, successor features, public score features or target-selected masks.',
        folds=dict(count=5, rule='Connected components of the union of every raw chronology chain and every refined chain. Unlinked dates are singleton components. Largest component row counts assigned first to the least-loaded fold, ties by component ID and fold ID.',
                   raw_chain_count=len(raw['chains']), refined_chain_count=len(chains), components=n_components,
                   largest_component_dates=sorted(component_dates.tolist(), reverse=True)[:10],
                   largest_component_rows=sorted(component_rows.tolist(), reverse=True)[:10],
                   rows_not_in_refined_chains=int((refined_id[days] < 0).sum()), summaries=folds),
        masks=dict(primary='mask_absent21_dense: source date has >=250 observed allocations; successor at +21 positions on the SAME refined chain exists; source group has zero observed rows there. Group absence is based on row existence, not finite RET1.',
                   terminal_proxy='mask_terminal_proxy_dense: all source rows on all dates with >=250 observed allocations. This estimates source-only prediction in the dense regime, not behavior of true end-of-period dates.',
                   chain_end_diagnostic='mask_chain_end_dense_diagnostic: only the last date of each refined chain if dense. Diagnostic only, excluded from primary weighting because most chain ends may be reconstruction breaks.',
                   individual_missing='mask_individual_destination_absent_dense: dense source, same +21 successor group exists but allocation row does not. Diagnostic for the two isolated v31 fallback rows.'),
        primary_rows=int(primary.sum()), primary_unique_dates=int(len(np.unique(days[primary]))),
        primary_components=int(len(np.unique(component[days[primary]]))),
        terminal_proxy_rows=int(terminal_proxy.sum()),
        evaluation_precommit=dict(reference='sign(RET_1)>0 on exactly the same rows',
                                 predictions='One OOF prediction per source row from model trained on the other four component folds.',
                                 report='Primary absent21_dense gain overall, by group and by fold; terminal proxy separately. Report changed predictions, paired wins/losses, component bootstrap uncertainty. No group selection or threshold search after inspection.',
                                 weighting='For a descriptive deployment summary, use fixed test counts by reason/group. Never combine the much larger terminal proxy unweighted with absent-successor rows. If an absent-group stratum has zero validation rows, leave that stratum unestimated rather than silently dropping it.',
                                 final_selection='Root must freeze its candidate and promotion criterion before target evaluation. This protocol does not authorize automatic promotion or submission.'),
        test_fallback_counts=dict(test_counts),
        test_fallback_counts_by_reason_group={reason: {str(k): int(test_counts_group[reason, k]) for k in range(1, 5)} for reason in test_counts},
        inputs_sha256={str(p): sha(p) for p in [RAW, REFINED, META, rule_path, reason_path]},
        mask_sha256=sha(path),
        limitations=['Cross-validation uses historically exposed challenge training data; this is not a pristine new holdout and not a reuse of the v32 final evaluation.',
                     'Raw chronology errors can merge unrelated components, reducing effective sample size; grouping conservatively protects against known cross-chain adjacency.',
                     '+21 refined positions is a structural proxy and may contain chronology or split-day errors. Masks do not infer trading-day lags.',
                     'Absent-successor group masks reproduce information availability, not the entire distribution of 17 test date-group blocks.',
                     'Terminal fallback in v31 is one date with 208 rows. All-dense proxy cannot prove transfer to that single date. Chain-end accuracy is diagnostic only.',
                     'Only 1394 of 31870 test rows are eligible. Preserve all 30476 frozen future-reading predictions byte-for-byte if producing a candidate.'])
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    print(json.dumps({k: protocol[k] for k in ['primary_rows', 'primary_unique_dates', 'primary_components', 'terminal_proxy_rows', 'test_fallback_counts', 'folds']}, indent=2))


if __name__ == '__main__':
    main()
