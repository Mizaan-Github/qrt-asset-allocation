"""X-only calendar fingerprint alignment. Standard library + NumPy only.

No target data, model predictions or public scores are read. Calendar CSV format:
date,<market1>,<market2>,<market3>,<market4>, with ISO dates and 0/1 open flags.
The default method is an exact union-session scan, not elastic time warping.
"""
from __future__ import annotations

import csv
import itertools
from pathlib import Path
import numpy as np


DEFAULTS = dict(min_length=70, onset_sessions=10, min_train_absences=6,
                train_fraction=0.5, false_absence=0.02, false_presence=0.05,
                pulse_error=0.15, pulse_weight=0.20)


def load_calendar_csv(path):
    """Return sorted dates, open flags and market names; reject duplicate dates."""
    with Path(path).open(newline='') as fh:
        reader = csv.DictReader(fh)
        names = [c for c in reader.fieldnames if c != 'date']
        if len(names) != 4:
            raise ValueError('Exactly four market columns are required')
        rows = [(r['date'], [int(r[n]) for n in names]) for r in reader]
    dates = np.array([r[0] for r in rows], dtype='datetime64[D]')
    flags = np.array([r[1] for r in rows], dtype=np.int8)
    if not np.isin(flags, [0, 1]).all() or len(np.unique(dates)) != len(dates):
        raise ValueError('Flags must be binary and calendar dates unique')
    order = np.argsort(dates)
    return dates[order], flags[order].astype(bool), names


def stable_segments(presence, pulse, date_ids=None, min_length=70,
                    onset_sessions=10):
    """Censor long edge absences as availability regimes, before calendar search.

    A group never seen in a chain is inactive. A leading/trailing run >=10
    sessions is treated as incomplete group history, not a holiday. Shorter
    edge absences remain observable holiday candidates. Segment boundaries are
    obtained solely from these masks and must not be retuned after alignment.
    """
    m = np.asarray(presence, dtype=bool)
    e = np.asarray(pulse, dtype=bool)
    if m.ndim != 2 or m.shape[1] != 4 or e.shape != (len(m),):
        raise ValueError('Expected presence[n,4], pulse[n]')
    ids = np.arange(len(m)) if date_ids is None else np.asarray(date_ids)
    available = np.ones_like(m)
    for g in range(4):
        seen = np.flatnonzero(m[:, g])
        if not len(seen):
            available[:, g] = False
            continue
        if seen[0] >= onset_sessions:
            available[:seen[0], g] = False
        if len(m) - 1 - seen[-1] >= onset_sessions:
            available[seen[-1]+1:, g] = False
    boundaries = np.r_[0, np.flatnonzero(np.any(available[1:] != available[:-1], axis=1))+1, len(m)]
    result = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        active = available[a]
        if b-a >= min_length and active.sum() >= 2:
            result.append(dict(presence=m[a:b], pulse=e[a:b],
                               date_ids=ids[a:b], active=active,
                               chain_start=int(a), chain_stop=int(b)))
    return result


def weekday(dates):
    # 1970-01-01 was Thursday (Monday == 0).
    return (np.asarray(dates).astype('datetime64[D]').astype(np.int64)+3) % 7


def _calendar_grid(dates, flags, mapping, active):
    predicted = flags[:, np.asarray(mapping)]
    take = predicted[:, active].any(axis=1)
    return dates[take], predicted[take]


def _candidate_scores(m, e, predicted, wd, active, false_absence,
                      false_presence, pulse_error, pulse_weight):
    """Scores every start offset, fitting no parameters to targets."""
    n = len(m)
    nstarts = len(predicted)-n+1
    if nstarts <= 0:
        return np.empty((0, 5))
    absent = ~m[:, active]
    # Score is Bernoulli log likelihood, same denominator for every candidate.
    pa = np.where(predicted[:, active], false_absence, 1-false_presence)
    scores = np.zeros(nstarts)
    for i in range(n):
        scores += np.where(absent[i], np.log(pa[i:i+nstarts]),
                           np.log1p(-pa[i:i+nstarts])).sum(axis=1)
    pulse_scores = np.zeros((nstarts, 5))
    for ph in range(5):
        correct = np.zeros(nstarts)
        for i in range(n):
            correct += ((wd[i:i+nstarts] == ph) == e[i])
        pulse_scores[:, ph] = correct*np.log1p(-pulse_error) + (n-correct)*np.log(pulse_error)
    return scores[:, None] + pulse_weight*pulse_scores


def diagnostics(m, e, pred, calendar_dates, active, phase):
    actual_abs = ~m[:, active]
    pred_abs = ~pred[:, active]
    tp = int((actual_abs & pred_abs).sum())
    fn = int((actual_abs & ~pred_abs).sum())
    fp = int((~actual_abs & pred_abs).sum())
    tn = int((~actual_abs & ~pred_abs).sum())
    pulse_pred = weekday(calendar_dates) == phase
    return dict(n_sessions=len(m), closure_tp=tp, closure_fn=fn,
                closure_fp=fp, open_tn=tn,
                closure_recall=tp/max(1,tp+fn),
                closure_precision=tp/max(1,tp+fp),
                open_accuracy=tn/max(1,tn+fp),
                pulse_tp=int((e & pulse_pred).sum()),
                pulse_fp=int((~e & pulse_pred).sum()),
                pulse_fn=int((e & ~pulse_pred).sum()),
                first_calendar_date=str(calendar_dates[0]),
                last_calendar_date=str(calendar_dates[-1]))


def search_segment(segment, calendar_dates, calendar_flags, mappings=None,
                   train_fraction=0.5, min_train_absences=6,
                   false_absence=0.02, false_presence=0.05,
                   pulse_error=0.15, pulse_weight=0.20, top_k=10):
    """Fit mapping/start/weekday on first half; score locked disjoint second half.

    mapping[g] gives the calendar column assigned to group g. All 24 assignments
    are candidates by default; inactive-group permutations are de-duplicated.
    The second half is never consulted in selection/ranking. Require enough
    missing-group events to identify a year rather than a generic weekday.
    """
    m, e, active = (segment[k] for k in ('presence', 'pulse', 'active'))
    cut = int(len(m)*train_fraction)
    if cut < 20 or len(m)-cut < 20:
        raise ValueError('Need at least 20 observations in each disjoint half')
    if (~m[:cut, active]).sum() < min_train_absences:
        return dict(status='insufficient_discriminating_closures', candidates=[])
    if mappings is None:
        mappings = itertools.permutations(range(4))
    candidates, seen = [], set()
    for mapping in mappings:
        mapping = tuple(map(int, mapping))
        key = tuple(np.asarray(mapping)[active])
        if key in seen:
            continue
        seen.add(key)
        dates, pred = _calendar_grid(calendar_dates, calendar_flags, mapping, active)
        # Only starts supporting both halves are admissible, selected without
        # looking at second-half observations.
        nstarts = len(dates)-len(m)+1
        if nstarts < 1:
            continue
        scores = _candidate_scores(m[:cut], e[:cut], pred, weekday(dates), active,
                                   false_absence, false_presence, pulse_error,
                                   pulse_weight)[:nstarts]
        take = np.argsort(scores.ravel())[-top_k:][::-1]
        for flat in take:
            start, phase = np.unravel_index(flat, scores.shape)
            candidates.append(dict(fit_score=float(scores[start, phase]),
                                   mapping=list(mapping), start=int(start),
                                   phase=int(phase), calendar_start=str(dates[start])))
    candidates.sort(key=lambda r:r['fit_score'], reverse=True)
    candidates = candidates[:top_k]
    if not candidates:
        return dict(status='no_calendar_window', candidates=[])
    # Rank is fixed above. These checks cannot be used to choose another row.
    for r in candidates:
        dates, pred = _calendar_grid(calendar_dates, calendar_flags, r['mapping'], active)
        st = r['start']
        r['fit'] = diagnostics(m[:cut], e[:cut], pred[st:st+cut], dates[st:st+cut], active, r['phase'])
        r['check'] = diagnostics(m[cut:], e[cut:], pred[st+cut:st+len(m)], dates[st+cut:st+len(m)], active, r['phase'])
    return dict(status='searched', cut=cut, n_mappings=len(seen),
                active_groups=(np.flatnonzero(active)+1).tolist(),
                score_margin_top_two=(candidates[0]['fit_score']-candidates[1]['fit_score']) if len(candidates)>1 else None,
                candidates=candidates)


def permute_week_blocks(segment, rng, block_size=5, train_fraction=0.5):
    """Null retaining group/volume coupling and within-week clustered closures.

    Reorder complete blocks jointly across all groups and SV, separately in
    each half. Leave each half's final incomplete block in place. This keeps
    fit/check event counts fixed and does not transfer observations between
    halves. Independent group shuffles would destroy closure dependence.
    """
    n = len(segment['pulse'])
    cut = int(n*train_fraction)
    pieces = []
    for start, stop in [(0,cut),(cut,n)]:
        blocks = (stop-start)//block_size
        pieces.extend(np.arange(start+b*block_size,start+(b+1)*block_size)
                      for b in rng.permutation(blocks))
        pieces.append(np.arange(start+blocks*block_size,stop))
    order = np.concatenate(pieces)
    return dict(segment, presence=segment['presence'][order], pulse=segment['pulse'][order])


def search_corrected_null(segment, dates, flags, n_permutations=99, seed=38001,
                          **search_options):
    """Repeat the full date/mapping/phase search for each block null.

    Use only top-one search-selected candidate's held-out closure TP-FP-FN as
    statistic. Observed and null searches follow exactly the same selection.
    A pilot with 99 draws is screening only; predeclare 999 for confirmation.
    """
    options = dict(search_options, top_k=1)
    def score(seg):
        result = search_segment(seg, dates, flags, **options)
        if not result['candidates']:
            return None, result
        q = result['candidates'][0]['check']
        return q['closure_tp']-q['closure_fp']-q['closure_fn'], result
    observed, result = score(segment)
    if observed is None:
        return dict(status=result['status'])
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_permutations):
        value, _ = score(permute_week_blocks(segment, rng, train_fraction=options.get('train_fraction',0.5)))
        # Null with fewer than required fit events gets the minimum statistic.
        null.append(-int((~segment['presence'][:,segment['active']]).sum())
                    if value is None else value)
    return dict(status='tested', observed_check_statistic=int(observed),
                null_statistics=list(map(int,null)),
                empirical_p=float((1+np.sum(np.asarray(null)>=observed))/(1+len(null))),
                n_permutations=n_permutations, seed=seed, search=result)
