from collections import Counter
from dataclasses import replace

from .readiness import formation_tail
from .contracts import Chronology, FoldSummary, Span, VersionTrace, WindowRule


def assign_fold(record, rule):
    if record.day in rule.live and record.day <= rule.as_of and record.received <= rule.as_of:
        return 'live', 'OPEN_RUN'
    for name, span in rule.folds():
        if record.day not in span:
            continue
        if record.received >= span.end or record.result_day is None or record.result_day >= span.end:
            return None, 'RESULT_NOT_MATURE'
        if record.result_day < record.day:
            return None, 'REVERSED_RESULT_TIME'
        if record.outcome is None:
            return None, 'MISSING_OUTCOME'
        if not record.observed and not rule.allow_censor:
            return None, 'CENSORED_OUTCOME'
        return name, 'LOCKED_HISTORY'
    return None, 'EMBARGO_OR_UNSCHEDULED'


def route_history(records, rule):
    panels = {name: [] for name, _ in rule.folds()}
    panels['live'] = []
    lost = []
    for record in records:
        fold, reason = assign_fold(record, rule)
        if fold is None:
            lost.append((record.key, reason))
        else:
            panels[fold].append(record)
    folds = {}
    for name, values in panels.items():
        folds[name] = tuple(sorted(values, key=lambda item: (item.day, item.key)))
    return Chronology(**folds, excluded=tuple(sorted(lost)))


def build_windows(records, rule=None):
    active = rule or WindowRule.standard(allow_censor=False)
    # Convenience path for callers that pass the full versioned decode result
    # or a key -> arrivals mapping.  Plain unique record streams retain the
    # original routing and conservation behaviour.
    if hasattr(records, 'version_groups'):
        groups = records.version_groups
        if groups is None:
            groups = {}
            for source_row, record in enumerate(records.entries, start=1):
                groups.setdefault(record.key, []).append((source_row, record))
        views, _ = build_versioned_windows(groups, active)
        return views
    if isinstance(records, dict):
        views, _ = build_versioned_windows(records, active)
        return views
    records = tuple(records)
    keys = [record.key for record in records]
    if len(keys) != len(set(keys)):
        groups = {}
        for source_row, record in enumerate(records, start=1):
            groups.setdefault(record.key, []).append((source_row, record))
        views, _ = build_versioned_windows(groups, active)
        return views
    views = route_history(records, active)
    views.check_conservation(len(records))
    return views


def window_for_day(day, rule):
    for name, span in rule.folds():
        if day in span:
            return name
    if day in rule.live:
        return 'live'
    return None


def build_versioned_windows(version_groups, rule=None):
    """Select each order's revision at the cutoff that sealed its first window.

    ``version_groups`` maps a key to ``(source_row, record)`` pairs for every
    syntactically accepted arrival known at the run's as-of date.  The earliest
    scheduled day-window present on the order anchors the key: once that window
    has closed, a later revision which changes the report day cannot move the
    order or replace the revision recognized at the seal.
    """
    active = rule or WindowRule.standard(allow_censor=False)
    panels = {name: [] for name, _ in active.folds()}
    panels['live'] = []
    lost = []
    traces = []
    order = {'train': 0, 'calibration': 1, 'replay': 2, 'live': 3}
    cutoffs = {
        'train': (active.train.end, False),
        'calibration': (active.calibration.end, False),
        'replay': (active.replay.end, False),
        'live': (active.as_of, True),
    }

    def add_decision(key, claimed_by, cutoff, inclusive, candidates, *, late_anchor=False):
        if not candidates:
            return
        highest = max(sample.revision for _, sample in candidates)
        top = tuple(item for item in candidates if item[1].revision == highest)
        keep_index, keep = min(top, key=lambda item: (item[1].received, item[0]))
        intended_window = window_for_day(keep.day, active)
        signatures = {sample.signature() for _, sample in top}
        all_rows = tuple(version_groups[key])
        eligible_rows = {index for index, _ in candidates}
        later_arrivals = any(index not in eligible_rows for index, _ in all_rows)

        if len(signatures) > 1:
            lost.append((key, 'CONFLICTING_REVISION'))
            traces.append(VersionTrace(
                key, claimed_by, cutoff, inclusive, intended_window,
                min(index for index, _ in top), highest, 'CONFLICT',
                'CONFLICTING_REVISION', tuple(index for index, _ in candidates),
                tuple(sample.revision for _, sample in candidates), later_arrivals,
            ))
            return

        fold, reason = assign_fold(keep, active)
        if late_anchor and fold is not None:
            # A record arriving after the seal cannot become a new training or
            # calibration sample even if its labels are now mature.
            fold, reason = None, 'RESULT_NOT_MATURE'
        if fold is None:
            lost.append((key, reason))
            status = 'EXCLUDED'
        else:
            panels[fold].append(keep)
            status = 'SELECTED'
        traces.append(VersionTrace(
            key, claimed_by, cutoff, inclusive, window_for_day(keep.day, active),
            keep_index, keep.revision, status, reason,
            tuple(index for index, _ in candidates),
            tuple(sample.revision for _, sample in candidates), later_arrivals,
        ))

    for key in sorted(version_groups):
        versions = tuple(version_groups[key])
        anchored_windows = [
            window_for_day(sample.day, active) for _, sample in versions
        ]
        anchored_windows = [window for window in anchored_windows if window is not None]
        if not anchored_windows:
            current = tuple(item for item in versions if item[1].received <= active.as_of)
            add_decision(key, 'unscheduled', active.as_of, True, current or versions)
            continue

        anchor = min(anchored_windows, key=lambda window: order[window])
        cutoff, inclusive = cutoffs[anchor]
        if inclusive:
            eligible = tuple(item for item in versions if item[1].received <= cutoff)
        else:
            eligible = tuple(item for item in versions if item[1].received < cutoff)

        if eligible:
            add_decision(key, anchor, cutoff, inclusive, eligible)
        else:
            # The report day already belongs to a closed window, but its arrival
            # was not admitted before the half-open seal.  Keep it there as an
            # isolation rather than letting a later revision cross windows.
            anchor_rows = tuple(
                item for item in versions
                if window_for_day(item[1].day, active) == anchor
            )
            add_decision(key, anchor, cutoff, inclusive, anchor_rows or versions, late_anchor=True)

    folds = {}
    for name, values in panels.items():
        folds[name] = tuple(sorted(values, key=lambda item: (item.day, item.key)))
    views = Chronology(**folds, excluded=tuple(sorted(lost)))
    views.check_conservation(len(version_groups))
    return views, tuple(sorted(traces, key=lambda item: item.key))


def live_version_isolations(version_groups, rule=None):
    """List live-shift highest-revision conflicts without a capacity charge."""
    active = rule or WindowRule.standard(allow_censor=False)
    orders = []
    for key in sorted(version_groups):
        versions = tuple(
            item for item in version_groups[key]
            if item[1].received <= active.as_of
        )
        if not versions:
            continue
        highest = max(sample.revision for _, sample in versions)
        top = tuple(item for item in versions if item[1].revision == highest)
        if len({sample.signature() for _, sample in top}) <= 1:
            continue
        live_top = tuple(item for item in top if window_for_day(item[1].day, active) == 'live')
        if not live_top:
            continue
        zones = sorted({sample.cohort for _, sample in live_top})
        orders.append({
            'key': key,
            'zone': zones[0] if zones else '',
            'zones': zones,
            'state': '隔离',
            'reason': 'CONFLICTING_REVISION',
            'code': 'CONFLICTING_REVISION',
            'evidence': '当班认定的最高版次存在不同读数；整单隔离，旧版不得补位，不计复量工位',
            'summary': '最高认定版次读数冲突，整单隔离',
            'estimate': None,
            'interval': None,
            'cost': 0,
            'capacity_cost': 0,
            'capacity_units': 0,
            'occupies_capacity': False,
            'revision': highest,
            'source_rows': [index for index, _ in top],
            'all_source_rows': [index for index, _ in versions],
            'revisions': sorted({sample.revision for _, sample in versions}),
            'window': 'live',
            'hits': [],
            'rule_hits': [],
            'missing': [],
            'unmeasured': [],
            'measurements': None,
            'operations': (),
            'alternatives': (),
            'joint_experiments': (),
        })
    return tuple(orders)


def partition_summary(windows):
    rows = []
    for name, records in windows.partitions():
        cohorts = Counter(record.cohort for record in records)
        window = FoldSummary(name, len(records), len(cohorts),
                             sum(not row.observed for row in records),
                             records[0].day if records else None, records[-1].day if records else None)
        rows.append(window)
    return tuple(rows)


def window_evidence(windows):
    names = {'train': '拟合', 'calibration': '校准', 'replay': '回放', 'live': '当班'}
    evidence = [
        {'时段': names[part.name], '单据': part.count, '分组': part.cohort_count,
         '截尾': part.censored, '首日': part.first_day, '末日': part.last_day}
        for part in partition_summary(windows)
    ]
    for code, count in sorted(Counter(reason for _, reason in windows.excluded).items()):
        evidence.append({'时段': code, '单据': count, '分组': None, '截尾': None, '首日': None, '末日': None})
    return evidence


def model_inputs(windows):
    if len(windows.train) < 16:
        raise ValueError('至少需要 16 条在拟合期内成熟的记录')
    if not windows.calibration:
        raise ValueError('校准期没有可用结果')
    if not windows.replay:
        raise ValueError('回放期没有可用结果')
    if not windows.live:
        raise ValueError('当班时段没有可用单据')
    return tuple(row.key for row in windows.train)


def readiness_evidence(windows, as_of=96):
    valid = formation_tail(windows, replace(WindowRule.standard(), as_of=as_of))
    stages = ('train','calibration','replay','live')
    return sorted(valid,key=lambda row:(stages.index(row['交班段']), -row['有效单'], row['来源']))


# Descriptive aliases for callers/tests naming the sealing operation directly.
select_window_versions = build_versioned_windows
select_versions = build_versioned_windows
versioned_windows = build_versioned_windows
