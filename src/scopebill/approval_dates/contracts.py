from dataclasses import dataclass
from ..variation_forms.contracts import ScopebillRecord


@dataclass(frozen=True, slots=True, order=True)
class Span:
    begin: int
    end: int

    def __post_init__(self):
        if type(self.begin) is not int or type(self.end) is not int or self.begin >= self.end:
            raise ValueError('窗口边界应为递增的整数日')

    def __contains__(self, day):
        return self.begin <= day < self.end


@dataclass(frozen=True, slots=True)
class WindowRule:
    train: Span
    calibration: Span
    replay: Span
    live: Span
    as_of: int
    allow_censor: bool

    def __post_init__(self):
        spans = (self.train, self.calibration, self.replay, self.live)
        if any(left.end > right.begin for left, right in zip(spans, spans[1:])):
            raise ValueError('分窗重叠')
        if self.as_of not in self.live:
            raise ValueError('截止日必须处于当班窗口')

    def folds(self):
        return ('train', self.train), ('calibration', self.calibration), ('replay', self.replay)

    @classmethod
    def standard(cls, *, allow_censor=False):
        train, switch, calibrate, lock, replay, replay_end, shift = (2, 40, 42, 62, 65, 84, 88)
        return cls(Span(train,switch),Span(calibrate,lock),Span(replay,replay_end),Span(shift,3651),96,allow_censor)


@dataclass(frozen=True, slots=True)
class FoldSummary:
    name: str
    count: int
    cohort_count: int
    censored: int
    first_day: int | None
    last_day: int | None


@dataclass(frozen=True, slots=True)
class Chronology:
    train: tuple[ScopebillRecord, ...]
    calibration: tuple[ScopebillRecord, ...]
    replay: tuple[ScopebillRecord, ...]
    live: tuple[ScopebillRecord, ...]
    excluded: tuple[tuple[str, str], ...]

    def partitions(self):
        return ('train', self.train), ('calibration', self.calibration), ('replay', self.replay), ('live', self.live)

    def check_conservation(self, total):
        keys = [record.key for _, entries in self.partitions() for record in entries]
        keys.extend(key for key, _ in self.excluded)
        if len(keys) != total or len(set(keys)) != len(keys):
            raise ArithmeticError('分窗单据遗失或重复')


@dataclass(frozen=True, slots=True)
class VersionTrace:
    """The revision recognized when one order was claimed by a window."""

    key: str
    claimed_by: str
    cutoff: int
    inclusive_cutoff: bool
    assigned_window: str | None
    source_row: int | None
    revision: int | None
    status: str
    reason: str | None
    candidate_rows: tuple[int, ...]
    candidate_revisions: tuple[int, ...]
    locked_from_earlier_window: bool = False

    def as_evidence(self):
        names = {'train': '拟合', 'calibration': '校准', 'replay': '回放', 'live': '当班'}
        return {
            '单号': self.key,
            '核对段': names.get(self.claimed_by, self.claimed_by),
            '认定窗口': names.get(self.assigned_window or '', self.assigned_window or '窗口外'),
            '封窗截止': self.cutoff,
            '认定版次': self.revision if self.revision is not None else '—',
            '来源行': self.source_row if self.source_row is not None else '—',
            '候选版次': '/'.join(map(str, self.candidate_revisions)) or '—',
            '状态': '整单隔离' if self.status == 'CONFLICT' else ('采用' if self.status == 'SELECTED' else '窗口隔离'),
            '原因': self.reason or '—',
            '跨窗锁定': '是' if self.locked_from_earlier_window else '否',
        }
