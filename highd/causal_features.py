"""highD 25 Hz records -> 5 Hz causal history. Only NumPy is required."""
import numpy as np

COLUMNS = ("frame", "x", "y", "width", "height", "xVelocity", "yVelocity")
REGIONS = ("leftPrecedingId", "leftAlongsideId", "leftFollowingId",
           "precedingId", "followingId",
           "rightPrecedingId", "rightAlongsideId", "rightFollowingId")
FEATURE_VERSION = "hd_center_fd_v1"


def window_starts(frames, stride=200):
    """Yield offsets of 201-frame windows, restarting the grid at each gap."""
    gaps = np.diff(frames)
    if (gaps <= 0).any() or stride <= 0:
        raise ValueError("Frames must increase strictly and stride must be positive")
    edges = [0, *(np.flatnonzero(gaps != 1) + 1).tolist(), len(frames)]
    return (j for a, b in zip(edges, edges[1:]) for j in range(a, b - 200, stride))


def centers(a):
    return a[:, 1:3] + 0.5 * a[:, 3:5]


def _sampled_features(samples, origin):
    v = samples[:, 5:7]
    return np.concatenate((centers(samples[1:]) - origin, v[1:],
                           np.diff(v, axis=0) / 0.2), axis=1)


def target_history(hist):
    """Input columns follow COLUMNS. The first row supplies only lagged velocity."""
    a = np.asarray(hist, dtype=np.float64)
    if (a.shape != (76, 7) or not np.isfinite(a).all()
            or not (np.diff(a[:, 0]) == 1).all()):
        raise ValueError("Expected 76 continuous finite observation rows up to f")
    origin = centers(a[-1:])[0]
    return _sampled_features(a[::5], origin).astype(np.float32), origin


def future_centers(future, f, origin):
    """Relative 25 Hz ground truth reserved for labels and offline scoring."""
    a = np.asarray(future, dtype=np.float64)
    if (a.shape != (125, 7) or not np.array_equal(a[:, 0], f + np.arange(1, 126))
            or not np.isfinite(a[:, :5]).all()):
        raise ValueError("Expected target labels at f+1,...,f+125")
    return (centers(a) - origin).astype(np.float32)


def target_labels(future, f, origin):
    return future_centers(future, f, origin)[4::5]


class Track:
    """Sorted observations and relationship IDs of a single per-record track."""
    def __init__(self, data, relations):
        self.data = np.asarray(data, dtype=np.float64)
        self.relations = np.asarray(relations, dtype=np.int64)
        frames = self.data[:, 0]
        if (self.data.shape != (len(frames), 7) or not len(frames)
                or self.relations.shape != (len(frames), 8)
                or not np.isfinite(self.data).all() or (self.data[:, 3:5] <= 0).any()
                or np.any(self.relations < 0) or not np.equal(frames, np.floor(frames)).all()):
            raise ValueError("Invalid highD observation or relation")
        self.frames = frames.astype(np.int64)
        gaps = np.diff(self.frames)
        if (gaps <= 0).any():
            raise ValueError("Duplicate or unsorted highD frames")
        self.starts = np.r_[0, np.flatnonzero(gaps != 1) + 1]

    def history(self, f):
        end = int(self.frames.searchsorted(f, "right"))
        if end < 76 or self.frames[end-1] != f or self.frames[end-76] != f-75:
            raise ValueError(f"Target has no full history at {f}")
        return self.data[end-76:end], self.relations[end-71:end]

    def last_segment(self, f):
        """Use the latest continuous identity seen by f, never bridging a gap."""
        end = int(self.frames.searchsorted(f, "right"))
        if end == 0:
            return None
        start = self.starts[self.starts.searchsorted(end)-1]
        return self.data[start:end]


def _neighbors(record, track_id, hist, relations, f):
    # Encode per-region counts with one unique() over the 71x8 relation table.
    values, hits = np.unique(relations * 8 + np.arange(8), return_counts=True)
    ranked = []
    candidates = set()
    for k in np.flatnonzero((values >= 8) & (hits >= 25)):
        uid, region = divmod(int(values[k]), 8)
        if uid == track_id:
            continue
        candidates.add(uid)
        segment = record[uid].last_segment(f) if uid in record else None
        if segment is None:
            continue
        first, last = int(segment[0, 0]), int(segment[-1, 0])
        # Recount on the latest segment if an identity appeared late or disappeared.
        count = int(hits[k])
        if first > f-70 or last < f:
            lo, hi = max(0, first-f+70), last-f+71
            if hi <= lo:
                continue
            count = int(np.count_nonzero(relations[lo:hi,region] == uid))
        if count < 25:
            continue
        tv, sv = hist[last-f+75], segment[-1]
        distance = abs(tv[1] + tv[3]*0.5 - sv[1] - sv[3]*0.5)
        ranked.append((region, -count, distance, uid, segment))
    # Only the earliest ranked region can allocate a slot to an ID.
    selected = {}
    for _, _, _, uid, segment in sorted(ranked, key=lambda item: item[:4]):
        selected.setdefault(uid, segment)
        if len(selected) == 10:
            break
    return selected, {"candidates":len(candidates), "kept":len(selected),
                      "dropped":len(candidates)-len(selected)}


def build_history(record, track_id, f):
    """Return [11,15,6] history, missing mask, world origin, neighbor IDs and counts."""
    hist, relations = record[track_id].history(f)
    x = np.zeros((11,15,6), dtype=np.float32)
    missing = np.ones((11,15), dtype=bool)
    x[0], origin = target_history(hist)
    missing[0] = False
    selected, counts = _neighbors(record, track_id, hist, relations, f)
    for slot, segment in enumerate(selected.values(), 1):
        # Grid aligned to target f, not the neighbor's start. A lag is mandatory.
        first, last = int(segment[0,0]), int(segment[-1,0])
        lo = max(0, (first - (f-75) + 4)//5)
        hi = (last - (f-75))//5
        begin = f-75 + 5*lo - first
        samples = segment[begin:begin + 5*(hi-lo)+1:5]
        x[slot,lo:hi] = _sampled_features(samples, origin)
        missing[slot,lo:hi] = False
    return x, missing, origin, list(selected), counts
