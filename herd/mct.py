"""One track per cow across the barn's cameras, without calibration (stage B of the multi-camera plan).

Every second each camera hands its boxes in the tracking zone (`tracking_mask`, overlapping its
neighbours) with one frame id per box (model.frame_fingerprint: the herd transformer on a burst of
that one frame - the frame's guess of its burst fingerprint). GlobalTracker.update gives each box a global track id (gid), in this order:

  1. the same camera     the gid this camera had there a moment ago: IoU and the frame id
                         (w_iou * IoU + (1 - w_iou) * cos, best assignment); a cow lost for a few
                         seconds (another in front) is taken back near where she was if her frame
                         id still matches (reacquire_*), and a cow lying still whose box comes back
                         at the same place within still_s is hers whatever she looks like
  2. the floor           with calibrated cameras (proj_mat / floor_points, common.floor_mapper):
                         a cow another camera sees within handover_s, standing within handover_dist
                         of this box's floor point, the next cow at least handover_dist_margin
                         further - by place, not look: from another side a cow does not look the same
  2b. a neighbour camera  the cows of the cameras in [mct] neighbours seen in the last handover_s
                         and not by this camera: the one whose frame id is nearest, at least
                         handover_min_sim and handover_margin above the next - the band where
                         two cameras overlap passes a cow on while both still see her. A camera's
                         `handover_zone` polygons, if drawn, are where that may happen
  3. a portal            [[mct.portals]] from -> to with min_s..max_s: a blind stretch between two
                         cameras (a passage); a cow lost by `from` that long ago, by frame id at
                         handover_min_sim + portal_extra_sim; `exit` / `entry` polygons optional
  4. a new gid; with late_sim > 0 (an identity model's calibration), once it has a few seconds of
                         frame ids, a cow this camera lost just before it, near, whose own
                         fingerprint (the mean of her frame ids) is clearly the nearest: taken back

The same camera at the same second: two of its gids are two cows (cannot_link) once seen together
for some seconds with boxes apart (CoSeen: one cow with two boxes is not two cows). Across cameras
for pairs in [mct] disjoint - cameras that share no floor - and, calibrated, for cows apart_dist
apart on the floor; without that, one cow in an overlap is seen by two cameras at once.
"""

from __future__ import annotations

import collections
import itertools
import threading
import time

import numpy as np

from common import BoxKalman, PriorityZones, floor_mapper, in_mask, in_polygon, iou, same_place

NEG = -1e9


def inside_low(dets, share):
    """[tracker] inside_low: each box at least `share` inside a bigger box of the same frame marked low (unsure) -
    it continues a track that expects it, starts none, takes no other's."""
    def area(b):
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    def inside(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return ix * iy / max(1e-9, area(a))
    return [dict(d, low=True) if not d.get("low") and any(
        area(o["box"]) > area(d["box"]) and inside(d["box"], o["box"]) >= share for o in dets if o is not d)
        else d for d in dets]


def assign(score):
    """The assignment of rows to columns with the highest summed score; NEG pairs are never made.
    Hungarian (scipy), or greedy best pairs first without it. -> [(row, col)]"""
    if score.size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment(-np.maximum(score, -1e6))
        pairs = list(zip(rows.tolist(), cols.tolist()))
    except ImportError:
        pairs, ur, uc = [], set(), set()
        for flat in np.argsort(-score, axis=None):
            r, c = divmod(int(flat), score.shape[1])
            if r not in ur and c not in uc:
                pairs.append((r, c)), ur.add(r), uc.add(c)
    return [(r, c) for r, c in pairs if score[r, c] > NEG / 2]


def cow_merges(evidence, track_cow, apart=(), min_llr=200.0, margin=100.0, size=None, reviews=None,
               review_llr=60.0, review_margin=30.0):
    """One cow under two names - each camera's gallery naming her by the side it sees (MmCows: by look a cow is
    found on another camera 40-50% of the time) - put together by where she stood. evidence {(track a, track b):
    summed log-likelihood that they are one cow} (TrackletLinker, link_rule "llr": every second both were seen,
    joined or not) is summed per pair of names (track_cow: track -> name); then, surest first, two groups of names
    are one cow at min_llr, margin ahead of every rival - a group that is two cows with the partner (apart: pairs
    of names seen at the same time) - and never two groups apart. Hours of a cow in the overlap add up where no
    single track pair was enough. -> [(old name, into)], into the name with the larger size (bursts).

    reviews (a list, optional): filled with the pairs left after that which a person should look at - three zones,
    as in a city's camera network: sure (merged), unsure (review_llr, review_margin: [(old, into, evidence,
    margin)], surest first) and the rest (nothing)."""
    E = collections.Counter()
    for (a, b), v in evidence.items():
        x, y = track_cow.get(a), track_cow.get(b)
        if x is not None and y is not None and x != y:
            E[(x, y) if x < y else (y, x)] += v
    parent = {}

    def root(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    apart = {frozenset(p) for p in apart}
    size = size or {}
    members = collections.defaultdict(set)
    for x, y in list(E) + [tuple(p) for p in apart if len(p) == 2]:
        members[x].add(x), members[y].add(y)
    def order(x, y):
        """(old, into): into the group with more bursts."""
        sx = sum(size.get(m, 0) for m in members[x])
        sy = sum(size.get(m, 0) for m in members[y])
        return (y, x) if sx > sy or (sx == sy and x < y) else (x, y)
    out = []
    while True:
        G = collections.Counter()                          # group pair -> evidence
        for (x, y), v in E.items():
            rx, ry = root(x), root(y)
            if rx != ry:
                G[(rx, ry) if rx < ry else (ry, rx)] += v
        sep = {frozenset((root(x), root(y))) for x, y in (tuple(p) for p in apart if len(p) == 2)}
        near = collections.defaultdict(dict)
        for (x, y), v in G.items():
            near[x][y] = near[y][x] = v
        best, unsure = None, []
        for (x, y), v in G.items():
            if frozenset((x, y)) in sep or v < min(min_llr, review_llr):
                continue
            rival = max([w for z, w in near[x].items() if z != y and frozenset((z, y)) in sep] +
                        [w for z, w in near[y].items() if z != x and frozenset((z, x)) in sep] + [-np.inf])
            if v >= min_llr and v - rival >= margin:
                if best is None or v > best[0]:
                    best = (v, x, y)
            elif v >= review_llr and v - rival >= review_margin:
                unsure.append((v, v - max(rival, 0.0), x, y))           # no rival: ahead by all of it
        if best is None:
            if reviews is not None:
                for v, mg, x, y in sorted(unsure, reverse=True):
                    reviews.append(order(x, y) + (float(v), float(mg)))
            return out
        _, x, y = best
        old, into = order(x, y)
        parent[old] = into
        out.append((old, into))
        members[into] |= members.pop(old)


def _plans_meet(ca, cb, grow):
    """Two cameras' floor plans overlap (their floor_points' X, Y spans, grown by grow) - or cannot be told
    (a projection matrix, no floor_points): True."""
    fa, fb = ca.get("floor_points"), cb.get("floor_points")
    if not fa or not fb:
        return True
    span = lambda f: (min(p[2] for p in f) - grow, max(p[2] for p in f) + grow,
                      min(p[3] for p in f) - grow, max(p[3] for p in f) + grow)
    (ax0, ax1, ay0, ay1), (bx0, bx1, by0, by1) = span(fa), span(fb)
    return ax0 <= bx1 and bx0 <= ax1 and ay0 <= by1 and by0 <= ay1


def _centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _in(box, polys):
    if not polys:
        return True
    polys = polys if isinstance(polys[0][0], (list, tuple)) else [polys]
    cx, cy = _centre(box)
    return any(in_polygon(cx, cy, p) for p in polys)


class CoSeen:
    """Pairs of tracks seen together -> cannot_link, only with evidence: in min_s different moments,
    each time with boxes overlapping less than max_iou (two boxes on one cow, or a track that jumped
    to the cow beside her, are not two cows). MmCows: every same-second pair taken made 3-5% of the
    links wrong, and the nightly grouping split 16 cows into 64."""

    def __init__(self, min_s=5, max_iou=0.3):
        self.min_s, self.max_iou = min_s, max_iou
        self.counts = collections.Counter()
        self.done = set()
        self.lock = threading.Lock()

    def add(self, ids, boxes, weight=1):
        """One camera at one moment: its tracks and their boxes -> the pairs that became two cows now."""
        new = []
        items = sorted(((i, b) for i, b in zip(ids, boxes) if i is not None), key=lambda x: x[0])
        with self.lock:
            for i, (a, ba) in enumerate(items):
                for b, bb in items[i + 1:]:
                    k = (a, b)
                    if a == b or k in self.done or iou(ba, bb) >= self.max_iou:
                        continue
                    self.counts[k] += weight
                    if self.counts[k] >= self.min_s:
                        self.done.add(k)
                        del self.counts[k]
                        new.append(k)
        return new


class GlobalTrack:
    __slots__ = ("gid", "cams", "emb", "first", "last", "last_cam", "n", "xy", "xy_ts", "acc", "acc_n",
                 "born", "late_done")

    def __init__(self, gid, ts):
        self.gid, self.cams, self.emb = gid, {}, None
        self.first = self.last = ts
        self.last_cam, self.n = None, 0
        self.xy, self.xy_ts = None, None
        self.acc, self.acc_n = None, 0            # the sum of its frame ids: the track's own fingerprint
        self.born, self.late_done = None, False    # (camera, first box) where it began; late check made

    def mean(self):
        return None if self.acc is None else self.acc / (np.linalg.norm(self.acc) + 1e-12)


class GlobalTracker:
    def __init__(self, cfg, store=None, apart=None):
        m = cfg["mct"]
        self.m = m
        self.cams = {c["id"]: c for c in cfg["cameras"]}
        self.min_iou, self.max_age = cfg["tracker"]["iou"], cfg["tracker"]["max_age_s"]
        self.kalman = bool(cfg["tracker"].get("kalman", False))
        self.low_iou = cfg["tracker"].get("low_iou", 0.5)
        self.inside_low = cfg["tracker"].get("inside_low", 0.0)
        # set by TrackletLinker ([mct] link_cross_w / link_cross_veto): (cam, gid, ts) -> where another camera sees
        # this track's cow now (floor), or None; a box's own floor point in d["xy_link"]
        self.partner, self.cross_w, self.cross_veto, self.cross_sigma = None, 0.0, 0.0, 1.0
        self.cross_confirm, self._there = 0.0, {}
        self.neighbours = collections.defaultdict(set)
        for a, b in m.get("neighbours", []):
            self.neighbours[a].add(b), self.neighbours[b].add(a)
        self.disjoint = {frozenset(p) for p in m.get("disjoint", [])}
        self.portals = list(m.get("portals", []))
        self.keep_s = max([self.max_age, m["reacquire_s"], m["handover_s"], m.get("still_s", 0),
                           m.get("still_long_s", 0)] +
                          [p["max_s"] for p in self.portals] +
                          [m.get("late_window_s", 60.0) + m.get("late_s", 3.0) + 2] * (m.get("late_sim", 0) > 0))
        self.floor = {cid: floor_mapper(c, m) for cid, c in self.cams.items()}
        self.store, self.apart = store, apart
        self.tracks = {}
        self.history = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.deque(maxlen=120)))
        self.seen = {}                      # cam -> (int second, gids) for the disjoint cameras' links
        self.lock = threading.Lock()
        self.n = 0
        self.stats = collections.Counter()
        self.alias = {}                     # gid taken back late -> the gid it continues
        self.late_links = []                # (late gid, earlier gid) not yet handed on (TrackletLinker)

    def root(self, g):
        """The gid a (late taken back) gid continues: what the reports see (store.track_links)."""
        while g in self.alias:
            g = self.alias[g]
        return g

    # ---------------------------------------------------------------- one camera, one second
    def update(self, cam, ts, dets):
        """dets [{"box": [x1, y1, x2, y2] 0-1, "emb": unit vector or None, "p_lying": 0-1 (optional), "low": True
        for a box under the detector's threshold (optional)}] -> a gid per det. A low box only continues a track
        this camera had a moment ago, or a cow lying still at her place (ByteTrack's second round) - else None."""
        f = self.floor.get(cam)
        dets = [dict(d, xy=f(d["box"], d.get("p_lying", 0.5)) if f else None) for d in dets]
        if self.inside_low:
            dets = inside_low(dets, self.inside_low)
        hi = [j for j, d in enumerate(dets) if not d.get("low")]
        lo = [j for j, d in enumerate(dets) if d.get("low")]
        sure = [dets[j] for j in hi]
        with self.lock:
            # where another camera sees each of this camera's joined cows now (TrackletLinker), for both rounds
            hold = max(self.m["reacquire_s"], self.m.get("still_s", 0), self.m.get("still_long_s", 0))
            self._there = {t.gid: th for t in self.tracks.values() if cam in t.cams and ts - t.cams[cam]["last"] <= hold
                           for th in [self.partner(cam, t.gid, ts)] if th is not None} if self.partner else {}
            out = [None] * len(sure)
            taken = set()
            self._same_camera(cam, ts, sure, out, taken)
            self._walker_back(cam, ts, sure, out, taken)
            self._floor_handover(cam, ts, sure, out, taken)
            self._handover(cam, ts, sure, out, taken)
            self._portals(cam, ts, sure, out, taken)
            for j, d in enumerate(sure):
                if out[j] is None:
                    self.n += 1
                    t = GlobalTrack(f"g-{int(ts)}-{self.n}", ts)
                    t.born = (cam, list(d["box"]))
                    self.tracks[t.gid] = t
                    out[j] = t.gid
                    self.stats["new"] += 1
                self._observe(self.tracks[out[j]], cam, ts, d)
            # every track a sure box has this second, the ones it started too: a low box takes none of them
            low_out = self._low(cam, ts, [dets[j] for j in lo], taken | set(out))
            if self.m.get("late_sim", 0) > 0:
                self._late(cam, ts, out)
            full = [None] * len(dets)
            for j, g in zip(hi, out):
                full[j] = g
            for j, g in zip(lo, low_out):
                full[j] = g
            self._prune(ts)
            kept = [j for j, g in enumerate(full) if g is not None]
            links = self._disjoint_links(cam, ts, [full[j] for j in kept], [dets[j] for j in kept])
        if links and self.apart is not None:
            self.apart(links, ts)
        return full

    def _low(self, cam, ts, lows, taken):
        """ByteTrack's second round: the boxes the detector was unsure of, against this camera's tracks no sure box
        took - one seen a moment ago where its box is expected (IoU low_iou), or a cow lying still at her place.
        A low box matching none is dropped (None): it may be no cow at all."""
        out = [None] * len(lows)
        if not lows:
            return out
        m = self.m
        mine = [t for t in self.tracks.values() if t.gid not in taken and cam in t.cams]
        S = np.full((len(mine), len(lows)), NEG)
        for i, t in enumerate(mine):
            seen = t.cams[cam]
            age = ts - seen["last"]
            there = self._there.get(t.gid)
            for k, d in enumerate(lows):
                if self._cross(there, d) is None:        # another camera sees her elsewhere
                    continue
                v = max(iou(self._expected(seen, ts), d["box"]), iou(seen["box"], d["box"])) \
                    if age <= self.max_age else 0.0
                if v < self.low_iou and not self._weak_ok(t.gid, there, d):
                    continue                             # at her place only if her other camera agrees
                if v >= self.low_iou:
                    S[i, k] = v
                elif (age <= m.get("still_s", 0) or (age <= m.get("still_long_s", 0) and self._was_still(seen))) \
                        and self._same_place(seen["box"], d["box"], iou(seen["box"], d["box"])):
                    S[i, k] = 0.5 * self.low_iou
        for i, k in assign(S):
            out[k] = mine[i].gid
            taken.add(mine[i].gid)
            self._observe(mine[i], cam, ts, lows[k])
            self.stats["low_kept"] += 1
        self.stats["low_dropped"] += out.count(None)
        return out

    def _expected(self, seen, ts):
        """Where this camera's box of a track is expected at ts: moved on by its speed (kalman), else as last seen.
        The matching takes the better of this and the last box: a cow may stop short of the guess."""
        kf = seen.get("kf")
        return kf.predict(ts) if kf is not None else seen["box"]

    def track_only(self, cam, ts, dets):
        """A frame between the seconds (track_fps): the camera's boxes kept on their tracks."""
        self.update(cam, ts, dets)

    def _cos(self, t, d):
        if t.emb is None or d.get("emb") is None:
            return None
        return float(np.dot(t.emb, d["emb"]))

    def _same_camera(self, cam, ts, dets, out, taken):
        m = self.m
        hold = max(m["reacquire_s"], m.get("still_s", 0), m.get("still_long_s", 0))
        mine = [t for t in self.tracks.values() if cam in t.cams and ts - t.cams[cam]["last"] <= hold]
        if not mine or not dets:
            return
        S = np.full((len(mine), len(dets)), NEG)
        theres = [self._there.get(t.gid) for t in mine]
        for i, t in enumerate(mine):
            seen = t.cams[cam]
            age = ts - seen["last"]
            ref = self._expected(seen, ts) if age <= self.max_age else seen["box"]
            there = theres[i]
            for j, d in enumerate(dets):
                x = self._cross(there, d)
                if x is None:                            # another camera sees her elsewhere: not this box
                    continue
                weak_ok = self._weak_ok(t.gid, there, d)
                # where her speed puts her, or where she was (a cow that stopped short of the guess)
                v, c = max(iou(ref, d["box"]), iou(seen["box"], d["box"])), self._cos(t, d)
                if age <= self.max_age and v >= self.min_iou:
                    S[i, j] = m["w_iou"] * v + (1 - m["w_iou"]) * (0.5 if c is None else c) + x
                elif not weak_ok:
                    continue
                elif (age <= m.get("still_s", 0) or (age <= m.get("still_long_s", 0) and self._was_still(seen))) \
                        and self._same_place(seen["box"], d["box"], iou(seen["box"], d["box"])):
                    S[i, j] = m["w_iou"] * max(iou(seen["box"], d["box"]), 0.3) + x   # lying still: back at her place
                elif age <= m["reacquire_s"] and c is not None and c >= m["reacquire_sim"]:
                    # lost a moment (hidden, missed): near where she was and still looking like her
                    (ax, ay), (bx, by) = _centre(seen["box"]), _centre(d["box"])
                    if ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 <= m["reacquire_dist"]:
                        S[i, j] = (1 - m["w_iou"]) * c + x
        for i, j in assign(S):
            out[j] = mine[i].gid
            taken.add(mine[i].gid)
            if ts - mine[i].cams[cam]["last"] > self.max_age or iou(mine[i].cams[cam]["box"], dets[j]["box"]) < self.min_iou:
                self.stats["reacquired"] += 1

    def _walker_back(self, cam, ts, dets, out, taken):
        """[mct] walker_size: a cow walking past one that stands still - the walker hides her, or their boxes run
        into one - must not leave the still cow's track on the walker (23 Oct, cam2: cow 13 stopped in front of cow
        23; cow 23's track, still for 270 s, took cow 13's box and followed her for the rest of the recording). A
        track still for still_for_s whose box this second is walker_size taller or shorter than its own over the
        last minute (a still cow's box hardly changes: cow 23's +-3%, cow 13's 23% taller), while a track of this
        camera lost walker_s ago at most was walking (walker_speed box heights a second) and its speed puts it on
        that box (IoU >= [tracker] iou) at a size nearer its own: the box goes back to the walker, and the still
        track waits for its cow at her place (still_s, still_long_s)."""
        m = self.m
        jump = m.get("walker_size", 0.0)
        if not jump or not self.kalman:
            return
        walk_s, speed = m.get("walker_s", 5.0), m.get("walker_speed", 0.15)
        walkers = []
        for t in self.tracks.values():
            seen = t.cams.get(cam)
            if seen is None or t.gid in taken or seen.get("kf") is None or not 0 < ts - seen["last"] <= walk_s:
                continue
            h = max(seen["box"][3] - seen["box"][1], 1e-6)
            if np.hypot(*seen["kf"].x[4:6]) / h >= speed:
                walkers.append(t)
        if not walkers:
            return
        size = lambda b: max(b[3] - b[1], 1e-6)
        for j, g in enumerate(out):
            t = self.tracks.get(g) if g is not None else None
            seen = t.cams.get(cam) if t is not None else None
            if seen is None or ts - seen["last"] > self.max_age or ts - seen["still_since"] < m.get("still_for_s", 30.0):
                continue
            past = [b for tt, b in self.history[cam].get(g, ()) if tt >= ts - 60.0]
            if len(past) < 10:
                continue
            hs = np.array([size(b) for b in past])
            own, hd = float(np.median(hs)), size(dets[j]["box"])
            # a still cow's box of its own: one size the whole last minute (not a crowd's boxes running together)
            if np.median(np.abs(hs - own)) > m.get("walker_stable", 0.05) * own or abs(np.log(hd / own)) < np.log1p(jump):
                continue
            at = iou(np.median(np.array(past), 0).tolist(), dets[j]["box"])      # the box against her own place
            best = None
            for w in walkers:
                ws = w.cams[cam]
                v = iou(ws["kf"].predict(ts), dets[j]["box"])
                if v >= self.min_iou and v > at and abs(np.log(hd / size(ws["box"]))) < abs(np.log(hd / own)) \
                        and (best is None or v > best[0]):
                    best = (v, w)
            if best is None:
                continue
            w = best[1]
            out[j] = w.gid
            taken.discard(g)
            taken.add(w.gid)
            walkers.remove(w)
            self.stats["walker_back"] += 1
            if not walkers:
                return

    def _cross(self, there, d):
        """A box against where another camera sees the track's cow now (TrackletLinker: her joined track there):
        None when farther than cross_veto sigmas (the box is another cow's), else a bonus of up to cross_w for a
        box right there; 0 with no other camera to ask."""
        q = d.get("xy_link")
        if there is None or q is None:
            return 0.0
        z2 = ((there[0] - q[0]) ** 2 + (there[1] - q[1]) ** 2) / self.cross_sigma ** 2
        if self.cross_veto and z2 > self.cross_veto ** 2:
            return None
        return self.cross_w * float(np.exp(-z2 / 2))

    def _weak_ok(self, gid, there, d):
        """A track may take box d other than by overlap (at its lost cow's place, taken back, an unsure box there)
        only if its other camera sees her there (within cross_confirm sigmas) - and no other joined track's other
        camera says d is its cow (within a sigma). With no other camera to ask: as before."""
        q = d.get("xy_link")
        if q is None or not self._there:
            return True
        z = lambda th: ((th[0] - q[0]) ** 2 + (th[1] - q[1]) ** 2) ** 0.5 / self.cross_sigma
        if there is not None and self.cross_confirm and z(there) > self.cross_confirm:
            return False
        mine = z(there) if there is not None else None
        return not any(g != gid and z(th) <= 1.0 and (mine is None or z(th) < mine) for g, th in self._there.items())

    def _same_place(self, a, b, v):
        m = self.m
        return v >= m.get("still_iou", 1.1) or same_place(a, b, m.get("still_iou", 1.1), m.get("still_contain", 0.0))

    def _was_still(self, seen):
        """She had not moved (still_moved box heights) for still_for_s before this camera lost her."""
        return seen.get("still_since") is not None and seen["last"] - seen["still_since"] >= self.m.get("still_for_s", 30.0)

    def _pick(self, cands, dets, open_, min_sim, out, taken, cam, ts, kind, from_cam):
        """Tracks cands against the open dets by frame id alone: the best assignment, each kept only
        if at least min_sim and handover_margin above the det's next-best candidate."""
        if not cands or not open_:
            return
        S = np.full((len(cands), len(open_)), NEG)
        for i, t in enumerate(cands):
            for k, j in enumerate(open_):
                c = self._cos(t, dets[j])
                if c is not None and c >= min_sim:
                    S[i, k] = c
        for i, k in assign(S):
            col = np.sort(S[:, k])[::-1]
            if len(col) > 1 and col[1] > NEG / 2 and col[0] - col[1] < self.m["handover_margin"]:
                self.stats[f"{kind}_ambiguous"] += 1
                continue
            t, j = cands[i], open_[k]
            out[j] = t.gid
            taken.add(t.gid)
            self.stats[kind] += 1
            src = from_cam(t)
            if self.store is not None:
                self.store.handover(ts, t.gid, src, cam, kind, None, float(S[i, k]))

    def _floor_handover(self, cam, ts, dets, out, taken):
        """By place: the cows other cameras see right now, against this camera's new boxes."""
        m = self.m
        open_ = [j for j, g in enumerate(out) if g is None and dets[j]["xy"] is not None]
        if not open_:
            return
        cands = [t for t in self.tracks.values() if t.gid not in taken and t.xy is not None
                 and ts - t.xy_ts <= m["handover_s"]
                 and not (cam in t.cams and ts - t.cams[cam]["last"] <= self.max_age)]
        if not cands:
            return
        D = np.array([[np.hypot(t.xy[0] - dets[j]["xy"][0], t.xy[1] - dets[j]["xy"][1]) for j in open_]
                      for t in cands])
        S = np.where(D <= m["handover_dist"], -D, NEG)
        for i, k in assign(S):
            others = np.concatenate([np.delete(D[:, k], i), np.delete(D[i, :], k)])
            if others.size and others.min() < D[i, k] + m["handover_dist_margin"]:
                self.stats["floor_ambiguous"] += 1
                continue
            t, j = cands[i], open_[k]
            out[j] = t.gid
            taken.add(t.gid)
            self.stats["floor"] += 1
            if self.store is not None:
                self.store.handover(ts, t.gid, t.last_cam, cam, "floor", float(D[i, k]), None)

    def _handover(self, cam, ts, dets, out, taken):
        m = self.m
        nb = self.neighbours.get(cam)
        zone = self.cams.get(cam, {}).get("handover_zone")
        open_ = [j for j, g in enumerate(out) if g is None and _in(dets[j]["box"], zone)]
        if not nb or not open_:
            return
        recent = lambda t, c: c in t.cams and ts - t.cams[c]["last"] <= m["handover_s"]
        cands = [t for t in self.tracks.values() if t.gid not in taken
                 and any(recent(t, c) for c in nb)
                 and not (cam in t.cams and ts - t.cams[cam]["last"] <= self.max_age)]
        src = lambda t: max((c for c in nb if c in t.cams), key=lambda c: t.cams[c]["last"])
        self._pick(cands, dets, open_, m["handover_min_sim"], out, taken, cam, ts, "overlap", src)

    def _portals(self, cam, ts, dets, out, taken):
        m = self.m
        for p in self.portals:
            if p["to"] != cam:
                continue
            open_ = [j for j, g in enumerate(out) if g is None and _in(dets[j]["box"], p.get("entry"))]
            if not open_:
                continue
            cands = []
            for t in self.tracks.values():
                seen = t.cams.get(p["from"])
                if t.gid in taken or seen is None or t.last_cam != p["from"]:
                    continue
                gone = ts - t.last
                if p["min_s"] <= gone <= p["max_s"] and _in(seen["box"], p.get("exit")):
                    cands.append(t)
            self._pick(cands, dets, open_, m["handover_min_sim"] + m["portal_extra_sim"], out, taken, cam, ts,
                       "portal", lambda t, f=p["from"]: f)

    def _observe(self, t, cam, ts, d):
        prev, box = t.cams.get(cam), list(d["box"])
        anchor, since = _centre(box), ts                   # where she has stayed, since when
        if prev is not None and prev.get("anchor") is not None:
            moved = np.hypot(prev["anchor"][0] - anchor[0], prev["anchor"][1] - anchor[1])
            if moved <= self.m.get("still_moved", 0.3) * max(box[3] - box[1], 1e-6):
                anchor, since = prev["anchor"], prev["still_since"]
        kf = None
        if self.kalman:
            kf = prev.get("kf") if prev is not None and ts - prev["last"] <= self.max_age else None
            if kf is None:
                kf = BoxKalman(box, ts)
            else:
                kf.update(ts, box)
        t.cams[cam] = {"box": box, "last": ts, "anchor": anchor, "still_since": since, "kf": kf}
        t.last, t.last_cam, t.n = ts, cam, t.n + 1
        if d.get("xy") is not None:
            if t.xy is not None and t.xy_ts is not None and abs(ts - t.xy_ts) < 1.0:
                t.xy = ((t.xy[0] + d["xy"][0]) / 2, (t.xy[1] + d["xy"][1]) / 2)   # two cameras at once
            else:
                t.xy = d["xy"]
            t.xy_ts = ts
        e = d.get("emb")
        if e is not None:
            e = np.asarray(e, np.float32)
            a = self.m["ema"]
            t.emb = e if t.emb is None else (1 - a) * t.emb + a * e
            t.emb = t.emb / (np.linalg.norm(t.emb) + 1e-12)
            t.acc = e.copy() if t.acc is None else t.acc + e
            t.acc_n += 1
        self.history[cam][t.gid].append((ts, list(d["box"])))

    def _late(self, cam, ts, out):
        """A cow taken back late, by the track's own fingerprint: a new track of this camera, once it has
        late_n frame ids over late_s seconds, against the tracks this camera lost in the late_window_s
        before it began (near where it began, late_dist): the mean of its frame ids against theirs - a
        few seconds of a cow tell her apart far better than one frame (MmCows, the identity model: 57%
        against 36% from another camera). Taken back when at least late_sim and late_margin above the
        next: the new gid continues the old one (alias, store.track_links, late_links)."""
        m = self.m
        for t in [self.tracks[g] for g in set(out) if g in self.tracks]:
            if t.late_done or t.born is None or t.born[0] != cam:
                continue
            if t.acc_n < m.get("late_n", 3) or ts - t.first < m.get("late_s", 3.0):
                continue
            t.late_done = True
            mine = t.mean()
            (bx, by) = _centre(t.born[1])
            cands = []
            for o in self.tracks.values():
                seen = o.cams.get(cam)
                if o is t or seen is None or o.acc_n < m.get("late_n", 3) or seen["last"] >= t.first:
                    continue
                if t.first - seen["last"] > m.get("late_window_s", 60.0):
                    continue
                (ox, oy) = _centre(seen["box"])
                if ((ox - bx) ** 2 + (oy - by) ** 2) ** 0.5 > m.get("late_dist", 0.3):
                    continue
                cands.append((float(np.dot(mine, o.mean())), o))
            if not cands:
                continue
            cands.sort(key=lambda x: -x[0])
            best, o = cands[0]
            if best < m["late_sim"] or (len(cands) > 1 and best - cands[1][0] < m.get("late_margin", 0.03)):
                self.stats["late_refused"] += 1
                continue
            self._absorb(o, t, cam, ts, out, best)

    def _absorb(self, o, t, cam, ts, out, sim):
        """Track t (late) continues o: o takes over t's state, t's gid becomes an alias of o's."""
        o.cams[cam] = t.cams[cam]
        for c, v in t.cams.items():
            if c not in o.cams or v["last"] > o.cams[c]["last"]:
                o.cams[c] = v
        o.last, o.last_cam, o.n = max(o.last, t.last), t.last_cam, o.n + t.n
        if t.xy is not None:
            o.xy, o.xy_ts = t.xy, t.xy_ts
        o.emb = t.emb if t.emb is not None else o.emb
        o.acc = t.acc if o.acc is None else o.acc + t.acc
        o.acc_n += t.acc_n
        h = self.history[cam]
        if t.gid in h:
            h[o.gid].extend(h.pop(t.gid))
        del self.tracks[t.gid]
        self.alias[t.gid] = o.gid
        self.late_links.append((t.gid, o.gid))
        for j, g in enumerate(out):
            if g == t.gid:
                out[j] = o.gid
        self.stats["late_reacquired"] += 1
        if self.store is not None:
            self.store.link_tracks(ts, t.gid, o.gid)

    def _prune(self, ts):
        gone = [g for g, t in self.tracks.items() if ts - t.last > self.keep_s]
        for g in gone:
            del self.tracks[g]
        for t in self.tracks.values():
            t.cams = {c: v for c, v in t.cams.items() if ts - v["last"] <= self.keep_s}
        for cam, h in self.history.items():
            for g in [g for g, q in h.items() if q and ts - q[-1][0] > 120]:
                del h[g]

    def _disjoint_links(self, cam, ts, gids, dets=None):
        """Seen in the same second by two cameras with no floor in common, or (calibrated) apart_dist
        apart on the floor: different cows."""
        sec = int(ts)
        here = {g: (d["xy"] if dets else None) for g, d in zip(gids, dets or [{}] * len(gids))}
        self.seen[cam] = (sec, here)
        far = self.m.get("apart_dist", 0)
        if not self.disjoint and not far:
            return []
        links = []
        for other, (s, g2) in self.seen.items():
            if other == cam or s != sec:
                continue
            if frozenset((cam, other)) in self.disjoint:
                links += [(a, b) for a in here for b in g2 if a != b]
            elif far:
                links += [(a, b) for a, pa in here.items() for b, pb in g2.items()
                          if a != b and pa is not None and pb is not None and np.hypot(pa[0] - pb[0], pa[1] - pb[1]) > far]
        return links

    # ---------------------------------------------------------------- bursts
    def track_at(self, cam, ts, box):
        """The gid whose box in this camera near time ts overlaps box most (a burst's chain)."""
        with self.lock:
            best, score = None, 0.0
            for gid, h in self.history.get(cam, {}).items():
                near = min(h, key=lambda x: abs(x[0] - ts), default=None)
                if near and abs(near[0] - ts) <= 2.0:
                    v = iou(near[1], box)
                    if v > score:
                        best, score = gid, v
            return best if score >= self.min_iou else None


# ------------------------------------------------------------------ all cameras on one floor plan

class FloorTracker:
    """All calibrated cameras on one floor plan ("one canvas"), a second at a time: every box becomes a
    point on the floor (common.floor_mapper), the points of different cameras within fuse_dist of each
    other become one cow (never two points of one camera), and one tracker follows the cows on the
    floor - so a cow seen by three cameras is one point and one track, with no handover at all.

    The spread of the points is what makes it fail, so it is cut where it comes from:
      - a box cut by the frame's edge (a cow half out of view) has its centre in the wrong place:
        it weighs edge_weight in the cow's position and is not fused on its own say;
      - a point off the pen's floor (floor_area, a polygon in floor units) is a phantom - a box on
        two cows, a cow of the next pen - and is left to its camera's own small IoU tracker;
      - the cow's height: a box's centre lands on the floor at another place for a lying (55 cm) and a
        standing (90 cm) cow, and a wrong posture throws the point a metre off. So each point is
        kept at both heights, and two cameras' points are one cow at the height where they agree,
        the posture head only a prior (height_penalty, cm, against the height it does not say).
        MmCows' labels with 30% of postures wrong: 1.18 clusters a cow, 13% mixed - with the
        posture taken as it comes, 1.31 and 20%.
    A cow lost (hidden, missed) keeps her place for still_s, the gate growing with max_speed."""

    def __init__(self, cfg, store=None, apart=None):
        m = cfg["mct"]
        self.m = m
        self.cams = {c["id"]: c for c in cfg["cameras"]}
        self.floor = {cid: floor_mapper(c, m) for cid, c in self.cams.items()}
        self.area = m.get("floor_area") or []
        self.fuse_dist = m.get("fuse_dist", 120.0)
        self.gate = m.get("fuse_gate", 150.0)
        self.speed = m.get("max_speed", 80.0)                 # floor units (cm) a second
        self.keep_s = m.get("still_s", 60.0)
        self.edge = m.get("edge_margin", 0.01)
        self.edge_w = m.get("edge_weight", 0.15)
        self.min_iou = cfg["tracker"]["iou"]
        self.tracks = {}                                       # gid -> {"xy", "v", "last", "n"}
        self.local = collections.defaultdict(dict)             # cam -> gid -> (box, last): off-floor boxes
        self.history = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.deque(maxlen=120)))
        self.store, self.apart = store, apart
        self.n = 0
        self.stats = collections.Counter()
        self.lock = threading.Lock()

    def _new(self, ts, prefix="f"):
        self.n += 1
        return f"{prefix}-{int(ts)}-{self.n}"

    def _point(self, cam, d):
        """-> ({"xy": (lying, standing), "prior": p(lying), "mix": the posture's own point}, weight),
        or (None, 0) off the floor or for an uncalibrated camera."""
        f = self.floor.get(cam)
        if f is None:
            return None, 0.0
        pl = d.get("p_lying", 0.5)
        pt = {"xy": (f(d["box"], 1.0), f(d["box"], 0.0)), "prior": pl, "mix": f(d["box"], pl)}
        if self.area and not any(in_polygon(x, y, self.area) for x, y in pt["xy"]):
            return None, 0.0
        b = d["box"]
        cut = min(b[0], b[1], 1 - b[2], 1 - b[3]) < self.edge
        return pt, (self.edge_w if cut else 1.0)

    def _fuse(self, pts):
        """pts [(cam, j, point, w)] -> clusters [([index into pts], height 0 lying / 1 standing / None)]:
        the closest pairs of different cameras first, at the height where they agree (plus the
        posture prior's penalty); a cluster never holds two points of one camera, nor two points
        fuse_dist * 1.5 apart, and keeps one height."""
        n = len(pts)
        pen = self.m.get("height_penalty", 40.0)
        Dh = []
        for h in (0, 1):
            P = np.array([p[2]["xy"][h] for p in pts], float).reshape(-1, 2)
            Dh.append(np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) if n else np.zeros((0, 0)))
        like = lambda p, h: p[2]["prior"] if h == 0 else 1 - p[2]["prior"]
        cand = sorted((Dh[h][i, k] + pen * (2 - like(pts[i], h) - like(pts[k], h)) / 2, i, k, h)
                      for i in range(n) for k in range(i + 1, n) for h in (0, 1)
                      if pts[i][0] != pts[k][0] and Dh[h][i, k] <= self.fuse_dist)
        groups = {i: ([i], None) for i in range(n)}
        owner = list(range(n))
        for _, i, k, h in cand:
            a, b = owner[i], owner[k]
            if a == b:
                continue
            (ga, ha), (gb, hb) = groups[a], groups[b]
            if (ha is not None and ha != h) or (hb is not None and hb != h):
                continue
            if {pts[x][0] for x in ga} & {pts[x][0] for x in gb}:
                continue
            if max(Dh[h][x, y] for x in ga for y in gb) > self.fuse_dist * 1.5:
                continue
            groups[a] = (ga + gb, h)
            for x in gb:
                owner[x] = a
            del groups[b]
        return list(groups.values())

    def update_all(self, ts, per_cam):
        """per_cam {cam: [{"box", "emb", "p_lying"}]} for one second -> {cam: [gid per box]}."""
        with self.lock:
            out = {cam: [None] * len(ds) for cam, ds in per_cam.items()}
            pts, off = [], []
            for cam, ds in per_cam.items():
                for j, d in enumerate(ds):
                    xy, w = self._point(cam, d)
                    (pts.append((cam, j, xy, w)) if xy is not None else off.append((cam, j)))
            fused = self._fuse(pts)
            clusters = [c for c, _ in fused]
            # a cow's place: the weighted mean of her points at the height her cameras agree on (a box
            # cut by the edge barely counts); seen by one camera, her posture's own point
            pos = []
            for c, h in fused:
                w = np.array([pts[i][3] for i in c])
                xy = np.array([pts[i][2]["xy"][h] if h is not None else pts[i][2]["mix"] for i in c], float)
                pos.append(tuple((xy * w[:, None]).sum(0) / w.sum()))
            live = [g for g, t in self.tracks.items() if ts - t["last"] <= self.keep_s]
            S = np.full((len(live), len(clusters)), NEG)
            for a, g in enumerate(live):
                t = self.tracks[g]
                dt = max(0.0, ts - t["last"])
                px, py = t["xy"][0] + t["v"][0] * min(dt, 2.0), t["xy"][1] + t["v"][1] * min(dt, 2.0)
                gate = self.gate + self.speed * dt
                for b, (x, y) in enumerate(pos):
                    dist = np.hypot(px - x, py - y)
                    if dist <= gate:
                        S[a, b] = -dist
            matched = {}
            for a, b in assign(S):
                matched[b] = live[a]
            for b, (x, y) in enumerate(pos):
                g = matched.get(b)
                if g is None:
                    g = self._new(ts)
                    self.tracks[g] = {"xy": (x, y), "v": (0.0, 0.0), "last": ts, "n": 0}
                    self.stats["new"] += 1
                else:
                    t = self.tracks[g]
                    dt = max(1e-3, ts - t["last"])
                    vx, vy = (x - t["xy"][0]) / dt, (y - t["xy"][1]) / dt
                    t["v"] = (0.5 * t["v"][0] + 0.5 * vx, 0.5 * t["v"][1] + 0.5 * vy) if dt <= 2 else (0.0, 0.0)
                    t["xy"], t["last"] = (x, y), ts
                    self.stats["followed"] += 1
                self.tracks[g]["n"] += 1
                cams_here = {pts[i][0] for i in clusters[b]}
                if len(cams_here) > 1:
                    self.stats["fused"] += 1
                for i in clusters[b]:
                    cam, j = pts[i][0], pts[i][1]
                    out[cam][j] = g
            # off the floor (or an uncalibrated camera): the camera's own IoU tracking, its own ids
            for cam, j in off:
                box = per_cam[cam][j]["box"]
                loc = self.local[cam]
                best = max(((iou(b, box), g) for g, (b, last) in loc.items() if ts - last <= 5.0), default=(0, None))
                g = best[1] if best[0] >= self.min_iou and best[1] not in out[cam] else self._new(ts, f"{cam}-off")
                loc[g] = (box, ts)
                out[cam][j] = g
                self.stats["off_floor"] += 1
            for cam, ds in per_cam.items():
                for g, d in zip(out[cam], ds):
                    self.history[cam][g].append((ts, list(d["box"])))
            self.tracks = {g: t for g, t in self.tracks.items() if ts - t["last"] <= self.keep_s}
            for cam in list(self.local):
                self.local[cam] = {g: v for g, v in self.local[cam].items() if ts - v[1] <= 5.0}
            for cam, h in self.history.items():
                for g in [g for g, q in h.items() if q and ts - q[-1][0] > 120]:
                    del h[g]
            return out

    def track_at(self, cam, ts, box):
        with self.lock:
            best, score = None, 0.0
            for gid, h in self.history.get(cam, {}).items():
                near = min(h, key=lambda x: abs(x[0] - ts), default=None)
                if near and abs(near[0] - ts) <= 2.0:
                    v = iou(near[1], box)
                    if v > score:
                        best, score = gid, v
            return best if score >= self.min_iou else None


class FusedSeconds:
    """The barn's cameras run in threads of their own: each hands in its second here and waits; when every
    camera alive (handed in within alive_s) has, or wait_s has passed, FloorTracker takes them all at
    once and each camera gets its boxes' tracks back. A camera that is down does not hold the others."""

    def __init__(self, tracker, cams, wait_s=0.8, alive_s=10.0):
        self.ft, self.wait, self.alive_s = tracker, wait_s, alive_s
        self.alive = {c: None for c in cams}
        self.pending, self.done, self.done_raw, self.done_count = {}, {}, {}, {}
        self.cv = threading.Condition()
        self.lock, self.stuck_s = None, None

    def files(self, lockstep, stuck_s=600.0):
        """Recordings played together (pipeline.Lockstep): a second waits for every camera that will still hand it
        in - not done, begun, not past it - however long its work takes (a burst: seconds), stuck_s of wall time at
        most. By the wall clock (wait_s) a camera a second ahead met the other one second off, every second after:
        the barn's trial joined no track across cameras."""
        self.lock, self.stuck_s = lockstep, stuck_s

    def _expect(self, ts):
        if self.lock is None:
            return {c for c, t in self.alive.items() if t is not None and ts - t <= self.alive_s}
        pos, done = dict(self.lock.pos), set(self.lock.done)
        return {c for c, t in self.alive.items() if c not in done and pos.get(c, ts) <= ts + 0.5
                and not (t is not None and t > ts)}

    def update(self, cam, ts, dets):
        deadline = time.monotonic() + (self.wait if self.lock is None else self.stuck_s)
        with self.cv:
            self.alive[cam] = ts
            self.pending.setdefault(ts, {})[cam] = dets
            self.cv.notify_all()
            while not (ts in self.done and cam in self.done[ts]):
                ready = set(self.pending.get(ts, {})) >= self._expect(ts)
                if ready or time.monotonic() >= deadline:
                    per = self.pending.pop(ts, {})
                    if per:
                        self.done.setdefault(ts, {}).update(self.ft.update_all(ts, per))
                        self.done_raw.setdefault(ts, {}).update(getattr(self.ft, "raw_last", None) or {})
                        self.done_count.setdefault(ts, {}).update(getattr(self.ft, "count_last", None) or {})
                    self.cv.notify_all()
                    continue
                # files: the others' places in their recordings move outside this lock - looked at again soon
                self.cv.wait(timeout=max(0.01, min(0.05 if self.lock is not None else 1e9,
                                                   deadline - time.monotonic())))
            out = self.done[ts][cam]
            for t in [t for t in self.done if t < ts - 30]:
                del self.done[t]
                self.done_raw.pop(t, None)
                self.done_count.pop(t, None)
        return out

    def raw(self, cam, ts):
        """The camera's own tracks of its boxes at ts (update gives them joined): what the store keeps - the
        joins are track_links, so a join undone or played again (herd.py trial --relink) still holds."""
        with self.cv:
            return self.done_raw.get(ts, {}).get(cam)

    def counts(self, cam, ts):
        """Which of the camera's boxes at ts it counts (TrackletLinker._who_counts: its mask, and a cow in no camera's
        mask counted by the one that tracks her) - None where the tracker does not say."""
        with self.cv:
            return self.done_count.get(ts, {}).get(cam)

    def track_at(self, cam, ts, box):
        return self.ft.track_at(cam, ts, box)

    def two_cows(self, a, b):
        f = getattr(self.ft, "two_cows", None)
        return bool(f and f(a, b))

    def track_at_raw(self, cam, ts, box):
        f = getattr(self.ft, "track_at_raw", None)
        return f(cam, ts, box) if f else self.ft.track_at(cam, ts, box)

    def track_only(self, cam, ts, dets):
        """Frames between the seconds go to the camera's own tracker, not through the second's rendezvous."""
        if hasattr(self.ft, "track_only"):
            self.ft.track_only(cam, ts, dets)

    @property
    def stats(self):
        return self.ft.stats


class TrackletLinker:
    """Each camera follows its own cows (GlobalTracker without neighbours: IoU, cows lying still held, the
    frame id to take a hidden cow back) - within a camera boxes are reliable (MmCows: IoU tracks 93%
    pure). Across cameras the tracks are joined by where the cows stand, on evidence gathered over
    time rather than a second at a time: a track of one camera and one of another are one cow when for
    link_min_s seconds they were each other's nearest on the floor (within link_dist, at the height
    where they agree, the posture a prior) and so in most (link_share) of the seconds both were seen.
    Two tracks of one camera seen at the same time are never in one cow. A floor tracker matching
    points a second at a time swapped close cows (MmCows: 33 switches a cow an hour).

    update_all(ts, {cam: dets}) -> {cam: [gid]}: the joined track as known now (online); `root(track)`
    gives the final one - what the reports see, the store keeping the links (track_links)."""

    def __init__(self, cfg, store=None, apart=None):
        m = cfg["mct"]
        self.m = m
        # each camera on its own: no neighbours, and no floor (the joining is done here, on evidence)
        solo = dict(cfg, mct=dict(m, neighbours=[], portals=[], disjoint=[]),
                    cameras=[{k: v for k, v in c.items() if k not in ("proj_mat", "floor_points")}
                             for c in cfg["cameras"]])
        self.cam_tracker = GlobalTracker(solo, None, None)
        # link_cross_w / link_cross_veto (llr): a joined track's box chosen with where its other camera sees the cow
        # now (her joined track there, the pair's own offset of the last minute taken off): a bonus of up to
        # link_cross_w for a box right there, and no box farther than link_cross_veto sigmas - by overlap, at her
        # place when she was lost (still_s), taken back (reacquire_s), or an unsure one. One camera's tracks of
        # cows side by side swapped while the other camera saw them where they were (the barn's 19 Oct, cam2)
        self.cross_w, self.cross_veto = m.get("link_cross_w", 0.0), m.get("link_cross_veto", 0.0)
        self.cross_confirm = m.get("link_cross_confirm", 0.0)
        if m.get("link_rule") == "llr" and (self.cross_w or self.cross_veto or self.cross_confirm):
            self.cam_tracker.partner = self._partner_at
            self.cam_tracker.cross_w, self.cam_tracker.cross_veto = self.cross_w, self.cross_veto
            self.cam_tracker.cross_confirm = self.cross_confirm
            self.cam_tracker.cross_sigma = m.get("link_cross_sigma") or (m.get("link_sigma") or
                                                                          m.get("link_dist", 120.0) / 2.5)
        self.floor = {c["id"]: floor_mapper(c, m) for c in cfg["cameras"]}
        self.floor_model = dict(self.floor)                  # the calibration itself: its derivative (link_px_sigma)
        self.dist = m.get("link_dist", 120.0)
        self.disjoint = {frozenset(p) for p in m.get("disjoint", [])}   # no floor shared: never compared
        self.min_s = m.get("link_min_s", 5)
        self.share = m.get("link_share", 0.6)
        self.vote = m.get("link_vote", 0.0)
        self.look_cm = m.get("link_look_cm", 0.0)
        self.vote_share = m.get("link_vote_share", 0.15)
        self.near_of = collections.defaultdict(collections.Counter)   # track -> other cameras' tracks: seconds near
        # strict joining: the next cow at least link_margin further than the pair; and no join that would
        # put together two tracks of other cameras seen at the same time for link_contra_s seconds yet
        # near in less than link_contra of them (A=B and B=C must not make A=C when A and C stood apart)
        self.margin = m.get("link_margin", 0.0)
        self.contra_s = m.get("link_contra_s", 10)
        self.contra = m.get("link_contra", 0.0)
        # link_strayed (llr, > 0): a join refused only by a track of the other group on the same camera that lived
        # beside the newcomer - and that now goes against its group's other cameras (its recent evidence with them
        # under -link_strayed: it went on with another cow, a swap) - takes that track out of its group instead
        self.strayed = m.get("link_strayed", 0.0)
        # link_rival (llr, > 0): ... or whose evidence with its group's other cameras is at least link_rival under
        # the newcomer's (summed over their lives: a join made early that the evidence since has turned against,
        # or a short track that went on with another cow and ended)
        self.rival = m.get("link_rival", 0.0)
        # link_overlap_s (llr): two tracks of one camera that lived at the same time for at most this long, the one
        # begun first ended (gone 10 s) before the other: a handing over, one cow (her box split from a neighbour's,
        # her old track lingering a moment on the rest), not two cows
        self.overlap_s = m.get("link_overlap_s", 0.0)
        self.pen = m.get("height_penalty", 40.0)
        # link_rule "llr": every second both are seen adds the log-likelihood that a pair is one cow, from their
        # floor distance - one cow's two points ~ link_sigma apart, link_wrong of the seconds anywhere; two cows
        # spread over link_spread - so a far second counts against, a near one for, by how near; a pair is
        # joined at link_llr when the two cameras' tracks matched one to one keep it, and forbidding it costs that
        # assignment link_llr_margin - on the evidence fading with link_window_s. link_learn_offset: the floor's
        # bend between two cameras learnt from the pairs already joined (a median per link_offset_cell of floor,
        # the whole pair's while a cell has too few) and taken out
        self.rule = m.get("link_rule", "near")
        self.sigma = m.get("link_sigma") or self.dist / 2.5
        self.wrong = m.get("link_wrong", 0.3)
        self.spread = m.get("link_spread") or 4 * self.dist
        self.llr_join = m.get("link_llr", 40.0)
        self.llr_margin = m.get("link_llr_margin", 20.0)
        self.learn = bool(m.get("link_learn_offset", False))
        self.cell = m.get("link_offset_cell") or 2 * self.dist
        self.offset_min = m.get("link_offset_min", 30)
        # link_px_sigma > 0: each floor point its own uncertainty (Sternig et al., multi-camera Hough tracking): a box's
        # point is off by about link_px_sigma of the box's size in the picture, and the camera's floor mapping turns that
        # into an ellipse on the floor - a few cm near the camera, metres along its view far away (J S_px J^T, J the
        # mapping's derivative there) - plus link_sigma's own (calibration); two cameras' points compared by
        # Mahalanobis distance under the sum of the two. link_learn_spread: per link_offset_cell the joined pairs'
        # own spread (and median shift) once there are link_offset_min of them
        self.px_rel = m.get("link_px_sigma", 0.0)             # of the box's own size
        self.px_abs = m.get("link_px", 0.0)                   # px of a 1920 x 1080 frame, whatever the box
        # link_height_sigma: the cow's true height off the assumed one by this much (cm) - along the camera's view
        # that is ctg(angle) times as much floor (the floor point at both heights gives the direction and the rate)
        self.height_sigma = m.get("link_height_sigma", 0.0)
        self.height_span = max(m.get("body_height_standing", 90.0) - m.get("body_height_lying", 55.0), 1e-6)
        self.px = self.px_rel > 0 or self.px_abs > 0 or self.height_sigma > 0   # each point its own covariance
        # link_edge_weight: a box cut by the frame's edge (edge_margin) - its centre is not the cow's - gives its
        # second's evidence this weight
        self.edge_margin = m.get("edge_margin", 0.01)
        self.edge_weight = m.get("link_edge_weight", 1.0)
        # link_points: by kind of box (hidden by a nearer cow, cut at the side or the bottom) the edge and heights
        # her floor point is taken from (proj_mat cameras; the others' mappers ignore them)
        self.link_points = {k: (str(v[0]), (float(v[1]), float(v[2])))
                            for k, v in (m.get("link_points") or {}).items() if v}
        # link_group_veto (llr): a pair weighed with its groups' other cameras - their tracks' recent evidence with
        # the other group: under -link_group_veto no join (a third camera saw the two cows apart)
        self.group_veto = m.get("link_group_veto", 0.0)
        # [[priority_zones]]: a camera "low" where the cow stands - its boxes' evidence counts link_zone_low
        self.pzones = PriorityZones(cfg)
        self.zone_low = m.get("link_zone_low", 0.25)
        self.learn_spread = bool(m.get("link_learn_spread", False))
        self.spreads = collections.defaultdict(lambda: collections.deque(maxlen=400))   # (ca, cb, cell) -> [b - a]
        self.ev = collections.defaultdict(dict)                # track -> {other camera's track: summed log-likelihood}
        # the same, fading with link_window_s (the joins weigh pairs on their recent seconds: a cow's new track, after
        # her old one was lost, is not outweighed by the hours her neighbour's track has had)
        self.window = m.get("link_window_s", 120.0)
        self.recent = {}                                        # (a, b) -> (fading sum, last second)
        self.dirty, self.flushed, self.last_ts = set(), None, None   # pairs changed since the store last had them
        self.offsets = collections.defaultdict(lambda: collections.deque(maxlen=400))   # (ca, cb, cell) -> [b - a]
        self.parent = {}
        self.members = collections.defaultdict(set)           # root -> tracks
        self.life = {}                                         # track -> (cam, first, last)
        self.near = collections.Counter()                      # (a, b) -> seconds mutual nearest
        self.both = collections.Counter()                      # (a, b) -> seconds both seen
        self.store, self.apart = store, apart
        self.stats = collections.Counter()
        self.lock = threading.Lock()
        # neighbours with no floor mapping between them (a narrow strip along a fence gives none): a cow one
        # camera sees beyond its own mask (its tracking_mask) is a cow the other counts - joined by look,
        # her frame ids over look_min_s seconds clearly nearest (look_margin) to one of the other's cows
        self.masks = {c["id"]: c.get("mask") or [] for c in cfg["cameras"]}
        # ... and neighbours each calibrated on a floor plan of its own (planes placed apart: studio, autocalib's
        # groups kept apart) - by place they never meet
        cams = {c["id"]: c for c in cfg["cameras"]}
        apart = {tuple(sorted(p)) for p in m.get("neighbours", []) if p[0] in cams and p[1] in cams
                 and not _plans_meet(cams[p[0]], cams[p[1]], 2 * self.dist)}
        for a, b in sorted(apart):
            print(f"[mct] {a}-{b}: neighbours whose floor plans do not meet (each calibrated on a plane of its own) "
                  "- joined by look in the strip they share, not by place; calibrate them together (studio: Spots) "
                  "to join them by place", flush=True)
        self.by_look = sorted({tuple(sorted(p)) for p in m.get("neighbours", [])
                               if self.floor.get(p[0]) is None or self.floor.get(p[1]) is None} | apart)
        # [mct] count_holes: a box outside its camera's mask that no other camera counts - two masks' edges drawn on two
        # pictures that do not meet on the floor - is counted by the camera that tracks her (_who_counts)
        self.count_holes = bool(m.get("count_holes", True))
        self.count_dist = m.get("count_dist") or 2.5 * self.dist
        self.count_cell = m.get("count_cell", 100.0)
        self.cam_cfg = cams
        self._cover = {}
        self.count_last = {}
        self.look = {}                                         # (visitor, owner) -> (sum of cos, seconds)
        self.look_min_s = m.get("look_min_s", 30)
        self.look_min_sim = m.get("look_min_sim", 0.6)
        self.look_margin = m.get("look_margin", 0.1)
        self.counted_here = set()                              # tracks ever inside their own camera's mask
        # a joined cow counted by two cameras at the same second (each in its own mask - masks share no floor)
        # for unlink_s seconds is two cows: the track joined later is taken out again, never to rejoin them
        self.unlink_s = m.get("unlink_s", 10)
        self.both_counted = collections.Counter()              # (root, track a, track b) -> seconds
        self.never = set()                                     # track pairs that are two cows
        self.warned = set()                                    # places already said (_near_note)
        self.nearest = collections.deque(maxlen=20000)         # floor distance of each mutual-nearest pair (said)
        # the cameras' clocks against each other, from cows walking on two cameras' joined tracks: the shift of one
        # track's floor path that lays it best on the other's (lag_window_s of it, within lag_max_s) - a camera
        # whose frames come late (its stream's delay) puts a walking cow a metre or two behind herself
        self.lag_window = m.get("lag_window_s", 20.0)
        self.lag_max = m.get("lag_max_s", 3.0)
        self.path = collections.defaultdict(lambda: collections.deque(maxlen=int(self.lag_window) * 4 + 8))
        self.lags, self.lag_n = {}, collections.Counter()      # (cam a, cam b) -> summed distance by tau, walks
        self.lag_next = {}                                     # (track a, track b) -> when to measure it again

    def _by_look(self, ts, per_cam, ids):
        """Neighbours without a floor mapping: a cow camera x sees beyond its mask against the cows camera y
        counts (in its mask) at the same second; joined when, over look_min_s seconds, one of them is
        clearly the nearest by look, and she has no rival visitor as near."""
        mean = lambda k: self.look[k][0] / self.look[k][1]
        for a, b in self.by_look:
            for x, y in ((a, b), (b, a)):
                if x not in per_cam or y not in per_cam or not self.masks[x]:
                    continue
                for g, d in zip(ids[x], per_cam[x]):
                    if in_mask(d["box"], self.masks[x]):
                        self.counted_here.add(g)
                # a visitor: a track that has never been inside its own camera's mask (a cow of the strip
                # only - one that was, is this camera's own cow, or its tracker took another cow's box)
                vis = [(self.root(g), np.asarray(d["emb"], np.float32)) for g, d in zip(ids[x], per_cam[x])
                       if d.get("emb") is not None and g not in self.counted_here
                       and not in_mask(d["box"], self.masks[x])]
                own = [(self.root(g), np.asarray(d["emb"], np.float32)) for g, d in zip(ids[y], per_cam[y])
                       if d.get("emb") is not None and in_mask(d["box"], self.masks[y])]
                for v, ev in vis:
                    for o, eo in own:
                        if v != o:
                            sm, n = self.look.get((v, o), (0.0, 0))
                            self.look[(v, o)] = (sm + float(np.dot(ev, eo)), n + 1)
                for v, _ in vis:
                    cand = sorted(((mean((v, o)), self.look[(v, o)][1], o) for o, _ in own
                                   if v != o and (v, o) in self.look), reverse=True)
                    if not cand or cand[0][1] < self.look_min_s or cand[0][0] < self.look_min_sim:
                        continue
                    best, _, o = cand[0]
                    if len(cand) > 1 and best - cand[1][0] < self.look_margin:
                        self.stats["look_ambiguous"] += 1
                        continue
                    rivals = [mean((v2, o)) for v2, _ in vis if v2 != v and (v2, o) in self.look]
                    if rivals and best - max(rivals) < self.look_margin:
                        self.stats["look_ambiguous"] += 1
                        continue
                    if self.root(v) != self.root(o):
                        before = self.stats["linked"]
                        self._union(v, o, ts)
                        self.stats["joined_by_look"] += self.stats["linked"] - before

    def root(self, t):
        while self.parent.get(t, t) != t:
            self.parent[t] = self.parent.get(self.parent[t], self.parent[t])
            t = self.parent[t]
        return t

    @staticmethod
    def _key(a, b):
        return (a, b) if a <= b else (b, a)

    def _clash(self, x, y):
        """Two tracks that cannot be one cow: one camera's, alive at the same time (beyond link_overlap_s of a
        handing over: the earlier one ended, a short while after the later one began)."""
        cx, fx, lx = self.life[x]
        cy, fy, ly = self.life[y]
        if cx != cy or not (fx <= ly and fy <= lx):
            return False
        if self.overlap_s:
            (f1, l1), (f2, l2) = sorted(((fx, lx), (fy, ly)))
            if l2 > l1 and l1 - f2 <= self.overlap_s and (self.last_ts or l1) - l1 >= 10.0:
                return False
        return True

    def _mergeable(self, ra, rb):
        """Never two tracks of one camera that lived at the same time; with link_contra, never two tracks of
        other cameras that were seen together long enough and mostly apart; never a pair found two cows."""
        for a in self.members[ra] or {ra}:
            ca = self.life[a][0]
            for b in self.members[rb] or {rb}:
                cb = self.life[b][0]
                if self._clash(a, b):
                    return False
                if self._key(a, b) in self.never:
                    return False
                if self.contra and ca != cb:
                    k = self._key(a, b)
                    if self.both[k] >= self.contra_s and self.near[k] < self.contra * self.both[k]:
                        self.stats["link_contradicted"] += 1
                        return False
        return True

    def _strayed(self, t, group, ts):
        """t's recent evidence with its group's tracks on other cameras: under -link_strayed - it went off with
        another cow (one camera's track swapped onto a neighbour, its group's other cameras still on her)."""
        if not self.strayed:
            return False
        cam = self.life[t][0]
        v = [val * np.exp(-(ts - last) / self.window) for o in group if o != t and self.life[o][0] != cam
             and self._key(t, o) in self.recent for val, last in [self.recent[self._key(t, o)]]]
        return bool(v) and sum(v) < -self.strayed

    def _outdone(self, m, rival, group):
        """m's evidence with its group's tracks on other cameras at least link_rival under its rival's (the
        newcomer of m's camera): the group is the rival's cow."""
        if not self.rival:
            return False
        others = [o for o in group if o != m and self.life[o][0] != self.life[m][0]]
        if not others:
            return False
        sums = lambda t: (sum(self.ev.get(t, {}).get(o, 0.0) for o in others),
                          sum(self.both.get(self._key(t, o), 0) for o in others))
        (mine, n_mine), (theirs, n_theirs) = sums(m), sums(rival)
        # and a second together as good, at least half: a neighbour lying 1.2 m off for hours sums up as
        # much as the cow herself on a shorter track, a second at a time she is several times better
        per = lambda v, n: v / max(1, n)
        return theirs - mine >= self.rival and per(theirs, n_theirs) >= 0.5 * per(mine, n_mine)

    def _swapped_out(self, a, b, ts):
        """The tracks that alone keep a and b's groups apart and went off with another cow (link_strayed); None
        when anything else does (two cows found, two tracks of one camera both still with their cows)."""
        ga = (self.members[self.root(a)] or {self.root(a)}) | {self.root(a)}
        gb = (self.members[self.root(b)] or {self.root(b)}) | {self.root(b)}
        out = set()
        for x in ga:
            for y in gb:
                if self._key(x, y) in self.never:
                    return None
                if self._clash(x, y):
                    if y != b and (self._strayed(y, gb, ts) or self._outdone(y, x, gb)):
                        out.add(y)
                    elif x != a and (self._strayed(x, ga, ts) or self._outdone(x, y, ga)):
                        out.add(x)
                    else:
                        return None
        return out

    def _cross(self, a, b, ts):
        """The recent evidence (faded to ts) between a's group and b's beyond the pair itself: every two of their
        tracks on two other cameras seen together lately - what the third and fourth cameras say of a = b."""
        ra, rb = self.root(a), self.root(b)
        if ra == rb:
            return 0.0
        ga = (self.members.get(ra) or {ra}) | {ra}
        gb = (self.members.get(rb) or {rb}) | {rb}
        s = 0.0
        for m in ga:
            cm = self.life.get(m, ("",))[0]
            for n in gb:
                if (m, n) == (a, b) or cm == self.life.get(n, ("",))[0]:
                    continue
                r = self.recent.get(self._key(m, n))
                if r is not None:
                    s += r[0] * np.exp(-(ts - r[1]) / self.window)
        return s

    def _union(self, a, b, ts):
        ra, rb = self.root(a), self.root(b)
        if ra == rb:
            return
        if not self._mergeable(ra, rb):
            gone = self._swapped_out(a, b, ts) if (self.strayed or self.rival) and not self.contra else None
            if not gone:
                self.stats["link_refused"] += 1
                return
            for t in gone:                                   # out of its group, the newcomer in its place
                self._unlink(t, ts)
                self.stats["unlinked_strayed"] += 1
            ra, rb = self.root(a), self.root(b)
            if ra == rb or not self._mergeable(ra, rb):
                self.stats["link_refused"] += 1
                return
        keep, gone = (ra, rb) if self.life[ra][1] <= self.life[rb][1] else (rb, ra)
        self.parent[gone] = keep
        self.members[keep] |= (self.members.pop(gone, set()) or {gone}) | {keep}
        self.stats["linked"] += 1
        if self.store is not None:
            self.store.link_tracks(ts, gone, keep)

    def _unlink(self, track, ts):
        """track out of its group (it was another cow): the others keep a root of their own group."""
        root = self.root(track)
        group = (self.members.get(root) or {root}) | {root}
        rest = sorted(group - {track}, key=lambda t: self.life.get(t, ("", 0, 0))[1])
        if not rest:
            return
        new_root = rest[0]
        for t in rest:
            self.parent[t] = new_root
        self.parent[track] = track
        self.members.pop(root, None)
        self.members[new_root] = set(rest)
        self.members[track] = set()
        self.never |= {self._key(track, t) for t in rest}
        self.stats["unlinked"] += 1
        if self.store is not None and hasattr(self.store, "unlink_track"):
            self.store.unlink_track(track, new_root)
            for t in rest:
                if t != new_root:
                    self.store.link_tracks(ts, t, new_root)

    def _seen_together(self, ts, ids):
        """Two tracks of one camera seen this second in one group are two cows - joined when one seemed gone (a
        track taken back later: still_s, reacquire_s; or a handing over, link_overlap_s, that was none): the one with
        less evidence with the group's other cameras leaves it."""
        for cam, gs in ids.items():
            by_root = collections.defaultdict(list)
            for g in gs:
                by_root[self.root(g)].append(g)
            for r, tracks in by_root.items():
                if len(tracks) < 2:
                    continue
                group = (self.members.get(r) or {r}) | {r}
                others = [o for o in group if o in self.life and self.life[o][0] != cam]

                def now(t):                            # with the group now (the recent evidence), then over all
                    rec = [self.recent[self._key(t, o)] for o in others if self._key(t, o) in self.recent]
                    return (round(sum(v * np.exp(-(ts - last) / self.window) for v, last in rec), 3),
                            sum(self.ev.get(t, {}).get(o, 0.0) for o in others))
                keep = max(tracks, key=now)
                for t in tracks:
                    if t != keep:
                        self._unlink(t, ts)
                        self.stats["unlinked_seen_together"] += 1

    def _coverage(self, cam):
        """The floor cells (count_cell) this camera tracks in: its tracking zone sampled on a grid of its picture,
        mapped to the floor, one cell around added for the mapping's error."""
        if cam in self._cover:
            return self._cover[cam]
        f, c, cells = self.floor.get(cam), self.cam_cfg.get(cam) or {}, set()
        if f is not None:
            zone, excl = c.get("tracking_mask") or c.get("mask") or [], c.get("exclude") or []
            for u in np.linspace(0.005, 0.995, 80):
                for v in np.linspace(0.005, 0.995, 80):
                    b = [u, v, u, v]
                    if not in_mask(b, zone) or (excl and in_mask(b, excl)):
                        continue
                    x, y = f(b)
                    cx, cy = int(np.floor(x / self.count_cell)), int(np.floor(y / self.count_cell))
                    cells.update((cx + i, cy + j) for i in (-1, 0, 1) for j in (-1, 0, 1))
        self._cover[cam] = cells
        return cells

    def _who_counts(self, ts, per_cam, ids, pts):
        """Which boxes each camera counts this second -> {cam: [bool per box of per_cam]}. A box in its camera's mask
        (no mask: the whole picture) as ever. With count_holes one outside it, where another camera also tracks, is
        counted here when no camera counts her where she is: her joined track there outside its camera's mask too
        (the bigger box of the two counts her - the same answer on both cameras), or, not joined, no box of the
        other camera near her on the floor (count_dist) in that camera's mask - and of those near outside it, hers
        the biggest. Floor only this camera tracks, left out of its mask, stays uncounted: the mask said so."""
        inside = {cam: [(not self.masks.get(cam)) or in_mask(d["box"], self.masks[cam]) for d in ds]
                  for cam, ds in per_cam.items()}
        out = {cam: list(v) for cam, v in inside.items()}
        if not self.count_holes or not any(not all(v) for v in inside.values()):
            return out
        area = lambda cam, j: (max(0.0, per_cam[cam][j]["box"][2] - per_cam[cam][j]["box"][0]) *
                               max(0.0, per_cam[cam][j]["box"][3] - per_cam[cam][j]["box"][1]), cam)
        by_root = collections.defaultdict(list)
        for cam, gs in ids.items():
            for k, g in enumerate(gs):
                by_root[self.root(g)].append((cam, k))
        look = {frozenset(p) for p in self.by_look}
        for cam, ds in per_cam.items():
            if not self.masks.get(cam) or pts.get(cam) is None:
                continue
            others = [c for c in per_cam if c != cam and pts.get(c) is not None and frozenset((cam, c)) not in self.disjoint
                      and frozenset((cam, c)) not in look]
            for k in range(len(ds)):
                if inside[cam][k]:
                    continue
                mates = [(c, j) for c, j in by_root[self.root(ids[cam][k])] if c != cam]
                if mates:
                    if not any(inside[c][j] for c, j in mates):
                        out[cam][k] = all(area(cam, k) > area(c, j) for c, j in mates)
                    continue
                p = np.asarray(self._at(pts[cam][k]), float)
                cell = (int(np.floor(p[0] / self.count_cell)), int(np.floor(p[1] / self.count_cell)))
                seen_by = [c for c in others if cell in self._coverage(c)]
                if not seen_by:
                    continue
                near = [(c, j) for c in seen_by for j in range(len(per_cam[c]))
                        if not any(cc == cam for cc, _ in by_root[self.root(ids[c][j])])     # not another cow of mine
                        and np.hypot(*(np.asarray(self._at(pts[c][j])) - p)) <= self.count_dist]
                if any(inside[c][j] for c, j in near):
                    continue
                out[cam][k] = all(area(cam, k) > area(c, j) for c, j in near)
                self.stats["counted_in_a_hole"] += out[cam][k]
        return out

    def _counted_twice(self, ts, per_cam, ids):
        """A joined cow counted by two cameras at once (each in its own mask) for unlink_s seconds: two cows."""
        if not self.unlink_s:
            return
        counted = collections.defaultdict(list)                # root -> [(cam, track)]
        for cam, gs in ids.items():
            mask = self.masks.get(cam)
            if not mask:                                       # no mask: it counts the whole picture, and
                continue                                       # shares floor with whoever sees it too
            for g, d in zip(gs, per_cam[cam]):
                if in_mask(d["box"], mask):
                    counted[self.root(g)].append((cam, g, d))
        for root, seen in counted.items():
            cams = {}
            for cam, g, d in seen:
                cams.setdefault(cam, (g, d))
            if len(cams) < 2:
                continue
            for (ca, (ga, da)), (cb, (gb, db)) in itertools.combinations(sorted(cams.items()), 2):
                self._near_note(ca, da, cb, db)
                k = (root,) + self._key(ga, gb)
                self.both_counted[k] += 1
                if self.both_counted[k] >= self.unlink_s:
                    later = max((ga, gb), key=lambda t: self.life.get(t, ("", 0, 0))[1])
                    self._unlink(later, ts)
                    del self.both_counted[k]

    def _near_note(self, ca, da, cb, db):
        """Two calibrated cameras each counting a cow at nearly one floor place (within link_dist): still two
        cows (the barn, labelled: two cows lying side by side, each camera seeing the one nearer to it) -
        said once a place, as it may also be masks overlapping there (herd.py zones page)."""
        pa, pb = self._points(ca, [da]), self._points(cb, [db])
        if not pa or not pb or self._d(pa[0], pb[0]) > self.dist:
            return
        self.stats["counted_by_two_near"] += 1
        centre = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)          # the point the masks use (in_mask)
        (ua, va), (ub, vb) = centre(da["box"]), centre(db["box"])
        place = (ca, cb) + tuple(round(v * 10) for v in (ua, va, ub, vb))
        if place not in self.warned:
            self.warned.add(place)
            print(f"[mct] {ca} and {cb} each count a cow at nearly one floor place ({ca} {ua:.2f},{va:.2f} / "
                  f"{cb} {ub:.2f},{vb:.2f}): kept as two cows - two lying side by side, or the masks overlap "
                  "there (then cut one back: herd.py zones page)", flush=True)

    def _points(self, cam, ds):
        """[(floor point lying, standing, p_lying[, its covariance (link_px_sigma)])] of a camera's boxes."""
        f = self.floor.get(cam)
        if f is None:
            return None
        if self.link_points:
            how = [self.link_points.get(self._kind(d["box"], ds)) for d in ds]
            out = [(f(d["box"], 1.0), f(d["box"], 0.0), d.get("p_lying", 0.5)) if h is None else
                   (f(d["box"], 1.0, edge=h[0], heights=h[1]), f(d["box"], 0.0, edge=h[0], heights=h[1]),
                    d.get("p_lying", 0.5)) for d, h in zip(ds, how)]
        else:
            out = [(f(d["box"], 1.0), f(d["box"], 0.0), d.get("p_lying", 0.5)) for d in ds]
        if self.px:
            fm = self.floor_model.get(cam) or f
            out = [p + (self._cov(fm, d["box"], p[2]) + self._height_cov(p),) for p, d in zip(out, ds)]
        return out

    def _height_cov(self, p):
        """link_height_sigma's ellipse of a point (lying, standing, ...): the floor moves by (lying - standing) over the
        heights' span, link_height_sigma cm of height that much along the camera's view (none without a proj_mat:
        floor_points put both heights on one point)."""
        if not self.height_sigma:
            return np.zeros((2, 2))
        g = (np.asarray(p[0], float) - np.asarray(p[1], float)) / self.height_span
        return self.height_sigma ** 2 * np.outer(g, g)

    def _kind(self, b, ds):
        """A box among its camera's boxes of this second: "cut_bottom" / "cut_side" (the frame's edge within
        edge_margin), "hidden" (a nearer cow's box - lower in the picture - over her lower part, across at least
        30% of her width), else "clean"."""
        e = self.edge_margin
        if b[3] > 1 - e:
            return "cut_bottom"
        if b[0] < e or b[2] > 1 - e:
            return "cut_side"
        for d in ds:
            o = d["box"]
            if o is b:
                continue
            if min(b[2], o[2]) - max(b[0], o[0]) > 0.3 * (b[2] - b[0]) and o[1] < b[3] < o[3]:
                return "hidden"
        return "clean"

    def _zone_w(self, cam, pts):
        """Each point's weight in a second's evidence: link_zone_low where a priority zone puts its camera "low"."""
        w = np.ones(len(pts))
        for k, p in enumerate(pts):
            if self.pzones.level(cam, self._at(p)) == "low":
                w[k] = self.zone_low
                self.stats["link_zone_low"] += 1
        return w

    def _cut(self, ds):
        """Each box's weight in a second's evidence: link_edge_weight when the frame's edge cuts it, else 1."""
        e = self.edge_margin
        return np.array([self.edge_weight if min(d["box"][0], d["box"][1], 1 - d["box"][2], 1 - d["box"][3]) < e
                         else 1.0 for d in ds])

    def _cov(self, f, box, p_lying, eps=1e-3):
        """The floor covariance of a box's point: its pixel spread - link_px pixels of a 1920 x 1080 frame (as in the
        paper: a constant in the picture, so far away it is a lot of floor) plus link_px_sigma of the box's own width
        and height - through the mapping's derivative at that place (numeric), plus half link_sigma squared each way
        (so a pair's sum has link_sigma's)."""
        pl = 0.5 if p_lying is None else p_lying
        x0 = np.array(f(box, pl))
        J = np.stack([(np.array(f([box[0] + eps, box[1], box[2] + eps, box[3]], pl)) - x0) / eps,
                      (np.array(f([box[0], box[1] + eps, box[2], box[3] + eps], pl)) - x0) / eps], 1)
        su = self.px_rel * max(box[2] - box[0], 1e-3) + self.px_abs / 1920.0
        sv = self.px_rel * max(box[3] - box[1], 1e-3) + self.px_abs / 1080.0
        return J @ np.diag([su * su, sv * sv]) @ J.T + np.eye(2) * self.sigma ** 2 / 2

    @staticmethod
    def _look(da, db):
        """Every a against every b: 1 - cos of their frame ids (0.5 where either has none)."""
        def unit(d):
            e = d.get("emb")
            if e is None:
                return None
            e = np.asarray(e, np.float32)
            return e / max(float(np.linalg.norm(e)), 1e-9)
        ua, ub = [unit(d) for d in da], [unit(d) for d in db]
        return np.array([[0.5 if a is None or b is None else 1.0 - float(a @ b) for b in ub] for a in ua])

    def _d(self, p, q):
        best = np.inf
        for h, like in ((0, lambda r: r[2]), (1, lambda r: 1 - r[2])):
            d = np.hypot(p[h][0] - q[h][0], p[h][1] - q[h][1]) + self.pen * (2 - like(p) - like(q)) / 2
            best = min(best, d)
        return best

    @staticmethod
    def _at(p):
        """A floor point at the height its posture says (p: lying, standing, p_lying)."""
        return p[0] if (0.5 if p[2] is None else p[2]) >= 0.5 else p[1]

    def _dist(self, A, B, off=None):
        """Every a against every b, as _d: the floor distance at the height where they agree, the posture a prior;
        off (na x 2): b's points taken back by the offset learnt at a's place."""
        like = lambda P: np.array([0.5 if p[2] is None else p[2] for p in P], float)
        pa, pb = np.array([p[:2] for p in A], float), np.array([q[:2] for q in B], float)
        la, lb = like(A), like(B)
        best = None
        for h, wa, wb in ((0, la, lb), (1, 1 - la, 1 - lb)):
            diff = pa[:, None, h, :] - pb[None, :, h, :]
            if off is not None:
                diff = diff + off[:, None, :]
            d = np.hypot(diff[..., 0], diff[..., 1]) + self.pen * (2 - wa[:, None] - wb[None, :]) / 2
            best = d if best is None else np.minimum(best, d)
        return best

    def _llr_cov(self, ca, cb, A, B, look=None):
        """link_px_sigma: every a against every b, the log-likelihood that they are one cow under the sum of their
        floor covariances (or the cell's learnt spread, link_learn_spread) - at the height where it is best, the
        posture a prior; the look (link_look_cm) as that many cm more."""
        like = lambda P: np.array([0.5 if p[2] is None else p[2] for p in P], float)
        pa, pb = np.array([p[:2] for p in A], float), np.array([q[:2] for q in B], float)
        la, lb = like(A), like(B)
        S = np.array([p[3] for p in A])[:, None] + np.array([q[3] for q in B])[None, :]     # na x nb x 2 x 2
        shift = np.zeros((len(A), 1, 2))
        if self.learn_spread:
            for x, p in enumerate(A):
                got = self._spread(ca, cb, self._at(p))
                if got is not None:
                    shift[x, 0], S[x] = got[0], got[1]
        det = np.maximum(S[..., 0, 0] * S[..., 1, 1] - S[..., 0, 1] * S[..., 1, 0], 1e-9)
        inv = np.stack([np.stack([S[..., 1, 1], -S[..., 0, 1]], -1), np.stack([-S[..., 1, 0], S[..., 0, 0]], -1)], -2) \
            / det[..., None, None]
        scale = np.sqrt(np.sqrt(det))                          # the pair's sigma, one number (for the penalties)
        extra = 0.0 if look is None else self.look_cm * look
        best = None
        for h, wa, wb in ((0, la, lb), (1, 1 - la, 1 - lb)):
            diff = pb[None, :, h, :] - pa[:, None, h, :] - shift
            d2 = np.einsum("abi,abij,abj->ab", diff, inv, diff)
            q = np.square((self.pen * (2 - wa[:, None] - wb[None, :]) / 2 + extra) / scale)
            L = np.log((1 - self.wrong) * self.spread ** 2 / (2 * np.sqrt(det)) * np.exp(-(d2 + q) / 2) + self.wrong)
            best = L if best is None else np.maximum(best, L)
        return best

    def _spread(self, ca, cb, p):
        """The learnt (median b - a, covariance) of the joined pairs in a's cell at p, robust: the pairs within three
        MADs of the median; None until link_offset_min of them."""
        r = self.spreads.get((ca, cb, self._cell(p)))
        if r is None or len(r) < self.offset_min:
            return None
        R = np.asarray(r)
        med = np.median(R, 0)
        mad = 1.4826 * np.median(np.abs(R - med), 0) + 1e-6
        keep = R[(np.abs(R - med) <= 3 * mad).all(1)]
        if len(keep) < max(3, self.offset_min // 2):
            return None
        return med, np.cov(keep.T) + np.eye(2) * 1.0

    def _llr(self, D):
        """log p(this distance | one cow) / p(it | two cows): one cow's two points a 2-D normal of link_sigma, in
        link_wrong of the seconds anywhere; two cows' anywhere within link_spread."""
        s2 = 2 * self.sigma ** 2
        return np.log((1 - self.wrong) * self.spread ** 2 / s2 * np.exp(-np.square(D) / s2) + self.wrong)

    def _cell(self, p):
        return (int(np.floor(p[0] / self.cell)), int(np.floor(p[1] / self.cell)))

    def _offset(self, ca, cb, P):
        """The learnt b - a at each of a's points P, from joined pairs: the cell's median, else the whole pair's,
        else none yet."""
        med = lambda k: np.median(np.asarray(self.offsets[k]), 0) \
            if k in self.offsets and len(self.offsets[k]) >= self.offset_min else None
        whole = med((ca, cb, None))
        out = np.zeros((len(P), 2))
        for x, p in enumerate(P):
            o = med((ca, cb, self._cell(p)))
            o = whole if o is None else o
            if o is not None:
                out[x] = o
        return out

    def _by_llr(self, ts, ca, cb, ids, per_cam, pts):
        """link_rule "llr": the evidence of every pair of the two cameras' tracks this second, then the joins."""
        A, B = pts[ca], pts[cb]
        pa = np.array([self._at(p) for p in A], float)
        pb = np.array([self._at(q) for q in B], float)
        D = self._dist(A, B, self._offset(ca, cb, pa) if self.learn else None)
        look = self._look(per_cam[ca], per_cam[cb]) if self.look_cm else None
        if look is not None:
            D = D + self.look_cm * look
        L = self._llr_cov(ca, cb, A, B, look) if self.px else self._llr(D)
        if self.edge_weight != 1.0:
            L = L * self._cut(per_cam[ca])[:, None] * self._cut(per_cam[cb])[None, :]
        if self.pzones:
            L = L * self._zone_w(ca, A)[:, None] * self._zone_w(cb, B)[None, :]
        ga, gb = ids[ca], ids[cb]
        bx, by = D.argmin(1), D.argmin(0)
        for x, y in enumerate(bx):
            if by[y] == x:
                self.nearest.append(float(D[x, y]))
        for x, a in enumerate(ga):
            for y, b in enumerate(gb):
                k = self._key(a, b)
                self.both[k] += 1
                self.ev[a][b] = self.ev[b][a] = self.ev[a].get(b, 0.0) + float(L[x, y])
                v, last = self.recent.get(k, (0.0, ts))
                self.recent[k] = (v * np.exp(-(ts - last) / self.window) + float(L[x, y]), ts)
                self.dirty.add(k)
        if self.learn or self.learn_spread:                    # the bend (and spread), from the cows already joined
            for x, y in enumerate(bx):
                if by[y] == x and self.root(ga[x]) == self.root(gb[y]):
                    o = pb[y] - pa[x]
                    if self.learn_spread:
                        self.spreads[(ca, cb, self._cell(pa[x]))].append(o)
                    if self.learn and D[x, y] <= 3 * self.sigma:
                        self.offsets[(ca, cb, self._cell(pa[x]))].append(o)
                        self.offsets[(ca, cb, None)].append(o)
        # the joins: the two cameras' tracks of this second matched one to one by their evidence (best assignment -
        # a row of cows seen shifted by half a stall is told by the row, not by each cow); a pair is joined when
        # forbidding it costs the assignment link_llr_margin
        cand = [(x, y) for x, a in enumerate(ga) for y, b in enumerate(gb)
                if self.recent[self._key(a, b)][0] >= self.llr_join and self.both[self._key(a, b)] >= self.min_s
                and self.root(a) != self.root(b)]
        if not cand:
            return
        W = np.array([[self.recent[self._key(a, b)][0] for b in gb] for a in ga])
        if self.group_veto:
            # the other cameras of the two groups: their tracks' recent evidence with the other group's - a third
            # camera that saw a's cow and b's apart vetoes the pair
            for x, y in cand:
                if self._cross(ga[x], gb[y], ts) < -self.group_veto:
                    W[x, y] = NEG
                    self.stats["link_group_veto"] += 1
        W[W < self.llr_join] = NEG
        best = assign(W)
        total, chosen = sum(W[r, c] for r, c in best), set(best)
        for x, y in cand:
            if (x, y) not in chosen:
                self.stats["llr_not_assigned"] += 1
                continue
            W2 = W.copy()
            W2[x, y] = NEG
            if total - sum(W2[r, c] for r, c in assign(W2)) < self.llr_margin:
                self.stats["llr_ambiguous"] += 1
                continue
            self._union(ga[x], gb[y], ts)

    def flush_evidence(self, ts):
        """The pairs' evidence changed since the last time into the store (track_evidence): the night sums it per
        pair of cows (cow_merges). Pairs seen together less than link_min_s are left out."""
        if self.store is not None and hasattr(self.store, "put_evidence"):
            self.store.put_evidence([(a, b, self.ev[a][b], self.both[(a, b)], ts) for a, b in self.dirty
                                     if b in self.ev.get(a, {}) and self.both[(a, b)] >= self.min_s])
        self.dirty.clear()
        self.flushed = ts

    def _forget(self, ts, keep_s=3600.0):
        """The evidence of tracks gone for keep_s: a live barn makes thousands of tracks a day."""
        self.flush_evidence(ts)
        for t in [t for t, q in self.path.items() if q and ts - q[-1][0] > keep_s]:
            del self.path[t]
        gone = {t for t, (_, _, last) in self.life.items() if ts - last > keep_s and t in self.ev}
        for t in gone:
            for o in self.ev.pop(t):
                if o in self.ev:
                    self.ev[o].pop(t, None)
                self.both.pop(self._key(t, o), None)
                self.recent.pop(self._key(t, o), None)

    def _clocks(self, ts, ids, pts):
        """Each track's floor path (the last 4 x lag_window_s); for two cameras' tracks of one cow that walks (joined, or
        both walking and each other's nearest), every lag_window_s: how far apart b's path lies from a's when b's frames are taken as
        stamped tau late, for every tau within lag_max_s (0.1 s apart) - summed per camera pair over every such
        walk, the tau where the sum is least is how late b's frames come (clocks())."""
        if self.lag_next and int(ts) % 600 == 0:               # the paths of tracks long gone
            old = ts - 2 * (self.lag_window + self.lag_max)
            for t in [t for t, q in self.path.items() if not q or q[-1][0] < old]:
                del self.path[t]
            self.lag_next = {k: v for k, v in self.lag_next.items() if v >= old}
        for cam, gs in ids.items():
            if pts.get(cam):
                for g, p in zip(gs, pts[cam]):
                    self.path[g].append((ts, *self._at(p)))
        cams = sorted(c for c in ids if pts.get(c))
        for i, ca in enumerate(cams):
            for cb in cams[i + 1:]:
                if frozenset((ca, cb)) in self.disjoint:
                    continue
                # a cow walking on both: her tracks joined, or two tracks walking now and each other's nearest
                # (within 3 x link_dist: an unknown lag puts her that far behind herself)
                walk = {g: self._walking(g) for g in ids[ca] + ids[cb]}
                ma = [(a, walk[a]) for a in ids[ca] if walk[a] is not None]
                mb = [(b, walk[b]) for b in ids[cb] if walk[b] is not None]
                pairs = {(a, b) for a in ids[ca] for b in ids[cb] if self.root(a) == self.root(b)}
                if ma and mb:
                    D = np.array([[np.hypot(*(p - q)) for _, q in mb] for _, p in ma])
                    for x, y in enumerate(D.argmin(1)):
                        if D[:, y].argmin() == x and D[x, y] <= 3 * self.dist:
                            pairs.add((ma[x][0], mb[y][0]))
                for a, b in pairs:
                    if ts < self.lag_next.get((a, b), -np.inf):
                        continue
                    curve = self._lag_curve(a, b, ts)
                    if curve is not None:
                        k = (ca, cb)
                        self.lags[k] = curve if k not in self.lags else self.lags[k] + curve
                        self.lag_n[k] += 1
                        self.lag_next[(a, b)] = ts + self.lag_window            # its next stretch

    def _walking(self, g):
        """Where track g is now if she walks (her floor path over the last 7 s, smoothed, moved at least a sixth of
        link_dist a second), else None."""
        path = self.path.get(g)
        P = np.array([p for p in path if p[0] >= path[-1][0] - 7], float) if path else np.zeros((0, 3))
        if len(P) < 5:
            return None
        h = len(P) // 2
        a, b = np.median(P[:h, 1:], 0), np.median(P[h:, 1:], 0)
        dt = max(np.median(P[h:, 0]) - np.median(P[:h, 0]), 1e-6)
        return b if np.hypot(*(b - a)) / dt >= self.dist / 6 else None

    def _lag_curve(self, a, b, ts):
        """a's path (the last 2 x lag_window_s, within lag_max_s of b's ends) against b's (interpolated), b taken
        as tau late: the summed distance of her moments in motion (each capped at 2 x link_dist: a wrong second costs
        no more) for every tau, and how many moments - or None when she did not walk, or either track was not seen
        enough."""
        taus = np.arange(-self.lag_max, self.lag_max + 1e-9, 0.1)
        B = np.array(self.path[b], float)
        if len(B) < self.lag_window / 2:
            return None
        # a's moments of the last 2 x lag_window_s that b's path covers at every tau tried: each tau scored on the
        # same stretch
        A = np.array([q for q in self.path[a] if max(B[0, 0] + self.lag_max, ts - 2 * self.lag_window) <= q[0]
                      <= B[-1, 0] - self.lag_max], float)
        if len(A) < 6:
            return None
        # only her moments in motion tell the time (a lying cow is anywhere in time): her path smoothed over 7 s (no
        # one wrong second) moving at least a sixth of link_dist a second over 6 s
        sm = np.array([np.median(A[max(0, i - 3):i + 4, 1:], 0) for i in range(len(A))])
        lo, hi = np.maximum(np.arange(len(A)) - 3, 0), np.minimum(np.arange(len(A)) + 3, len(A) - 1)
        v = np.hypot(*(sm[hi] - sm[lo]).T) / np.maximum(A[hi, 0] - A[lo, 0], 1e-6)
        moving = v >= self.dist / 6
        if moving.sum() < 3:
            return None
        A = A[moving]
        t = A[:, 0][None, :] + taus[:, None]
        bx, by = np.interp(t, B[:, 0], B[:, 1]), np.interp(t, B[:, 0], B[:, 2])
        return np.append(np.minimum(np.hypot(A[None, :, 1] - bx, A[None, :, 2] - by), 2 * self.dist).sum(1), len(A))

    def clocks(self, min_n=5):
        """{(cam a, cam b): (s b's frames come late against a's, how many walks it rests on, how much nearer the
        paths lie there than a second either side - cm, the sharper the surer)}; the distances of every moment a
        cow was walking, summed (the last number of each curve: how many moments)."""
        taus = np.arange(-self.lag_max, self.lag_max + 1e-9, 0.1)
        out = {}
        for k, curve in self.lags.items():
            if self.lag_n[k] < min_n:
                continue
            c = curve[:-1] / max(curve[-1], 1.0)               # summed over every moment in motion: their mean
            i = int(np.argmin(c))
            side = [c[j] for j in (i - 10, i + 10) if 0 <= j < len(c)]
            out[k] = (round(float(taus[i]), 1), int(self.lag_n[k]), float(np.mean(side) - c[i]) if side else 0.0)
        return out

    def update_all(self, ts, per_cam):
        with self.lock:
            self.last_ts = ts
            if self.rule == "llr" and (self.flushed is None or ts - self.flushed >= 600):
                self._forget(ts)
            # each camera's tracks as given (a store replayed: herd.py relink), else its own tracker's - its boxes'
            # floor points along, for a joined track to ask its other camera where the cow is (link_cross_*)
            if self.cam_tracker.partner is not None:
                per_cam = {cam: self._with_floor(cam, ds) for cam, ds in per_cam.items()}
            raw = {cam: ([d["track"] for d in ds] if ds and all("track" in d for d in ds)
                         else self.cam_tracker.update(cam, ts, ds)) for cam, ds in per_cam.items()}
            # the low boxes no track took ([tracker] low_score) are no cow here: left out, None in the answer
            per_cam = {cam: [d for d, g in zip(ds, raw[cam]) if g is not None] for cam, ds in per_cam.items()}
            ids = {cam: [g for g in gs if g is not None] for cam, gs in raw.items()}
            for late, earlier in self.cam_tracker.late_links:    # a cow taken back late: before life grows
                if late in self.life and earlier in self.life:
                    self._union(late, earlier, ts)
            self.cam_tracker.late_links.clear()
            for cam, gs in ids.items():
                for g in gs:
                    c, first, _ = self.life.get(g, (cam, ts, ts))
                    self.life[g] = (cam, first, ts)
                    self.members.setdefault(g, set())
            self._seen_together(ts, ids)
            self._counted_twice(ts, per_cam, ids)
            if self.by_look:
                self._by_look(ts, per_cam, ids)
            if self.disjoint and self.apart is not None:       # cameras with no floor in common: two cows
                apart = [(self.root(a), self.root(b)) for ca, cb in itertools.combinations(sorted(ids), 2)
                         if frozenset((ca, cb)) in self.disjoint for a in ids[ca] for b in ids[cb]]
                if apart:
                    self.apart([(a, b) for a, b in apart if a != b], ts)
            pts = {cam: self._points(cam, per_cam[cam]) for cam in per_cam}
            counts = self._who_counts(ts, per_cam, ids, pts)
            self.count_last = {}
            for cam, gs in raw.items():
                it = iter(counts.get(cam, ()))
                self.count_last[cam] = [None if g is None else next(it, False) for g in gs]
            self._clocks(ts, ids, pts)
            cams = [c for c in per_cam if pts[c] is not None and pts[c]]
            for i, ca in enumerate(cams):
                for cb in cams[i + 1:]:
                    if frozenset((ca, cb)) in self.disjoint:
                        continue
                    if self.rule == "llr":
                        self._by_llr(ts, ca, cb, ids, per_cam, pts)
                        continue
                    D = np.array([[self._d(p, q) for q in pts[cb]] for p in pts[ca]])
                    if self.look_cm and D.size:                # place and look in one number
                        D = D + self.look_cm * self._look(per_cam[ca], per_cam[cb])
                    for x, ga in enumerate(ids[ca]):
                        for y, gb in enumerate(ids[cb]):
                            self.both[self._key(ga, gb)] += 1
                    if D.size == 0:
                        continue
                    bx, by = D.argmin(1), D.argmin(0)
                    for x, y in enumerate(bx):
                        if by[y] == x:
                            self.nearest.append(float(D[x, y]))
                        if by[y] == x and D[x, y] <= self.dist:
                            if self.margin:
                                row = np.delete(D[x], y)
                                col = np.delete(D[:, y], x)
                                others = np.concatenate([row, col])
                                if others.size and others.min() < D[x, y] + self.margin:
                                    self.stats["near_but_next_cow_close"] += 1
                                    continue
                            k = self._key(ids[ca][x], ids[cb][y])
                            self.near[k] += 1
                            self.near_of[k[0]][k[1]] += 1
                            self.near_of[k[1]][k[0]] += 1
                            if self.near[k] < self.min_s:
                                continue
                            if self.vote:                 # the most often near, clearly - not most of the time
                                # rivals: the other tracks of the partner's own camera (a third camera's track of
                                # the same cow is no rival - four cameras see one cow three times over)
                                c0, c1 = self.life[k[0]][0], self.life[k[1]][0]
                                rival = max([c for o, c in self.near_of[k[0]].items() if o != k[1] and self.life[o][0] == c1] +
                                            [c for o, c in self.near_of[k[1]].items() if o != k[0] and self.life[o][0] == c0] + [0])
                                if self.near[k] >= self.vote * rival and self.near[k] >= self.vote_share * self.both[k]:
                                    self._union(k[0], k[1], ts)
                            elif self.near[k] >= self.share * self.both[k]:
                                self._union(k[0], k[1], ts)
            self.raw_last = raw
            return {cam: [None if g is None else self.root(g) for g in gs] for cam, gs in raw.items()}

    def two_cows(self, a, b):
        """a and b (tracks, or the joined groups they are in) hold tracks of one camera alive at the same time: two
        cows for certain - whichever camera each was seen on (the gallery's claims: one cow's name not on two). Read
        without the lock (the gallery asks under its own): a moment's change gives no answer."""
        try:
            ra, rb = self.root(a), self.root(b)
            if ra == rb or ra not in self.life or rb not in self.life:
                return False
            ga = set(self.members.get(ra) or ()) | {ra}
            gb = set(self.members.get(rb) or ()) | {rb}
            return any(x in self.life and y in self.life and self._clash(x, y) for x in ga for y in gb)
        except (RuntimeError, KeyError):
            return False

    def _with_floor(self, cam, ds):
        pts = self._points(cam, ds) if ds and not all("track" in d for d in ds) else None
        return [dict(d, xy_link=self._at(p)) for d, p in zip(ds, pts)] if pts else ds

    def _partner_at(self, cam, gid, ts):
        """Where the cameras gid is joined to see its cow now (their tracks' last second, each pair's offset over
        the last minute taken off) - None when none saw her a moment ago."""
        r = self.root(gid)
        group = self.members.get(r) or set()
        if len(group) < 2:
            return None
        mine = self.path.get(gid)
        out = []
        for o in group | {r}:
            if o == gid or o not in self.life or self.life[o][0] == cam:
                continue
            q = self.path.get(o)
            if not q or ts - q[-1][0] > 2.0:
                continue
            off = (0.0, 0.0)
            if mine:
                at = {t: (x, y) for t, x, y in q if t >= ts - 60}
                d = [(x - at[t][0], y - at[t][1]) for t, x, y in mine if t in at]
                if len(d) >= 10:
                    off = tuple(np.median(np.array(d), 0))
            out.append((q[-1][1] + off[0], q[-1][2] + off[1]))
        return tuple(np.mean(np.array(out), 0)) if out else None

    def track_at(self, cam, ts, box):
        t = self.cam_tracker.track_at(cam, ts, box)
        return None if t is None else self.root(t)

    def track_at_raw(self, cam, ts, box):
        """The camera's own track there (track_at: the joined one)."""
        return self.cam_tracker.track_at(cam, ts, box)

    def track_only(self, cam, ts, dets):
        """A frame between the seconds: the camera's own tracker only (no joining - that is per second); its boxes'
        floor points along for a joined track to ask its other camera (link_cross_*)."""
        with self.lock:
            if self.cam_tracker.partner is not None:
                dets = self._with_floor(cam, dets)
            self.cam_tracker.update(cam, ts, dets)
