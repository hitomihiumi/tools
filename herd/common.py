"""Shared by every part of herd: configuration, geometry, small IO helpers.

herd is the barn system of the PDF brief: identify each of up to 60 cows by
appearance and gait, record lying / standing / feeding / drinking / idle time
every second and rumination every minute, and report and alert from that.
It reuses cowbench (CBVD-5 loading, the RT-DETRv2 detector) by path.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
BENCH = os.path.join(REPO, "cowbench")
# Appended, not prepended: herd's own modules (report, train, ...) win over
# cowbench's namesakes; cowbench only lends cbvd, tracks, detect, detector.
for p in (BENCH, os.path.join(BENCH, "lora")):
    if p not in sys.path:
        sys.path.append(p)

POSTURES = ("standing", "lying")
ACTIVITIES = ("feeding", "drinking", "none")          # rumination is its own head
STATES = ("lying", "standing", "feeding", "drinking", "ruminating", "idle")


# ------------------------------------------------------------------ config

DEFAULTS = {
    "farm": {"timezone_offset_hours": 0, "migration_weekday": 1, "migration_hour": 10, "nightly_hour": 2},
    # track_fps > fps: the detector and the tracker on frames between the seconds too (a walking cow keeps
    # her track); what is written stays once a second
    "sampling": {"fps": 1.0, "track_fps": 1.0, "burst_every_s": 60, "burst_seconds": 7.0, "burst_fps": 25.0,
                 "burst_detect_fps": 5.0, "frame_width": 1920},   # Full HD: far cows keep their pixels
    # burst_crop: a burst's crops this many px (0: crop, as the model was taught). The barn's labelled frames
    # (herd.py resolution): the same-cow nearest 92.2% at 168 as at 224, posture 77 -> 72% (the 1 fps crops stay)
    "model": {"checkpoint": "", "encoder": "facebook/dinov2-small", "crop": 224, "grid": 2, "rumination": "",
              "identity": "", "burst_crop": 0},
    "detector": {"weights": "", "threshold": None, "tiles": None},   # None: as the detector was trained
    # still_*: a cow lost is waited for still_s at the same place, still_long_s when she had not moved for
    # still_for_s before (as [mct])
    # kalman: a track's box is matched where its speed puts it now (common.BoxKalman), not where it was last.
    # low_score > 0 (under [detector] threshold): ByteTrack's second round - boxes the detector is unsure of
    # (low_score <= score < threshold) only continue a track the camera had a moment ago (IoU low_iou with
    # where it is expected), or a cow lying still at her place; they never start a track (mct_sim.py --detector)
    # inside_low > 0 (e.g. 0.8): a box at least that much inside a bigger box of the same frame is taken as unsure
    # too - a piece of a cow (her head, her back half) where standing cows crowd, which started tracks of its own
    # and took her neighbours' (the barn's cam1, a row of cows at the fence: a labelled cow on her own track
    # 42% -> 60% of the time); a cow half hidden behind another keeps the track that expects her
    "tracker": {"iou": 0.3, "max_age_s": 5, "still_s": 60.0, "still_long_s": 300.0, "still_iou": 0.5,
                "still_contain": 0.8, "still_for_s": 30.0, "still_moved": 0.3,
                "kalman": False, "low_score": 0.0, "low_iou": 0.5, "inside_low": 0.0},
    "identity": {"prototypes_per_cow": 6, "history_days": 7, "max_error": 0.01,
                 "new_cow_similarity": 0.55, "new_cow_min_bursts": 20, "retire_after_hours": 48,
                 # the herd's size (0: no limit): at it, no new ids are made - unknown bursts wait in the pool
                 "max_cows": 0,
                 # nightly merge of one cow's split profiles (gallery.deduplicate)
                 "merge_similarity": 0.68, "merge_max_conflict_rate": 0.005,
                 # a cow's claim by a track holds this long; a track seen at the same time
                 # elsewhere takes it only with a clearly better burst
                 "claim_s": 120.0, "claim_steal_margin": 0.08,
                 # two tracks of one camera are two cows once seen together this many seconds with
                 # boxes overlapping less than cannot_link_max_iou (mct.CoSeen)
                 "cannot_link_min_s": 5, "cannot_link_max_iou": 0.3,
                 # tracks two cameras count (their masks, which share no floor) at the same second this many
                 # seconds: two cows (0: off - when masks were drawn overlapping)
                 "counted_apart_s": 10,
                 # the night's new cows: tracks the linker joined across cameras grouped as one cow first. Off: on
                 # the 09 Nov barn (4 corner cameras, place joins ~half of them two neighbours) it mixed cows
                 # (second half IDF1 60 -> 51)
                 "enroll_joined": False,
                 # [[priority_zones]]: a confirmed burst of a camera "low" in the zone where the cow stood counts this
                 # much in naming her joined group (report.track_map), "high" this much, no zone 1 - the cameras that
                 # see the cows there well name them
                 "name_zone_low": 0.25, "name_zone_high": 2.0,
                 # a confirmed burst's crop kept as the cow's face per camera, one each face_every_s, the last
                 # face_keep (gallery/faces/): what a person compares in herd.py merges page
                 "face_every_s": 600.0, "face_keep": 6},
    "lameness": {"enabled": False},
    "alerts": {"baseline_days": 7, "min_baseline_days": 3, "min_observed_minutes": 120,
               "mad_z": 3.0, "rumination_drop": 0.20, "lying_directions": ["low", "high"],
               "lying_change": 0.20},
    "report": {"period_days": 3},
    # keep_fingerprints: every burst's fingerprint (float16) in the store's burst_fp - for matching tried afresh
    # offline (trial keeps them); ~0.5 kB a burst
    "store": {"path": "herd.sqlite", "keep_fingerprints": False},
    # the barn's bursts kept for training identity on the barn's own cows (barn_dataset.py)
    "training_cache": {"enabled": False, "every_n": 10, "folder": "training_cache", "max_gb": 200},
    # Where a camera works at all. Far cows are too small to identify or to read a
    # posture from (CBVD-5: the smallest quarter is found half the time), and with
    # overlapping cameras the far floor of one is the near floor of another - so
    # they are not tried: boxes under these sizes are dropped, and a camera's
    # `exclude` polygons (the far zone) are greyed out before the detector sees the
    # frame. Per camera the same keys override these. herd.py eval-det suggests values.
    "zone": {"min_box_pct": 0.0, "min_box_side_px": 0, "blank_excluded": True},
    # one track per cow across cameras (mct.py), off by default; a cow's frame id is the herd
    # model's transformer on one frame. Cameras then track in their `tracking_mask` (overlapping the
    # neighbours') and still count only in their `mask`.
    "mct": {"enabled": False, "neighbours": [], "disjoint": [], "portals": [],
            "w_iou": 0.65, "ema": 0.2,
            "reacquire_s": 10.0, "reacquire_sim": 0.7, "reacquire_dist": 0.15,
            # late: a new track with late_n frame ids over late_s s against the tracks its camera lost in
            # the late_window_s before, near (late_dist) - track fingerprint against track fingerprint
            # (mean of frame ids); off at late_sim 0 - set it (e.g. thresholds.json's late_sim) to try it;
            # MmCows, twice: the same IDF1 with it, purity a point lower
            "late_sim": 0.0, "late_margin": 0.03, "late_n": 3, "late_s": 3.0, "late_window_s": 60.0,
            "late_dist": 0.3,
            # a cow lying or standing still: her box back at the same place within still_s is her (the same
            # place: boxes overlapping still_iou, or one still_contain inside the other - a cow half hidden
            # by her neighbour); one that had not moved for still_for_s before she was lost is waited for
            # still_long_s (the detector loses lying cows for minutes: barn, 4 cameras, 8 min - tracks 108
            # -> 31 on one camera); one that walked is not (another cow may lie down where she was)
            "still_s": 60.0, "still_iou": 0.5, "still_contain": 0.8, "still_long_s": 300.0, "still_for_s": 30.0,
            "still_moved": 0.3,
            "handover_s": 2.5, "handover_min_sim": 0.5, "handover_margin": 0.05, "portal_extra_sim": 0.08,
            # with calibrated cameras (proj_mat or floor_points): a cow is passed on by where she
            # stands - within handover_dist of a cow another camera sees, the next one at least
            # handover_dist_margin further (units of the calibration, e.g. cm). apart_dist > 0:
            # cows seen at the same second this far apart by two cameras are two cows
            "handover_dist": 100.0, "handover_dist_margin": 50.0, "apart_dist": 0.0,
            # mode "fused" (calibrated cameras): every second all cameras on one floor plan - points of
            # different cameras within fuse_dist are one cow, one tracker on the floor (mct.FloorTracker);
            # boxes cut by the frame's edge (edge_margin) weigh edge_weight; points off floor_area (a
            # polygon in floor units) are phantoms and stay with their camera
            "mode": "handover", "fuse_dist": 160.0, "fuse_gate": 150.0, "max_speed": 80.0,
            "edge_margin": 0.01, "edge_weight": 0.15, "floor_area": [], "height_penalty": 40.0,
            # mode "link": each camera tracks its own cows, tracks of two cameras are joined when for
            # link_min_s seconds they were each other's nearest on the floor within link_dist, in
            # link_share of the seconds both were seen (mct.TrackletLinker; reports follow track_links)
            # MmCows with the identity model (frame-against-frame, calibrated): link_dist 160 against 120 -
            # IDF1 over all cameras 0.496 -> 0.540, purity 72 -> 77%, wrong joins 2095 -> 1682
            "link_dist": 160.0, "link_min_s": 5, "link_share": 0.6,
            # link_vote > 0: by vote instead of link_share - a pair is joined once its seconds together are
            # link_vote times those of either track with any other (and at least link_min_s, and link_vote_share
            # of the seconds both were seen): an imperfect floor mapping (the barn's cam1/cam2, right in ~70% of
            # the seconds) still puts the right pair together most often (crosscam: ~95% of cows), never 60%
            "link_vote": 0.0, "link_vote_share": 0.15,
            # link_look_cm > 0: the look counts too - two cows' floor distance plus link_look_cm times their
            # frame ids' cosine distance (1 - cos): place, then look, in one number (0: place alone)
            "link_look_cm": 0.0,
            # link_rule "llr" (mct_sim.py): instead of counting seconds near, each second both are seen adds the
            # log-likelihood that two tracks are one cow from their floor distance - one cow's two points
            # link_sigma apart (0: link_dist / 2.5), link_wrong of the seconds anywhere; two cows anywhere within
            # link_spread (0: 4 x link_dist) - a near second counts for, a far one against; joined at link_llr
            # when the two cameras' tracks matched one to one (best assignment) keep the pair and forbidding it
            # costs link_llr_margin - on the evidence fading with link_window_s (s: a cow's new track is not
            # outweighed by her neighbour's hours; the night's cow_merges takes the whole sums).
            # link_learn_offset: the floor's bend between two cameras learnt from the pairs joined (median per
            # link_offset_cell, 0: 2 x link_dist; the whole pair's while a cell has under link_offset_min)
            "link_rule": "near", "link_sigma": 0.0, "link_wrong": 0.3, "link_spread": 0.0, "link_llr": 40.0,
            "link_llr_margin": 20.0, "link_window_s": 120.0, "link_learn_offset": False, "link_offset_cell": 0.0,
            "link_offset_min": 30,
            # link_px > 0 (e.g. 8): each floor point its own uncertainty - link_px pixels (of a 1920 x 1080 frame)
            # plus link_px_sigma of the box's size in the picture, through the floor mapping's derivative there
            # (cm near the camera, metres far along its view), plus link_sigma's (then smaller: the calibration's
            # floor, e.g. 30); pairs compared by Mahalanobis distance. link_learn_spread: per link_offset_cell the
            # joined pairs' own spread and shift, once link_offset_min of them
            "link_px": 0.0, "link_px_sigma": 0.0, "link_learn_spread": False,
            # link_height_sigma > 0 (cm, llr; a proj_mat camera): a box's point is put on the floor at an assumed
            # height (body_height_*), and the cow's real one is off by about this much - which a camera looking
            # at her from far and low turns into ctg(angle) times as much floor along its view (the barn's corner
            # cameras: 10 cm of height ~ 56 cm of floor). Each point gets that ellipse (plus link_sigma's, as
            # link_px); pairs compared by Mahalanobis distance. link_edge_weight < 1 (llr): a second's evidence
            # of a box cut by the frame's edge (edge_margin) counts this much - its centre is not the cow's
            "link_height_sigma": 0.0, "link_edge_weight": 1.0,
            # link_points (proj_mat cameras): where on a box her floor point is taken from, by kind of box -
            # "hidden" (a nearer cow's box over her lower part), "cut_side", "cut_bottom" (the frame's edge,
            # edge_margin) - as [edge, height lying, height standing], edge "centre" or "top" (the back's line):
            # a box whose lower part is not hers has its centre off hers, the top is still her back. {}: the box
            # centre at body_height_* for every box. The barn (relink 09 Nov): {hidden = ["centre", 90, 90],
            # cut_side = ["top", 80, 160], cut_bottom = ["top", 180, 180]}
            "link_points": {},
            # link_group_veto > 0 (llr): a pair of tracks weighed with the other cameras of their two groups - the
            # recent evidence between those tracks: under -link_group_veto the pair is not joined (a third camera saw
            # the two cows apart). Off: +1.9 IDF1 on one relink, nothing on two others (GUIDE)
            "link_group_veto": 0.0,
            # [[priority_zones]] (herd.py studio, tool Priority): in a zone where a camera is "low", its boxes' evidence
            # with the other cameras' counts this much (a camera that sees the cows there badly - the feed rail from
            # behind the heads); "high" and no zone count in full
            "link_zone_low": 0.25,
            # with link_rule "llr", nightly: one cow under two names (each camera's gallery naming her side) made
            # one when the evidence of all their tracks together reaches cow_merge_llr, cow_merge_margin ahead of
            # every rival (pipeline.merge_by_place, mct.cow_merges; 0: off)
            "cow_merge_llr": 200.0, "cow_merge_margin": 100.0,
            # below that, down to cow_review_llr / cow_review_margin: a person is asked (herd.py merges page)
            "cow_review_llr": 60.0, "cow_review_margin": 30.0,
            # link mode, neighbours with no floor mapping (a narrow strip along a fence): a cow one camera sees
            # beyond its mask (tracking_mask) joined to the other's counted cow by look - mean cos of frame
            # ids over look_min_s s at least look_min_sim, look_margin above the next cow
            # (barn, 8 min: 0.5 / 0.05 / 10 s joined two different cows - the identity model alone is weak)
            "look_min_s": 30, "look_min_sim": 0.6, "look_margin": 0.1,
            # a joined cow counted by two cameras at once (each in its own mask) for unlink_s s: two cows -
            # the later track is taken out of the join (barn: a join by look whose cam4 track went on to
            # another cow, counted on both cameras 372 s)
            "unlink_s": 10,
            # strict joining (off at 0): the next cow link_margin further; no join of two groups holding
            # tracks seen together link_contra_s seconds but near in less than link_contra of them
            # MmCows: link_margin 50 halved the wrong joins (2330 -> 1309) at the same IDF1 (0.498);
            # link_contra barely helped and with the margin cost IDF1 - off
            "link_margin": 50.0, "link_contra_s": 10, "link_contra": 0.0,
            # link_rule "llr", link_strayed > 0: a join refused only because the other group holds a track of the
            # same camera that lived beside the newcomer - and that track's recent evidence with its group's other
            # cameras is under -link_strayed (it went on with another cow: a swap) - takes that track out of its
            # group, and the newcomer in (else one swap kept a cow apart for good). The barn's three trials of
            # 23 Oct relinked: IDF1 +1.3-2.0, a cow on both cameras under one name 54-62% -> 59-70% (at 10;
            # 20 alike, 40 worse); mct_sim 0.683 -> 0.688. 0: off
            "link_strayed": 10.0,
            # link_rival (llr, > 0): ... or whose evidence with its group's other cameras, summed over their lives, is
            # link_rival under the newcomer's (and a second together at least half as good as the newcomer's): a join
            # made early that the evidence since turned against (the barn's cows 6 and 9 crossed for 10 minutes:
            # -33 against 1518 and 1389), a short track gone off with another cow. The barn's four trials of 23 Oct
            # relinked: IDF1 67.8 -> 68.2, 72.5 -> 74.0, 73.1 -> 77.7, 71.9 -> 76.1%; mct_sim IDF1 alike
            # (0.688 -> 0.692), a cow on both cameras one track 73 -> 79%, but two cows on one track 386 -> 553
            # seconds: check it on a recording of your own. 0: off
            "link_rival": 200.0,
            # link_overlap_s (llr): two tracks of one camera alive at the same time for at most this long, the one begun
            # first ended (gone 10 s) before the other: a handing over, one cow - her box split from a neighbour's, her
            # old track lingering on the rest a moment (the barn's cow 19: 31 s, then her cameras apart for good).
            # Any group holding two tracks of one camera seen together is taken apart (the weaker one leaves). The
            # barn's four trials relinked: IDF1 68.2 / 74.0 / 77.7 -> 79.1 / 77.5 -> 78.9% (120 alike). 0: off
            "link_overlap_s": 60.0,
            # link_cross_* (llr): a joined track chooses its box with its other camera's word - where its joined track
            # there sees the cow now (the pair's own offset over the last minute taken off), in sigmas of
            # link_cross_sigma (0: link_sigma, else link_dist / 2.5). link_cross_w: a bonus of up to it for a box right
            # there; link_cross_confirm: a box taken other than by overlap (at her place when lost - still_s - taken
            # back, an unsure box) only if her other camera sees her within that many sigmas, and no box another
            # joined cow's other camera says is hers; link_cross_veto (0: off): no box at all farther. The barn's
            # 19 Oct: three cows side by side swapped tracks on cam2 (one walked in front of another) while cam1 saw
            # each where she was - played again, none swapped; a cow on her own track cam2 88 -> 92%, cam1 of 23 Oct
            # 56 -> 68%, a cow on both cameras in her one group 66 -> 68% / 51 -> 59%. The veto lost on 23 Oct
            # (cameras' floors farther apart there): off
            "link_cross_w": 0.2, "link_cross_confirm": 2.0, "link_cross_veto": 0.0, "link_cross_sigma": 0.0,
            # walker_size (with [tracker] kalman): a track still for still_for_s, its box one size the last minute
            # (within walker_stable), whose box this second is walker_size taller or shorter, while a track lost
            # walker_s ago at most was walking (walker_speed box heights a second) and its speed puts it on that box
            # better than the still cow's own place, at a size nearer its own: the box goes back to the walker, the
            # still track waits at its cow's place (still_s, still_long_s). 23 Oct replayed: cow 13 on her own track
            # 20 -> 39 of 42 moments, cow 23 6 -> 22 of 43; nothing else changed, 19 Oct unchanged. 0: off
            "walker_size": 0.2, "walker_s": 5.0, "walker_speed": 0.15, "walker_stable": 0.05,
            # count_holes (link): a cow outside her camera's mask that no camera counts where she is - two masks'
            # edges, drawn on two pictures, that do not meet on the floor - is counted by the camera tracking her:
            # joined to the other camera's track, by the one whose box of her is bigger when both are outside their
            # masks; not joined, when the other camera has no box within count_dist of her in its mask (0: 2.5 x
            # link_dist - her two points may lie 2-3 m apart where both cameras see far). Floor only her camera
            # tracks, left out of its mask, stays uncounted. 23 Oct replayed with the barn's masks: your cows counted
            # by exactly one camera 66 -> 78% (by none 286 -> 169 of 859 cow-moments, by both 2 -> 23)
            "count_holes": True, "count_dist": 0.0, "count_cell": 100.0,
            "body_height_lying": 55.0, "body_height_standing": 90.0,
            # the cameras' clocks from cows walking on two of them (TrackletLinker.clocks; said at the end of a run):
            # the shift of one's floor path, within lag_max_s, that lays it best on the other's over lag_window_s.
            # A camera's own [[cameras]] time_offset_s (s, default 0) moves its frames by it
            "lag_window_s": 20.0, "lag_max_s": 3.0},
    "cameras": [],
    # zones of the floor (the plan's units, cm) where some cameras are trusted more ("high") or less ("low") than
    # elsewhere: [[priority_zones]] name = "feed rail", floor = [[x, y], ...], cameras = {cam1 = "low", cam2 = "high"}
    # (herd.py studio draws them); a camera not named is as anywhere else. PriorityZones reads them
    "priority_zones": [],
}


def _merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load_config(path=None):
    """The TOML config merged over DEFAULTS; no file means defaults only."""
    cfg = DEFAULTS
    if path:
        with open(path, "rb") as fh:
            cfg = _merge(DEFAULTS, tomllib.load(fh))
    for cam in cfg["cameras"]:
        cam.setdefault("mask", [])
        cam.setdefault("exclude", [])
        cam.setdefault("name", cam.get("id"))
        for k, v in cfg["zone"].items():
            cam.setdefault(k, v)
    return cfg


# ---------------------------------------------------------------- geometry

class BoxKalman:
    """A box's centre and size and how fast they change (the constant-velocity filter of SORT / ByteTrack, frame
    units): where a walking cow's box will be at the next frame, so a cow that moved more than her box in a
    second is still matched. The noise scales with the box's height; a lying cow's speed stays ~0. Tuned for a
    frame a second, not ByteTrack's 30: a cow's speed may change by a good part of her box from one to the next."""

    W_POS, W_VEL = 1 / 20, 1 / 5

    def __init__(self, box, ts):
        import numpy as np
        cx, cy, w, h = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]
        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0])
        p, v = 2 * self.W_POS * h, 2 * self.W_VEL * h
        self.P = np.diag(np.square([p, p, p, p, v, v, v, v]))
        self.t = ts

    def _step(self, ts):
        import numpy as np
        dt = max(0.0, ts - self.t)
        F = np.eye(8)
        F[:4, 4:] = dt * np.eye(4)
        h = max(self.x[3], 1e-3)
        q = np.square([self.W_POS * h] * 4 + [self.W_VEL * h] * 4) * max(dt, 1e-3)
        return F @ self.x, F @ self.P @ F.T + np.diag(q)

    @staticmethod
    def _box(x):
        w, h = max(x[2], 1e-4), max(x[3], 1e-4)
        return [x[0] - w / 2, x[1] - h / 2, x[0] + w / 2, x[1] + h / 2]

    def predict(self, ts):
        """The box expected at ts (the filter itself unchanged)."""
        return self._box(self._step(ts)[0])

    def update(self, ts, box):
        import numpy as np
        x, P = self._step(ts)
        z = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]])
        H = np.eye(4, 8)
        R = np.diag(np.square([self.W_POS * max(z[3], 1e-3)] * 4))
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        self.x = x + K @ (z - H @ x)
        self.P = (np.eye(8) - K @ H) @ P
        self.t = ts


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def same_place(a, b, min_iou=0.5, contain=0.8):
    """Box b where box a was: overlapping min_iou, or the smaller one contain inside the other with the
    centres within half a box height (a cow half hidden by her neighbour)."""
    import numpy as np
    if iou(a, b) >= min_iou:
        return True
    if not contain:
        return False
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    d = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
    return small > 0 and ix * iy / small >= contain and d <= 0.5 * max(a[3] - a[1], b[3] - b[1])


def in_polygon(x, y, poly):
    """Ray casting; poly is [[x, y], ...] in 0-1 frame coordinates."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


def in_mask(box, mask):
    """A cow belongs to a camera when its box centre lies in the camera's mask.

    Cameras that partly overlap get masks that do not: every patch of floor
    is drawn into exactly one camera's mask, so one cow is counted once. An
    empty mask means the whole frame."""
    if not mask:
        return True
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    polys = mask if isinstance(mask[0][0], (list, tuple)) else [mask]
    return any(in_polygon(cx, cy, p) for p in polys)


def _polys(mask):
    if not mask:
        return []
    return mask if isinstance(mask[0][0], (list, tuple)) else [mask]


def big_enough(box, w, h, min_area=0.0, min_side_px=0):
    """A box (0-1) large enough to work on: area as a share of the frame, and its
    short side in pixels of a w x h frame (what the crop will have to go on)."""
    bw, bh = box[2] - box[0], box[3] - box[1]
    return bw * bh >= min_area and min(bw * w, bh * h) >= min_side_px


def zone_min_area(cam):
    """The size cut as a share of the frame: min_box_pct (percent) or the older min_box_area."""
    pct = cam.get("min_box_pct") or 0.0
    return pct / 100.0 if pct else (cam.get("min_box_area") or 0.0)


def in_zone(box, cam, w, h, tracking=False):
    """The camera's working zone: its mask (box centre), outside its exclude
    polygons (box centre), and big enough. A cow outside it is not tried at all.

    tracking: the zone it tracks in (mct.py) - its `tracking_mask`, which may reach into the
    neighbours' floor, so a cow is followed across the overlap; what it counts stays in_mask."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    if any(in_polygon(cx, cy, p) for p in _polys(cam.get("exclude"))):
        return False
    mask = (cam.get("tracking_mask") or cam.get("mask")) if tracking else cam.get("mask")
    return in_mask(box, mask) and big_enough(box, w, h, zone_min_area(cam),
                                                          cam.get("min_box_side_px", 0))


def homography(src, dst):
    """3x3 H with dst ~ H @ src from >= 4 point pairs (DLT)."""
    import numpy as np
    src, dst = np.asarray(src, float), np.asarray(dst, float)

    def norm(p):                       # Hartley: centred, mean distance sqrt(2) - many points, cm and 0-1 alike
        c = p.mean(0)
        s = np.sqrt(2) / max(np.mean(np.hypot(*(p - c).T)), 1e-12)
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    Ts, Td = norm(src), norm(dst)
    a = np.c_[src, np.ones(len(src))] @ Ts.T
    b = np.c_[dst, np.ones(len(dst))] @ Td.T
    x, y, u, v = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
    z, o = np.zeros(len(x)), np.ones(len(x))
    A = np.r_[np.c_[-x, -y, -o, z, z, z, u * x, u * y, u], np.c_[z, z, z, -x, -y, -o, v * x, v * y, v]]
    Hn = np.linalg.eigh(A.T @ A)[1][:, 0].reshape(3, 3)           # the null vector; 9 x 9 whatever the points
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def floor_mapper(cam, mct):
    """A camera's box -> where the cow is on the floor, or None for a camera without calibration.

    proj_mat (3x4, world -> pixels of a proj_size [w, h] image, e.g. MmCows'): the box centre is taken
    back to the plane at the cow's body height - body_height_lying / _standing, mixed by p(lying) -
    since a lying cow's centre is much lower than a standing one's. floor_points [[u, v, X, Y], ...]
    (>= 4, u v in 0-1 of the frame, X Y measured on the floor): a floor homography, applied to the
    box's bottom centre (where a cow touches the floor, as seen from above-and-aside) - or, with
    floor_at = "centre", to the box's centre (herd.py crosscam: two cameras facing each other see a cow's
    two sides, whose bottoms lie apart; their centres agree better).
    A proj_mat with `distortion` (herd.py's corner-camera fit) maps onto the straightened frame: the box centre
    is straightened first (undistort, the frame's `aspect`), as floor_points' are.
    proj_mat only: f(box, p_lying, edge="top", heights=(lying, standing)) takes the box's top edge (the back's
    line, seen when her lower part is hidden or cut) back to the plane at those heights instead (mct link_points)."""
    import numpy as np
    if cam.get("proj_mat"):
        P = np.asarray(cam["proj_mat"], float).reshape(3, 4)
        w, h = cam.get("proj_size") or (1.0, 1.0)
        lo, hi = mct["body_height_lying"], mct["body_height_standing"]
        k, ar = cam.get("distortion") or 0.0, cam.get("aspect") or 16 / 9
        und = (lambda u, v: undistort(u, v, k, ar)) if k else (lambda u, v: (u, v))

        def f(box, p_lying=0.5, edge="centre", heights=None):
            zl, zs = heights or (lo, hi)
            z = p_lying * zl + (1 - p_lying) * zs
            H = np.stack([P[:, 0], P[:, 1], P[:, 2] * z + P[:, 3]], 1)
            u, v = und((box[0] + box[2]) / 2, box[1] if edge == "top" else (box[1] + box[3]) / 2)
            q = np.linalg.solve(H, [u * w, v * h, 1.0])
            return (float(q[0] / q[2]), float(q[1] / q[2]))
        return f
    pts = cam.get("floor_points")
    if pts and len(pts) >= 4:
        k, ar = cam.get("distortion") or 0.0, cam.get("aspect") or 16 / 9      # herd.py autocalib writes both
        und = (lambda u, v: undistort(u, v, k, ar)) if k else (lambda u, v: (u, v))
        Hinv = homography([und(u, v) for u, v, _, _ in pts], [(x, y) for _, _, x, y in pts])
        at = 1.0 if cam.get("floor_at", "bottom") == "bottom" else 0.5      # how far down the box

        def g(box, p_lying=0.5, edge=None, heights=None):        # one floor plane: no heights, no edges
            q = Hinv @ np.array([*und((box[0] + box[2]) / 2, box[1] + at * (box[3] - box[1])), 1.0])
            return (float(q[0] / q[2]), float(q[1] / q[2]))
        return g
    return None


LEVELS = ("low", "high")


class PriorityZones:
    """[[priority_zones]]: polygons of the floor (the plan's units) with a level per camera, "low" or "high" (a camera
    not named: none). level(cam, xy) -> "low" / "high" / None where a cow stands at xy - "low" when any zone there
    puts the camera low, else "high" when any puts it high. box_level(cam, box, p_lying) takes the box to the floor
    with the camera's floor_mapper (None for a camera without one, or off every zone)."""

    def __init__(self, cfg):
        self.zones = []
        for z in cfg.get("priority_zones") or []:
            poly = [(float(p[0]), float(p[1])) for p in z.get("floor") or []]
            cams = {str(c): str(v) for c, v in (z.get("cameras") or {}).items() if v in LEVELS}
            if len(poly) >= 3 and cams:
                self.zones.append((str(z.get("name") or ""), poly, cams))
        self.mappers = {}
        if self.zones:
            self.mappers = {c["id"]: floor_mapper(c, cfg["mct"]) for c in cfg.get("cameras", [])}

    def __bool__(self):
        return bool(self.zones)

    def level(self, cam, xy):
        if xy is None:
            return None
        got = {cams[cam] for _, poly, cams in self.zones if cam in cams and _inside(xy[0], xy[1], poly)}
        return "low" if "low" in got else "high" if "high" in got else None

    def box_level(self, cam, box, p_lying=0.5):
        f = self.mappers.get(cam)
        if f is None:
            return None
        try:
            return self.level(cam, f(box, 0.5 if p_lying is None else p_lying))
        except (ValueError, ZeroDivisionError, ArithmeticError):     # a box the plane cannot take to the floor
            return None


def _inside(x, y, poly):
    """(x, y) inside the polygon [(x, y), ...] (even-odd)."""
    ins, j = False, len(poly) - 1
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[j]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            ins = not ins
        j = i
    return ins


def undistort(u, v, k, aspect=16 / 9):
    """A point of a frame (0-1) as a lens without barrel distortion would show it: the one-parameter
    division model about the centre, r normalised to 1 at the corners (k < 0 straightens a wide lens's
    barrel). Works on numbers and on numpy arrays."""
    x, y = (u - 0.5) * aspect, v - 0.5
    s = 1.0 / (1.0 + k * (x * x + y * y) / (0.25 * aspect * aspect + 0.25))
    return 0.5 + x * s / aspect, 0.5 + y * s


_BLANK_CACHE = {}


def blank_excluded(img, exclude, fill=114):
    """The frame with the exclude polygons greyed out, for the detector only: a
    far cow it never sees is never a box, a track or a NaN. Crops are still cut
    from the untouched frame."""
    polys = _polys(exclude)
    if not polys:
        return img
    import numpy as np
    h, w = img.shape[:2]
    key = (h, w, json.dumps(polys))
    m = _BLANK_CACHE.get(key)
    if m is None:
        from PIL import Image, ImageDraw
        pil = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(pil)
        for p in polys:
            d.polygon([(x * w, y * h) for x, y in p], fill=1)
        m = _BLANK_CACHE[key] = np.asarray(pil, bool)
    out = img.copy()
    out[m] = fill
    return out


def interpolate_box(keys, t):
    """Box at time t from {time: box} keyframes: linear between, held outside."""
    times = sorted(keys)
    if t <= times[0]:
        return list(keys[times[0]])
    if t >= times[-1]:
        return list(keys[times[-1]])
    for a, b in zip(times, times[1:]):
        if a <= t <= b:
            w = (t - a) / (b - a) if b > a else 0.0
            return [ka + w * (kb - ka) for ka, kb in zip(keys[a], keys[b])]
    return list(keys[times[-1]])


def square_crop_box(box, w, h, margin=0.1):
    """Pixel box around a 0-1 box, grown by margin and made square (the encoder
    takes squares; squashing a lying cow into one would change its shape)."""
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    side = max(side, 8.0)
    return (int(math.floor(cx - side / 2)), int(math.floor(cy - side / 2)),
            int(math.ceil(cx + side / 2)), int(math.ceil(cy + side / 2)))


def crop(image_rgb, box, size, margin=0.1):
    """numpy HxWx3 frame -> size x size crop of the box (padded with grey at edges)."""
    import numpy as np
    from PIL import Image
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = square_crop_box(box, w, h, margin)
    out = np.full((y2 - y1, x2 - x1, 3), 114, dtype=np.uint8)
    sx1, sy1, sx2, sy2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if sx2 > sx1 and sy2 > sy1:
        out[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = image_rgb[sy1:sy2, sx1:sx2]
    return np.asarray(Image.fromarray(out).resize((size, size), Image.BILINEAR))


# --------------------------------------------------------------------- io

VIDEO_EXT = (".mp4", ".mkv", ".avi", ".mov", ".ts", ".h264", ".h265", ".dav")
_STAMP = re.compile(r"(20\d{2})[-_.]?(\d{2})[-_.]?(\d{2})[T _-]?(\d{2})[-_.:h]?(\d{2})[-_.:m]?(\d{2})")


def recording_start(path, tz_hours):
    """The local time in a recording's name (2026-10-20_06-00-00, 20261020T060000, ...) -> unix time, or None."""
    import datetime as dt
    m = _STAMP.search(os.path.basename(path)) or _STAMP.search(path)
    if not m:
        return None
    try:
        t = dt.datetime(*map(int, m.groups()), tzinfo=dt.timezone(dt.timedelta(hours=tz_hours)))
    except ValueError:
        return None
    return t.timestamp()


def recordings(folder, cam_ids, tz_hours):
    """Video files under folder -> ([(camera id, path, start unix time)], [files not understood]): the
    camera is the config id standing alone in the file's path (cam1 in cam1_2026-10-20_06-00-00.mp4 or
    cam1/06-00.mp4, not in cam10), the start the local time in its name."""
    found, bad = [], []
    ids = sorted(cam_ids, key=len, reverse=True)
    for d, _, fs in os.walk(folder):
        for f in sorted(fs):
            if not f.lower().endswith(VIDEO_EXT):
                continue
            path = os.path.join(d, f)
            rel = os.path.relpath(path, folder)
            cam = next((c for c in ids if re.search(rf"(?<![A-Za-z0-9]){re.escape(c)}(?![A-Za-z0-9])", rel)), None)
            ts = recording_start(rel, tz_hours)
            if cam is None or ts is None:
                bad.append(path)
            else:
                found.append((cam, path, ts))
    return sorted(found, key=lambda x: (x[2], x[0])), bad


def sessions(recs, gap_s=300):
    """Recordings -> groups played together: each camera once, starts within gap_s of the group's first."""
    groups = []
    for cam, path, ts in recs:
        g = groups[-1] if groups else None
        if g is None or ts - g[0][2] > gap_s or any(c == cam for c, _, _ in g):
            groups.append([])
        groups[-1].append((cam, path, ts))
    return groups


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".part", "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
    os.replace(path + ".part", path)


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
