"""Who-was-where-when in identification: cows seen at the same moment are different cows."""
import _paths  # noqa: F401
import collections
import copy
import itertools
import json
import os
import tempfile

import numpy as np

from common import DEFAULTS


def _cfg(**identity):
    cfg = copy.deepcopy(DEFAULTS)
    cfg["identity"].update(identity)
    return cfg


def _unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def _gallery(d, cows, **identity):
    import gallery as g
    gal = g.Gallery(d, _cfg(**identity))
    for cid, v in cows.items():
        gal.cows[cid] = {"prototypes": _unit(v)[None], "created": 0.0, "last_seen": 0.0}
    return gal


def _near(v, rng, noise=0.05):
    return _unit(np.asarray(v, np.float32) + rng.normal(0, noise, len(v)))


def test_match_batch_gives_no_cow_twice():
    rng = np.random.default_rng(0)
    a, b = np.eye(16)[0], np.eye(16)[0] * 0.8 + np.eye(16)[1] * 0.6
    with tempfile.TemporaryDirectory() as d:
        gal = _gallery(d, {"A": a, "B": b})
        items = [{"fingerprint": _near(a, rng, 0.01)}, {"fingerprint": _near(a, rng, 0.2)}]
        ds = gal.match_batch(items)
        cows = [x["cow"] for x in ds if x["cow"]]
        assert len(cows) == len(set(cows))                         # never one cow for two bursts at once
        assert ds[0]["cow"] == "A"
        assert gal.match(items[1]["fingerprint"], exclude={"A"})["cow"] in (None, "B")


def test_claims_hold_a_cow_against_a_track_seen_at_the_same_time():
    import pipeline
    from store import Store
    a, b = np.eye(16)[0], np.eye(16)[2]
    with tempfile.TemporaryDirectory() as d:
        store = Store(os.path.join(d, "s.sqlite"))
        cfg = _cfg()
        cfg["identity"]["claim_s"] = 120.0                                 # off by default
        shared = pipeline.SharedGallery(_gallery(d, {"A": a, "B": b}), store, cfg, 1000.0)
        out = lambda v: {"fingerprint": v, "quality_max": 0.5, "quality_mean": 0.5}
        d1 = shared.decide(out(_unit(a)), 0.05, 1000.0, "cam1-1")
        assert d1["state"] == "confirmed" and d1["cow"] == "A"
        shared.together(["cam1-1", "cam1-2"], 1001.0)               # both tracks in one frame: two cows
        # a less sure burst of the other track: A is held, so not A
        d2 = shared.decide(out(_unit(a * 0.9 + b * 0.25)), 0.05, 1010.0, "cam1-2")
        assert d2["cow"] != "A"
        # a track never seen with cam1-1 may still be A (it may be the same cow, later, elsewhere)
        d3 = shared.decide(out(_unit(a)), 0.05, 1020.0, "cam2-7")
        assert d3["cow"] == "A"
        assert store.query("SELECT COUNT(*) FROM events WHERE kind='claim-kept'")[0][0] >= 1


def test_enroll_never_merges_cows_seen_together():
    rng = np.random.default_rng(1)
    x = _unit(rng.normal(size=32))
    y = _unit(x + 0.55 * _unit(rng.normal(size=32)))               # a look-alike, cos ~0.85
    with tempfile.TemporaryDirectory() as d:
        gal = _gallery(d, {}, new_cow_min_bursts=4)
        for k in range(6):
            gal.pool.append({"ts": k, "track": "t-x1", "fp": _near(x, rng, 0.02)})
            gal.pool.append({"ts": 100 + k, "track": "t-x2", "fp": _near(x, rng, 0.02)})
            gal.pool.append({"ts": k, "track": "t-y", "fp": _near(y, rng, 0.02)})
        made = gal.enroll(200.0, cannot_link={("t-x1", "t-y")})
        assert len(made) == 2                                      # x's two tracks one cow, y another
        sizes = sorted(len(gal.history[c]) for c in made)
        assert sizes == [6, 12]


def test_enroll_makes_one_cow_of_tracks_joined_across_cameras():
    """A cow's head on one camera and her tail on another look nothing alike: by look two cows, but the two
    cameras' tracks joined by where she stood are one cow - unless one camera saw both tracks at once."""
    rng = np.random.default_rng(3)
    head, tail, other = (_unit(rng.normal(size=32)) for _ in range(3))
    with tempfile.TemporaryDirectory() as d:
        def pool(gal):
            for k in range(6):
                gal.pool.append({"ts": k, "track": "cam1-a", "fp": _near(head, rng, 0.02)})
                gal.pool.append({"ts": k, "track": "cam3-b", "fp": _near(tail, rng, 0.02)})
                gal.pool.append({"ts": k, "track": "cam1-c", "fp": _near(other, rng, 0.02)})
        gal = _gallery(d, {}, new_cow_min_bursts=4)
        pool(gal)
        assert len(gal.enroll(100.0)) == 3                                     # by look alone: three cows
        gal = _gallery(os.path.join(d, "2"), {}, new_cow_min_bursts=4, max_cows=2)
        pool(gal)
        made = gal.enroll(100.0, together=[("cam3-b", "cam1-a")])
        assert len(made) == 2 and sorted(len(gal.history[c]) for c in made) == [6, 12]   # head and tail one cow
        # a join of two tracks one camera saw at once is not taken: two cows
        gal = _gallery(os.path.join(d, "3"), {}, new_cow_min_bursts=4)
        pool(gal)
        made = gal.enroll(100.0, cannot_link={("cam1-a", "cam1-c")},
                          together=[("cam1-a", "cam3-b"), ("cam1-c", "cam3-b")])
        assert sorted(len(gal.history[c]) for c in made) == [6, 12]


def test_gallery_named_from_your_labels():
    """--seed-labels: the tracks your boxes fall on name the gallery - each of your ids a cow of all her tracks'
    bursts (head on one camera, tail on another), only bursts up to your last frame; the others stay in the pool."""
    import trial
    from store import Store
    rng = np.random.default_rng(4)
    head, tail, other = (_unit(rng.normal(size=32)) for _ in range(3))
    with tempfile.TemporaryDirectory() as d:
        st = Store(os.path.join(d, "s.sqlite"))
        st.seconds([("cam1", "a", float(t), 0.1, 0.4, 0.3, 0.6, "standing", "none", 0.1) for t in range(100, 200)] +
                   [("cam3", "b", float(t), 0.5, 0.4, 0.7, 0.6, "standing", "none", 0.1) for t in range(100, 200)] +
                   [("cam1", "c", float(t), 0.6, 0.1, 0.8, 0.3, "standing", "none", 0.1) for t in range(100, 200)])
        boxes = os.path.join(d, "boxes")
        os.makedirs(boxes)
        frames = [{"file": f"{c}/{t}.jpg", "cam": c, "ts": float(t)} for c in ("cam1", "cam3") for t in (110, 120, 130)]
        json.dump({"frames": frames}, open(os.path.join(boxes, "frames.json"), "w"))
        lab = {"cam1": [[0.1, 0.4, 0.3, 0.6, "7"]], "cam3": [[0.5, 0.4, 0.7, 0.6, "7"]]}
        lp = os.path.join(d, "labels.json")
        json.dump({"frames": {f["file"]: {"status": "done", "boxes": lab[f["cam"]]} for f in frames}}, open(lp, "w"))
        cfg = _cfg()
        cfg["cameras"] = [{"id": "cam1"}, {"id": "cam3"}]
        named, until = trial.tracks_of_labels(st, cfg, boxes, lp)
        assert named == {"a": "7", "b": "7"} and until == 130.0
        gal = _gallery(d, {}, new_cow_min_bursts=4)
        for k in range(10):
            gal.pool.append({"ts": 100.0 + 10 * k, "track": "a", "fp": _near(head, rng, 0.02)})
            gal.pool.append({"ts": 100.0 + 10 * k, "track": "b", "fp": _near(tail, rng, 0.02)})
            gal.pool.append({"ts": 100.0 + 10 * k, "track": "c", "fp": _near(other, rng, 0.02)})
        assert gal.enroll_named(300.0, named, until) == ["7"]
        assert len(gal.history["7"]) == 8                                      # 4 bursts each up to 130 s
        assert gal.match(_near(tail, rng, 0.02), 0.5, 0.5, 0.05)["cow"] in ("7", None)
        assert sorted({p["track"] for p in gal.pool}) == ["a", "b", "c"]       # after 130 s, and c, wait


def test_enroll_holds_back_when_the_herd_is_full():
    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as d:
        gal = _gallery(d, {"A": np.eye(8)[0]}, new_cow_min_bursts=3, max_cows=1)
        for k in range(5):
            gal.pool.append({"ts": k, "track": "t1", "fp": _near(np.eye(8)[3], rng, 0.02)})
        assert gal.enroll(10.0) == [] and gal.held_back == 1 and len(gal.pool) == 5


def test_report_follows_cow_aliases():
    import report
    from store import Store
    with tempfile.TemporaryDirectory() as d:
        store = Store(os.path.join(d, "s.sqlite"))
        for k, cow in enumerate(["new-1", "new-1", "A"]):
            store.burst(("cam1", "trk", 100.0 + k, "confirmed", cow, 0.9, 0.2, 0.9, 0.1, "lying", "none",
                         None, 0.5, 100))
        assert report.track_map(store) == {"trk": "new-1"}
        store.alias_cow("new-1", "A", 200.0)
        assert report.track_map(store) == {"trk": "A"}
        store.unalias_cow("new-1")
        assert report.track_map(store) == {"trk": "new-1"}


# ------------------------------------------------------------------ stage B: one track across cameras

def _mct_cfg(cams, **mct):
    cfg = _cfg()
    cfg["cameras"] = [dict({"id": c, "mask": []}, **extra) for c, extra in cams]
    cfg["mct"].update(mct)
    return cfg


def _box(cx, cy=0.5, s=0.1):
    return [cx - s, cy - s, cx + s, cy + s]


def test_overlap_hands_a_cow_on_and_keeps_two_apart():
    import mct
    rng = np.random.default_rng(3)
    A, B = _unit(rng.normal(size=64)), _unit(rng.normal(size=64))
    gt = mct.GlobalTracker(_mct_cfg([("cam1", {}), ("cam2", {})], neighbours=[["cam1", "cam2"]]))
    g = None
    for k in range(5):                                       # A walks right in cam1
        g1 = gt.update("cam1", float(k), [{"box": _box(0.5 + 0.08 * k), "emb": _near(A, rng)}])[0]
        assert g is None or g1 == g
        g = g1
    # the overlap: cam2 sees her at its left edge while cam1 still has her, and B beside her
    out = gt.update("cam2", 4.0, [{"box": _box(0.12), "emb": _near(A, rng)}, {"box": _box(0.5), "emb": _near(B, rng)}])
    assert out[0] == g and out[1] != g
    for k in range(5, 8):                                    # cam1 has lost her; cam2 follows by IoU
        out = gt.update("cam2", float(k), [{"box": _box(0.12 + 0.05 * (k - 4)), "emb": _near(A, rng)}])
        assert out[0] == g
    assert gt.stats["overlap"] == 1


def test_handover_refuses_a_look_alike_pair():
    import mct
    rng = np.random.default_rng(4)
    A = _unit(rng.normal(size=64))
    A2 = _unit(A + 0.02 * rng.normal(size=64))             # two cows the frame id cannot tell apart
    gt = mct.GlobalTracker(_mct_cfg([("cam1", {}), ("cam2", {})], neighbours=[["cam1", "cam2"]]))
    ga, gb = gt.update("cam1", 0.0, [{"box": _box(0.8, 0.3), "emb": A}, {"box": _box(0.8, 0.7), "emb": A2}])
    out = gt.update("cam2", 1.0, [{"box": _box(0.1, 0.5), "emb": _near(A, rng, 0.01)}])
    assert out[0] not in (ga, gb) and gt.stats["overlap_ambiguous"] == 1


def test_portal_bridges_a_blind_passage_in_its_time_window():
    import mct
    rng = np.random.default_rng(5)
    A = _unit(rng.normal(size=64))
    cfg = _mct_cfg([("cam1", {}), ("cam3", {})],
                   portals=[{"from": "cam1", "to": "cam3", "min_s": 5, "max_s": 30, "exit": [[0.7, 0], [1, 0], [1, 1], [0.7, 1]]}])
    gt = mct.GlobalTracker(cfg)
    g = gt.update("cam1", 0.0, [{"box": _box(0.85), "emb": A}])[0]
    assert gt.update("cam3", 2.0, [{"box": _box(0.2), "emb": _near(A, rng)}])[0] != g      # too soon
    gt2 = mct.GlobalTracker(cfg)
    g = gt2.update("cam1", 0.0, [{"box": _box(0.85), "emb": A}])[0]
    assert gt2.update("cam3", 12.0, [{"box": _box(0.2), "emb": _near(A, rng)}])[0] == g
    gt3 = mct.GlobalTracker(cfg)
    g = gt3.update("cam1", 0.0, [{"box": _box(0.85), "emb": A}])[0]
    assert gt3.update("cam3", 45.0, [{"box": _box(0.2), "emb": _near(A, rng)}])[0] != g    # too late


def test_reacquire_after_a_short_hide():
    import mct
    rng = np.random.default_rng(6)
    A = _unit(rng.normal(size=64))
    gt = mct.GlobalTracker(_mct_cfg([("cam1", {})]))
    g = gt.update("cam1", 0.0, [{"box": _box(0.5), "emb": A}])[0]
    gt.update("cam1", 1.0, [])
    # back 7 s later (past max_age_s), a little further on: the same cow by her frame id
    assert gt.update("cam1", 8.0, [{"box": _box(0.58), "emb": _near(A, rng, 0.02)}])[0] == g
    assert gt.stats["reacquired"] == 1


def test_disjoint_cameras_add_cannot_link():
    import mct
    rng = np.random.default_rng(7)
    got = []
    gt = mct.GlobalTracker(_mct_cfg([("cam1", {}), ("cam4", {})], disjoint=[["cam1", "cam4"]]),
                           apart=lambda pairs, ts: got.extend(pairs))
    a = gt.update("cam1", 10.0, [{"box": _box(0.5), "emb": _unit(rng.normal(size=8))}])[0]
    b = gt.update("cam4", 10.2, [{"box": _box(0.5), "emb": _unit(rng.normal(size=8))}])[0]
    assert (b, a) in got or (a, b) in got


class _FakeModels:
    """What Camera._second_global asks of the models: crops, encoder and frame heads, ids set by the test."""
    crop_size, margin = 16, 0.1

    def __init__(self):
        self.ids = {}

    def detect(self, img, **kw):
        return self.boxes

    def encode(self, crops, **kw):
        return None

    def frame_heads(self, feats, boxes, with_id=False, **kw):
        n = len(boxes)
        pp, pa = np.tile([0.9, 0.1], (n, 1)), np.tile([0.1, 0.1, 0.8], (n, 1))
        return pp, pa, [self.ids[round((b[0] + b[2]) / 2, 2)] for b in boxes]


def test_overlap_counts_every_second_once():
    """Two cameras over one floor, each owning a half (mask) and tracking all of it (tracking_mask):
    one cow walking across is one track and one row a second, whichever camera owns her."""
    import mct
    import pipeline
    from store import Store
    rng = np.random.default_rng(8)
    A = _unit(rng.normal(size=64))
    left, right = [[0, 0], [0.5, 0], [0.5, 1], [0, 1]], [[0.5, 0], [1, 0], [1, 1], [0.5, 1]]
    whole = [[0, 0], [1, 0], [1, 1], [0, 1]]
    # both cameras see the same floor in the same frame coordinates (the simplest overlap)
    cams = [("cam1", {"mask": left, "tracking_mask": whole}), ("cam2", {"mask": right, "tracking_mask": whole})]
    cfg = _mct_cfg(cams, enabled=True, neighbours=[["cam1", "cam2"]])
    cfg["cameras"] = [dict(c, min_box_pct=0.0, min_box_side_px=0) for c in cfg["cameras"]]
    with tempfile.TemporaryDirectory() as d:
        store = Store(os.path.join(d, "s.sqlite"))
        shared = pipeline.SharedGallery(_gallery(d, {}), store, cfg, 0.0)
        models = _FakeModels()
        glob = mct.GlobalTracker(cfg, store, shared.separate)
        cams_ = [pipeline.Camera(c, i, 2, cfg, models, shared, store, 0.0) for i, c in enumerate(cfg["cameras"])]
        for c in cams_:
            c.glob = glob
        img = np.zeros((64, 64, 3), np.uint8)
        for k in range(10):
            cx = round(0.15 + 0.08 * k, 2)
            models.boxes = [_box(cx)]
            models.ids = {cx: _near(A, rng, 0.03)}
            for c in cams_:
                c.second(float(k), img)
        rows = store.query("SELECT cam, track, ts FROM seconds ORDER BY ts")
        assert [r[2] for r in rows] == [float(k) for k in range(10)]            # one row a second
        assert len({r[1] for r in rows}) == 1                                   # one track
        assert {r[0] for r in rows} == {"cam1", "cam2"}                          # owned by each in turn


def test_a_box_the_tracker_found_unsure_is_no_cow_this_second():
    """[tracker] inside_low with no low box from the detector: the piece the tracker leaves without a track is
    left out of the second (it crashed CoSeen: a None among the tracks)."""
    import mct
    import pipeline
    from store import Store
    rng = np.random.default_rng(4)
    cfg = _mct_cfg([("cam1", {})], enabled=True)
    cfg["cameras"] = [dict(c, min_box_pct=0.0, min_box_side_px=0) for c in cfg["cameras"]]
    cfg["tracker"]["inside_low"] = 0.8
    with tempfile.TemporaryDirectory() as d:
        store = Store(os.path.join(d, "s.sqlite"))
        shared = pipeline.SharedGallery(_gallery(d, {}), store, cfg, 0.0)
        models = _FakeModels()
        cam = pipeline.Camera(cfg["cameras"][0], 0, 1, cfg, models, shared, store, 0.0)
        cam.glob = mct.GlobalTracker(cfg, store, shared.separate)
        img = np.zeros((64, 64, 3), np.uint8)
        cow, other, piece = _box(0.3, s=0.15), _box(0.75), [0.25, 0.4, 0.35, 0.5]     # piece: inside cow
        models.ids = {0.3: _unit(rng.normal(size=8)), 0.75: _unit(rng.normal(size=8))}
        for k in range(3):
            models.boxes = [cow, other, piece]
            cam.second(float(k), img)
        rows = store.query("SELECT track, x1 FROM seconds")
        assert len(rows) == 6 and len({r[0] for r in rows}) == 2                 # the two cows, every second


def test_frame_id_training_points_frames_at_their_burst():
    import json as js
    import model as mdl
    import train
    rng = np.random.default_rng(9)
    dim, T = 24, 30
    with tempfile.TemporaryDirectory() as d:
        feat, run = os.path.join(d, "features"), os.path.join(d, "run")
        tr = os.path.join(feat, "train")
        os.makedirs(tr), os.makedirs(run)
        js.dump({"dim": dim, "encoder": "x", "grid": 2, "crop": 224, "margin": 0.1}, open(os.path.join(tr, "meta.json"), "w"))
        rows = []
        for clip in range(10):
            cows = rng.normal(size=(4, dim)) * 2
            bf = np.stack([c + rng.normal(size=(T, dim)) * 0.7 for c in cows]).astype(np.float16)
            bt = np.tile(np.arange(T, dtype=np.float32) / 25, (4, 1))
            np.savez(os.path.join(tr, f"{clip}.npz"), burst_feats=bf, burst_times=bt, key_feats=np.zeros((0, dim), np.float16))
            rows += [{"kind": "burst", "clip": str(clip), "i": i, "posture": 0, "activity": 2, "rumination": 0,
                      "area": 0.05, "uids": []} for i in range(4)]
            rows.append({"kind": "clip_done", "clip": str(clip)})
        with open(os.path.join(tr, "index.jsonl"), "w") as fh:
            fh.writelines(js.dumps(r) + "\n" for r in rows)
        import torch
        torch.manual_seed(0)
        m = mdl.HerdModel(dim, d=32, layers=1, heads=2)
        m.save(os.path.join(run, "model.pt"), {"crop_s": 0.5, "epoch": 1, "features": {"dim": dim},
                                                 "dev_clips": ["0", "1"], "rum_threshold": 0.5})
        train.main(["frame-id", "--features", feat, "--out", run, "--epochs", "8", "--P", "8", "--seed", "0"])
        ev = js.load(open(os.path.join(run, "eval_frame_id.json")))
        assert ev["frame_to_burst_top1_clip"] >= 0.8, ev
        m2, ck = mdl.HerdModel.load(os.path.join(run, "model.pt"))
        assert m2.frame_id and ck["dev_clips"] == ["0", "1"] and "frame_id" in ck
        assert os.path.exists(os.path.join(run, "model.pre_frame_id.pt"))
        old, _ = mdl.HerdModel.load(os.path.join(run, "model.pre_frame_id.pt"))
        assert not old.frame_id


def test_mct_eval_scores_one_track_across_cameras():
    """Four cows under two cameras (the second sees the pen mirrored), labelled every 15 s: the per-camera
    IoU tracker cannot join the cameras, mct must; cows hidden for a few seconds come back by frame id."""
    import json as js
    import mct_eval
    rng = np.random.default_rng(10)
    cows = {c: _unit(rng.normal(size=32)) for c in (1, 2, 3, 4)}
    with tempfile.TemporaryDirectory() as d:
        js.dump({"cams": ["cam_1", "cam_2"], "start_ts": 0, "end_ts": 300, "step": 1}, open(os.path.join(d, "meta.json"), "w"))
        os.makedirs(os.path.join(d, "emb"))
        for cam in ("cam_1", "cam_2"):
            os.makedirs(os.path.join(d, "labels", cam))
            T, N, B, F = [], [], [], []
            for ts in range(300):
                rows = []
                for c, v in cows.items():
                    x = 0.15 + 0.2 * (c - 1) + 0.03 * np.sin(ts / 40 + c)
                    y = 0.5 + 0.2 * np.cos(ts / 50 + c)
                    if cam == "cam_2":
                        x = 1 - x
                    box = [x - 0.06, y - 0.08, x + 0.06, y + 0.08]
                    rows.append((c, box))
                    hidden = cam == "cam_1" and c == 2 and 100 <= ts < 107
                    if not hidden:
                        B.append(box), F.append(_near(v, rng, 0.05))
                T.append(ts), N.append(sum(1 for c, _ in rows if not (cam == "cam_1" and c == 2 and 100 <= ts < 107)))
                if ts % 15 == 0:
                    with open(os.path.join(d, "labels", cam, f"{1690304400 + ts}_12-00-00.txt"), "w") as fh:
                        for c, b in rows:
                            fh.write(f"{c} {(b[0] + b[2]) / 2} {(b[1] + b[3]) / 2} {b[2] - b[0]} {b[3] - b[1]}\n")
            np.savez(os.path.join(d, "emb", f"{cam}.npz"), ts=np.array(T) + 1690304400, n=np.array(N),
                     boxes=np.array(B, np.float32), cls=np.array(F, np.float16), fid=np.array(F, np.float16))
        mct_eval.main(["score", "--data", d, "--min-bursts", "3", "--appearance", "--sweep", "0.6",
                       "--enroll", "fid/mct"])
        r = js.load(open(os.path.join(d, "mct_eval.json")))
        assert r["iou"]["cross_cam_same_track"] == 0.0 and r["iou"]["idf1_global"] < 0.7
        m = r["fid/mct"]
        assert m["cross_cam_same_track"] > 0.95 and m["idf1_global"] > 0.95, m
        assert m["false_merges"] == 0 and m["false_cannot_link"] == 0
        assert r["fid/cam"]["tracks_per_cow"] < r["iou"]["tracks_per_cow"]      # the hidden cow comes back
        e = m["enroll"]["with_cannot_link@0.55"]
        assert e["cows_made"] == 4 and e["purity"] == 1.0


def test_frame_fingerprint_without_a_head_is_the_burst_of_one_frame():
    import torch
    import model as mdl
    torch.manual_seed(0)
    m = mdl.HerdModel(24, d=32, layers=1, heads=2).eval()
    x = torch.randn(5, 24)
    with torch.no_grad():
        z = m.frame_fingerprint(x)
        ref = m.temporal(x[2:3].unsqueeze(1), torch.zeros(1, 1), torch.ones(1, 1, dtype=torch.bool))["fingerprint"]
    assert z.shape == (5, mdl.ID_DIM) and torch.allclose(z.norm(dim=-1), torch.ones(5), atol=1e-5)
    assert torch.allclose(z[2], ref[0], atol=1e-5)


def _write_proj(d, cam, P):
    os.makedirs(os.path.join(d, "proj_mat"), exist_ok=True)
    with open(os.path.join(d, "proj_mat", f"proj_mat_cam{cam[-1]}.xml"), "w") as fh:
        fh.write("<opencv_storage><projection_matrix><rows>3</rows><cols>4</cols><dt>d</dt><data>"
                 + " ".join(map(str, np.ravel(P))) + "</data></projection_matrix></opencv_storage>")


def test_geo_hands_cows_over_by_place_alone():
    """Two cameras from opposite sides, frame ids that say nothing (random): passed on by where the cows
    lie on the floor (the projection matrices, body height from p(lying)) - and drawn by show."""
    import json as js
    import mct_eval
    rng = np.random.default_rng(11)
    W, H = mct_eval.PROJ_SIZE
    # world cm -> pixels of a 4480x2800 frame; the second camera sees the pen mirrored
    P = {"cam_1": np.array([[3.0, 0.0, -1.0, 500.0], [0.0, 2.0, -2.0, 800.0], [0, 0, 0, 1.0]]),
         "cam_2": np.array([[-3.0, 0.0, -1.0, 3900.0], [0.0, -2.0, -2.0, 2200.0], [0, 0, 0, 1.0]])}
    cows = {c: (150.0 + 250 * c, 100.0 + 120 * (c % 3)) for c in range(1, 5)}
    with tempfile.TemporaryDirectory() as d:
        js.dump({"cams": ["cam_1", "cam_2"], "start_ts": 1690304400, "end_ts": 1690304400 + 120, "step": 1},
                open(os.path.join(d, "meta.json"), "w"))
        os.makedirs(os.path.join(d, "emb"))
        for cam in P:
            _write_proj(d, cam, P[cam])
            os.makedirs(os.path.join(d, "labels", cam))
            T, N, B, F, L = [], [], [], [], []
            for k in range(120):
                ts = 1690304400 + k
                rows = []
                for c, (x, y) in cows.items():
                    u, v, w = P[cam] @ [x + 0.3 * k, y, 55.0, 1.0]            # lying: centre 55 cm up
                    cx, cy = u / w / W, v / w / H
                    rows.append((c, [cx - 0.03, cy - 0.04, cx + 0.03, cy + 0.04]))
                for c, b in rows:
                    B.append(b), F.append(_unit(rng.normal(size=16))), L.append(1.0)
                T.append(ts), N.append(len(rows))
                if k % 15 == 0:
                    with open(os.path.join(d, "labels", cam, f"{ts}_12-00-00.txt"), "w") as fh:
                        fh.writelines(f"{c} {(b[0] + b[2]) / 2} {(b[1] + b[3]) / 2} {b[2] - b[0]} {b[3] - b[1]}\n"
                                      for c, b in rows)
            np.savez(os.path.join(d, "emb", f"{cam}.npz"), ts=np.array(T), n=np.array(N), boxes=np.array(B, np.float32),
                     cls=np.array(F, np.float16), fid=np.array(F, np.float16), lying=np.array(L, np.float32))
        mct_eval.main(["score", "--data", d, "--min-bursts", "1", "--dist-sweep"])
        r = js.load(open(os.path.join(d, "mct_eval.json")))
        assert r["data"]["floor_points"]["same_cow_median_cm"] < 5
        g = r["fid/geo"]
        assert g["cross_cam_same_track"] == 1.0 and g["false_merges"] == 0 and g["tracks_per_cow"] == 1.0, g
        assert r["fid/still"]["cross_cam_same_track"] == 0.0
        f = r["fid/fused"]                                  # one canvas: each cow one point, one track
        assert f["cross_cam_same_track"] == 1.0 and f["false_merges"] == 0 and f["tracks_per_cow"] == 1.0, f
        assert f["tracker"]["fused"] >= 4 * 100
        k = r["fid/link-final"]                              # each camera's tracks joined by floor evidence
        assert k["cross_cam_same_track"] == 1.0 and k["false_merges"] == 0 and k["tracks_per_cow"] == 1.0, k
        assert r["fid/link"]["tracker"]["linked"] == 4
        mct_eval.main(["show", "--data", d, "--minutes", "0.5", "--still-every", "10"])
        out = os.path.join(d, "show", "fid_geo")
        assert os.path.getsize(os.path.join(out, "ids.mp4")) > 1000 and len(os.listdir(os.path.join(out, "stills"))) == 3
        # embeddings of an identity model with its thresholds: show knows the variants score made with them
        for cam in P:
            z = dict(np.load(os.path.join(d, "emb", f"{cam}.npz")))
            z["stamp"] = js.dumps({"thresholds": {"reacquire_sim": 0.9, "late_sim": 0.95}})
            np.savez(os.path.join(d, "emb", f"{cam}.npz"), **z)
        mct_eval.main(["show", "--data", d, "--minutes", "0.2", "--still-every", "10", "--variant", "fid/link-final+late"])
        assert os.path.exists(os.path.join(d, "show", "fid_link-final+late", "ids.mp4"))


def test_still_cow_kept_and_cannot_link_needs_evidence():
    import mct
    gt = mct.GlobalTracker(_mct_cfg([("cam1", {})]))
    g = gt.update("cam1", 0.0, [{"box": _box(0.5), "emb": None}])[0]
    # unseen for 40 s (another cow lay in front), back at the same place: the same cow, no look needed
    assert gt.update("cam1", 40.0, [{"box": _box(0.505), "emb": None}])[0] == g
    co = mct.CoSeen(min_s=3, max_iou=0.3)
    a, b, dup = _box(0.2), _box(0.7), _box(0.21)
    assert co.add(["t1", "t2", "t3"], [a, b, dup]) == []               # t1 / t3: two boxes on one cow
    co.add(["t1", "t2", "t3"], [a, b, dup])
    assert co.add(["t1", "t2", "t3"], [a, b, dup]) == [("t1", "t2"), ("t2", "t3")]


def test_floor_mapper_from_floor_points():
    from common import floor_mapper
    pts = [[0.1, 0.9, 0, 0], [0.9, 0.9, 800, 0], [0.9, 0.1, 800, 1200], [0.1, 0.1, 0, 1200]]
    f = floor_mapper({"floor_points": pts}, DEFAULTS["mct"])
    x, y = f([0.45, 0.4, 0.55, 0.5])                                    # bottom centre (0.5, 0.5)
    assert abs(x - 400) < 1e-6 and abs(y - 600) < 1e-6
    assert floor_mapper({}, DEFAULTS["mct"]) is None


def test_show_ids_draws_the_store_on_the_recording():
    import datetime as dt
    import cv2
    import show_ids
    from store import Store
    with tempfile.TemporaryDirectory() as d:
        video = os.path.join(d, "cam1.mp4")
        w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 5, (320, 240))
        for _ in range(5 * 12):
            w.write(np.full((240, 320, 3), 90, np.uint8))
        w.release()
        start = dt.datetime(2026, 10, 7, 6, 0, 0).timestamp()
        cfg_path = os.path.join(d, "barn.toml")
        store_path = os.path.join(d, "herd.sqlite")
        open(cfg_path, "w").write(f'[store]\npath = "{store_path}"\n')
        store = Store(store_path)
        store.seconds([("cam1", "trk-a", start + k, 0.1, 0.2, 0.4, 0.6, "lying", "none", 0.9) for k in range(10)] +
                      [("cam1", "trk-b", start + k, 0.5, 0.2, 0.8, 0.6, "standing", "feeding", 0.1) for k in range(10)])
        store.burst(("cam1", "trk-a", start + 2, "confirmed", "A12", 0.9, 0.2, 0.95, 0.1, "lying", "none", None, 0.5, 100))
        out = os.path.join(d, "show")
        show_ids.main(["--config", cfg_path, "--cam", "cam1", "--video", video, "--start", "2026-10-07T06:00:00",
                       "--minutes", "0.2", "--out", out, "--still-every", "5"])
        assert os.path.getsize(os.path.join(out, "ids.mp4")) > 1000
        assert len(os.listdir(os.path.join(out, "stills"))) == 3                  # seconds 0, 5, 10
        assert "50%" in open(os.path.join(out, "index.html")).read()              # trk-a has a cow, trk-b is NaN


def test_floor_tracker_fuses_cameras_and_leaves_phantoms_aside():
    import mct
    cfg = _cfg()
    cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c, pts in (
        ("a", [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]),
        ("b", [[0, 0, 1000, 1000], [1, 0, 0, 1000], [1, 1, 0, 0], [0, 1, 1000, 0]]))]   # b sees it turned round
    cfg["mct"].update(floor_area=[[0, 0], [1000, 0], [1000, 1000], [0, 1000]])
    ft = mct.FloorTracker(cfg)
    box = lambda cx, by: [cx - 0.05, by - 0.1, cx + 0.05, by]            # the floor point is the bottom centre
    g = None
    for k in range(10):
        x = 0.3 + 0.01 * k
        out = ft.update_all(float(k), {"a": [{"box": box(x, 0.5)}, {"box": box(0.5, 1.4)}],   # 2nd: off the floor
                                       "b": [{"box": box(1 - x, 0.5)}]})
        assert out["a"][0] == out["b"][0]                                 # one cow, both cameras
        assert g is None or out["a"][0] == g
        g = out["a"][0]
        assert out["a"][1] != g and out["a"][1].startswith("a-off")
    assert ft.stats["fused"] == 10 and ft.stats["off_floor"] == 10


def test_fused_seconds_waits_for_every_camera():
    import threading
    import mct
    cfg = _cfg()
    cfg["cameras"] = [{"id": c, "mask": [], "floor_points": [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000],
                                                             [0, 1, 0, 1000]]} for c in ("a", "b")]
    fs = mct.FusedSeconds(mct.FloorTracker(cfg), ["a", "b"], wait_s=2.0)
    box = [0.45, 0.4, 0.55, 0.5]
    fs.update("a", 0.0, [{"box": box}])
    fs.update("b", 0.0, [{"box": box}])                  # both alive from now on
    got = {}
    th = [threading.Thread(target=lambda c=c: got.__setitem__(c, fs.update(c, 1.0, [{"box": box}]))) for c in "ab"]
    [t.start() for t in th]
    [t.join() for t in th]
    assert got["a"] == got["b"] and fs.stats["fused"] >= 1          # one cow: one point, one track


def test_report_follows_joined_tracks():
    import report
    from store import Store
    with tempfile.TemporaryDirectory() as d:
        store = Store(os.path.join(d, "s.sqlite"))
        for k in range(3):
            store.burst(("cam1", "t-a", 100.0 + k, "confirmed", "A", 0.9, 0.2, 0.9, 0.1, "lying", "none", None, 0.5, 100))
        store.link_tracks(150.0, "t-b", "t-a")              # cam2's track: the same cow
        store.link_tracks(160.0, "t-c", "t-b")
        assert store.track_roots() == {"t-b": "t-a", "t-c": "t-a"}
        assert report.track_map(store) == {"t-a": "A", "t-b": "A", "t-c": "A"}


def test_linker_refuses_a_chain_that_joins_cows_apart():
    """A=B and B=C must not make A=C when A and C stood apart (link_contra)."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    cfg = _cfg()
    cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("a", "b", "c")]
    cfg["mct"].update(link_contra=0.3, link_min_s=3, link_share=0.3, link_dist=120.0)
    lk = mct.TrackletLinker(cfg)
    box = lambda x: [x - 0.03, 0.45, x + 0.03, 0.5]
    for k in range(20):
        # a sees a cow at x=0.2, c a cow at x=0.4 the whole time; b's one track walks from a's cow to c's
        bx = 0.25 + 0.1 * k / 19
        out = lk.update_all(float(k), {"a": [{"box": box(0.2)}], "b": [{"box": box(bx)}], "c": [{"box": box(0.4)}]})
    assert out["a"][0] != out["c"][0]
    assert lk.stats["linked"] >= 1 and lk.stats["link_contradicted"] >= 1


def test_linker_by_vote_joins_the_pair_most_often_near():
    """Two cows side by side, still; camera b's floor mapping is off: half the seconds its cows land 3 m away,
    now and then swapped. Each pair is near under half the time (never link_share's 60%), but clearly more
    often than the swapped one - joined by vote, each to the right one."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    box = lambda x: [x - 0.03, 0.45, x + 0.03, 0.5]
    results = {}
    for vote in (0.0, 2.0):
        cfg = _cfg()
        cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("a", "b")]
        cfg["mct"].update(link_min_s=3, link_dist=120.0, link_margin=0.0, link_vote=vote, link_vote_share=0.15)
        lk = mct.TrackletLinker(cfg)
        true_b, now = lk.floor["b"], {"k": 0}

        def bent(b, pl=0.5):                               # where b says its cow is: off as the second has it
            x, y = true_b(b, pl)
            k = now["k"]
            x += 300.0 if k % 2 == 0 else 0.0
            if k % 10 == 1:                                # swapped: each lands on the other cow's place
                x += 100.0 if b[0] < 0.3 else -100.0
            return x, y
        lk.floor["b"] = bent
        for k in range(60):
            now["k"] = k
            out = lk.update_all(float(k), {"a": [{"box": box(0.3)}, {"box": box(0.4)}],
                                           "b": [{"box": box(0.3)}, {"box": box(0.4)}]})
        results[vote] = out
    assert results[0.0]["a"] != results[0.0]["b"]                  # 60% of the time: never
    assert results[2.0]["a"] == results[2.0]["b"]                  # by vote: each to the right one


def test_linker_vote_rivals_only_on_the_partner_camera():
    """Three cameras over one cow: her tracks on b and c are not each other's rivals for a's track - all three
    joined by vote."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    box = lambda x: [x - 0.03, 0.45, x + 0.03, 0.5]
    cfg = _cfg()
    cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("a", "b", "c")]
    cfg["mct"].update(link_min_s=3, link_dist=120.0, link_margin=0.0, link_vote=2.0)
    lk = mct.TrackletLinker(cfg)
    for k in range(10):
        out = lk.update_all(float(k), {c: [{"box": box(0.3)}] for c in ("a", "b", "c")})
    assert out["a"] == out["b"] == out["c"]


def test_linker_place_and_look_together():
    """Two cows lying 10 cm apart, camera b's floor 80 cm off at random: by place alone each is b's nearest to
    either about as often (no vote won); with the look in the same number (link_look_cm) to the right one."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    box = lambda x: [x - 0.03, 0.45, x + 0.03, 0.5]
    e1, e2 = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    out = {}
    for look in (0.0, 300.0):
        rng = np.random.default_rng(0)
        cfg = _cfg()
        cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("a", "b")]
        cfg["mct"].update(link_min_s=3, link_dist=120.0, link_margin=0.0, link_vote=2.0, link_look_cm=look)
        lk = mct.TrackletLinker(cfg)
        true_b = lk.floor["b"]
        lk.floor["b"] = lambda b, pl=0.5: (lambda p: (p[0] + rng.normal(0, 80.0), p[1]))(true_b(b, pl))
        for k in range(60):
            res = lk.update_all(float(k), {"a": [{"box": box(0.30), "emb": e1}, {"box": box(0.31), "emb": e2}],
                                           "b": [{"box": box(0.30), "emb": e1}, {"box": box(0.31), "emb": e2}]})
        out[look] = res
    assert out[0.0]["a"] != out[0.0]["b"]
    assert out[300.0]["a"] == out[300.0]["b"]


def test_linker_leaves_disjoint_cameras_alone():
    """Two cameras in [mct] disjoint whose floor plans happen to coincide: their cows are never joined."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    box = lambda x: [x - 0.03, 0.45, x + 0.03, 0.5]
    for disjoint, joined in (([], True), ([["a", "b"]], False)):
        cfg = _cfg()
        cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("a", "b")]
        cfg["mct"].update(link_min_s=3, link_share=0.3, link_dist=120.0, disjoint=disjoint)
        lk = mct.TrackletLinker(cfg)
        for k in range(10):
            out = lk.update_all(float(k), {"a": [{"box": box(0.3)}], "b": [{"box": box(0.3)}]})
        assert (out["a"][0] == out["b"][0]) == joined, disjoint


def test_linker_says_cows_on_disjoint_cameras_are_two():
    """Link mode: cows seen at the same second by two cameras that share no floor are two cows - handed to
    the gallery (cannot_link), so the night does not make one cow of them."""
    import mct
    got = []
    cfg = _cfg()
    cfg["cameras"] = [{"id": c, "mask": []} for c in ("a", "b", "c")]
    cfg["mct"].update(disjoint=[["a", "c"]])
    lk = mct.TrackletLinker(cfg, None, lambda pairs, ts: got.extend(pairs))
    box = lambda x: [x - 0.03, 0.45, x + 0.03, 0.5]
    for k in range(3):
        out = lk.update_all(float(k), {"a": [{"box": box(0.2)}, {"box": box(0.6)}], "b": [{"box": box(0.2)}],
                                       "c": [{"box": box(0.4)}]})
    pairs = {frozenset(p) for p in got}
    assert pairs == {frozenset((out["a"][0], out["c"][0])), frozenset((out["a"][1], out["c"][0]))}, pairs


def test_late_reacquire_by_the_tracks_own_fingerprint():
    """Two cows hidden 15 s (past reacquire_s), back near where they were: one frame is too noisy to
    take them back, a few seconds of each are not - the new tracks continue the old ones; a third cow
    that looks like neither stays new. The linker follows the same late links."""
    import mct
    rng = np.random.default_rng(11)
    cows = {c: _unit(rng.normal(size=64)) for c in "ABC"}
    frame = lambda c: _unit(cows[c] + 0.15 * rng.normal(size=64))          # one frame: cos ~0.6 to her
    where = {"A": _box(0.3), "B": _box(0.7), "C": _box(0.5, 0.2)}
    cfg = _mct_cfg([("cam1", {})], still_s=0.0, reacquire_sim=0.9, late_sim=0.5)
    gt = mct.GlobalTracker(cfg)
    old = None
    for k in range(6):
        old = gt.update("cam1", float(k), [{"box": where[c], "emb": frame(c)} for c in "AB"])
    new = None
    for k in range(21, 26):                                                 # back after 15 s, C new
        new = gt.update("cam1", float(k), [{"box": where[c], "emb": frame(c)} for c in "ABC"])
    assert new[0] == old[0] and new[1] == old[1] and new[2] not in old
    assert gt.stats["late_reacquired"] == 2 and gt.stats["reacquired"] == 0
    assert set(gt.alias.values()) == set(old)

    # the linker: the same late links joined (one camera)
    lk = mct.TrackletLinker(cfg)
    rng = np.random.default_rng(11)
    cows = {c: _unit(rng.normal(size=64)) for c in "ABC"}
    first = None
    for k in range(6):
        out = lk.update_all(float(k), {"cam1": [{"box": where[c], "emb": frame(c)} for c in "AB"]})["cam1"]
        first = first or out
    for k in range(21, 26):
        out = lk.update_all(float(k), {"cam1": [{"box": where[c], "emb": frame(c)} for c in "ABC"]})["cam1"]
    assert out[:2] == first and lk.stats["linked"] == 2


def test_mct_eval_uses_the_identity_models_thresholds():
    import types
    import mct_eval
    args = types.SimpleNamespace(reacquire_sweep=[0.9], apart=500.0, dist_sweep=[], floor_area=[], fuse_sweep=[],
                                 link_sweep=[], appearance=False, sweep=[], dino=False)
    plain = {n: o for n, _, _, o in mct_eval.variants(args, True)}
    assert plain["fid/link-final"] == {"reacquire_sim": 0.9} and "fid/still+late" not in plain
    cal = {"reacquire_sim": 0.97, "late_sim": 0.98}
    v = {n: o for n, _, _, o in mct_eval.variants(args, True, cal)}
    # calibrated: no fixed 0.9 (cmd_score lays the thresholds under every fid tracker); the late reacquire,
    # off by default, tried at its calibrated threshold
    assert v["fid/link-final"] == {} and v["fid/still+late"] == {"late_sim": 0.98}
    assert v["fid/link-final+late"] == {"late_sim": 0.98} and v["fid/still~0.9"] == {"reacquire_sim": 0.9}
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "emb"))
        np.savez(os.path.join(d, "emb", "cam_1.npz"), ts=np.zeros(0), stamp=json.dumps({"thresholds": cal}))
        assert mct_eval.load_thresholds(d, ["cam_1"]) == cal
        assert mct_eval.load_thresholds(d, ["cam_9"]) == {}


def _lost_and_back(update):
    """One camera, three cows; the detector's gaps as in the barn. -> {name: [track per second seen]}."""
    lying, walker, hidden = _box(0.2), _box(0.5), _box(0.8)
    seen = collections.defaultdict(list)
    for t in range(400):
        boxes = {}
        if t < 60 or t >= 180:                       # lying still, then not detected for 2 minutes
            boxes["lying"] = lying
        if t < 50:                                   # walks off at 40 s: gone by 50 s
            boxes["walker"] = _box(0.5 + 0.01 * max(0, t - 40))
        if t >= 250:                                 # another cow lies down where the walker was
            boxes["newcomer"] = walker
        if t < 100 or t >= 120:                      # half hidden by her neighbour 20 s: a smaller box inside
            boxes["hidden"] = hidden if t < 100 or t >= 140 else [hidden[0] + 0.05, hidden[1] + 0.06, hidden[2] - 0.02,
                                                                   hidden[3]]
        names = list(boxes)
        for n, tid in zip(names, update(float(t), [boxes[n] for n in names])):
            seen[n].append(tid)
    return seen


def test_lying_cow_lost_minutes_kept_walker_not():
    """The detector loses a lying cow for 2 minutes: the same track when she is back; a cow that walked
    off is not waited for long - another lying down there later is a new track; a half hidden cow (her
    box smaller, inside) keeps hers. Both trackers: the camera's own and [mct]'s."""
    import mct
    import pipeline
    tk = DEFAULTS["tracker"]
    simple = pipeline.Tracker("cam1", tk["iou"], tk["max_age_s"], tk["still_s"], tk["still_iou"], tk["still_contain"],
                              tk["still_for_s"], tk["still_moved"], tk["still_long_s"])
    gt = mct.GlobalTracker(_mct_cfg([("cam1", {})]))
    def by_box(ts, bs):                                  # the camera's tracker answers in its own order
        got = {tuple(b): tid for tid, b in simple.update(ts, bs)}
        return [got[tuple(b)] for b in bs]
    for name, update in (("simple", by_box),
                         ("mct", lambda ts, bs: gt.update("cam1", ts, [{"box": b, "emb": None} for b in bs]))):
        seen = _lost_and_back(update)
        assert len(set(seen["lying"])) == 1, (name, set(seen["lying"]))
        assert len(set(seen["hidden"])) == 1, (name, set(seen["hidden"]))
        assert not set(seen["newcomer"]) & set(seen["walker"]), name


def test_recordings_played_together():
    """Three recordings played in threads at their own speeds: none gets more than a second (and a frame)
    ahead of another still playing; one beginning later holds no one up before it begins; one done, none."""
    import threading
    import time as time_
    import pipeline
    starts = {"fast": 1000.0, "slow": 1000.0, "late": 1060.0}
    ends = {"fast": 1200.0, "slow": 1100.0, "late": 1200.0}
    lock = pipeline.Lockstep(starts)
    pos, spread = {}, []
    guard = threading.Lock()

    def play(cam, pause):
        try:
            ts = starts[cam]
            while ts < ends[cam]:
                lock.wait(cam, ts)
                with guard:
                    pos[cam] = ts
                    live = [t for c, t in pos.items() if c not in lock.done]
                    if len(pos) == 3 and min(live) >= starts["late"] + 1:   # all three playing
                        spread.append(max(live) - min(live))
                time_.sleep(pause)
                ts += 0.5
        finally:
            lock.finish(cam)
    th = [threading.Thread(target=play, args=(c, p)) for c, p in (("fast", 0.0), ("slow", 0.002), ("late", 0.0))]
    for t in th:
        t.start()
    for t in th:
        t.join(timeout=60)
    assert not any(t.is_alive() for t in th)
    assert pos == {"fast": 1199.5, "slow": 1099.5, "late": 1199.5}
    assert spread and max(spread) <= 1.5, max(spread)


def test_trial_counts_what_cannot_be():
    """One id on two tracks of one camera at the same second, or on two cameras that share no floor: counted."""
    import trial
    from store import Store
    with tempfile.TemporaryDirectory() as d:
        s = Store(os.path.join(d, "s.sqlite"))
        rows = []
        for t in range(10):
            rows += [("cam1", "t1", 100.0 + t, 0.1, 0.1, 0.2, 0.2, "lying", "none", 0.9),
                     ("cam1", "t2", 100.0 + t, 0.5, 0.1, 0.6, 0.2, "lying", "none", 0.9),
                     ("cam3", "t3", 100.0 + t, 0.5, 0.1, 0.6, 0.2, "lying", "none", 0.9)]
        s.seconds(rows)
        tm = {"t1": "A", "t2": "A", "t3": "B"}                       # t1, t2: one camera, one second, one id
        cfg = _cfg()
        cfg["mct"]["disjoint"] = [["cam1", "cam3"]]
        odd = trial.impossible(s, tm, cfg)
        assert odd["one_cow_twice_on_one_camera"] == 10 and odd["one_cow_on_cameras_apart"] == 0
        odd = trial.impossible(s, {"t1": "A", "t2": "C", "t3": "A"}, cfg)   # cam1 and cam3 at once
        assert odd["one_cow_on_cameras_apart"] == 10 and odd["cows_seen_where_they_cannot_be"] == {"A": 10}


def test_trial_scored_against_your_ids():
    """Two of your cows given one of its cows: IDF1 one half, the merge named; a box outside the camera's
    mask is not scored; a frame of a moment the trial did not play is said so."""
    import trial
    from store import Store
    with tempfile.TemporaryDirectory() as d:
        st = os.path.join(d, "s.sqlite")
        s = Store(st)
        rows = []
        for t in range(100, 121):
            rows += [("cam1", "t1", float(t), 0.1, 0.4, 0.3, 0.6, "lying", "none", 0.9),
                     ("cam1", "t2", float(t), 0.5, 0.4, 0.7, 0.6, "lying", "none", 0.9)]
        s.seconds(rows)
        for tr in ("t1", "t2"):
            for k in range(3):
                s.burst(("cam1", tr, 100.0 + k, "confirmed", "P1", 0.9, 0.2, 0.9, 0.1, "lying", "none", None, 0.5, 100))
        # the names as given (track_map would not give two tracks seen together one name: _one_name_each)
        s.put_track_names({"t1": "P1", "t2": "P1"})
        boxes = os.path.join(d, "boxes")
        os.makedirs(boxes)
        frames = [{"file": f"cam1/{t}.jpg", "cam": "cam1", "ts": float(t), "w": 1920, "h": 1080}
                  for t in (100, 105, 110, 115, 500)]
        json.dump({"frames": frames}, open(os.path.join(boxes, "frames.json"), "w"))
        lab = {"boxes": [[0.1, 0.4, 0.3, 0.6, "4"], [0.5, 0.4, 0.7, 0.6, "7"], [0.9, 0.1, 0.95, 0.2, "9"]],
               "status": "done"}
        labels = os.path.join(d, "labels.json")
        json.dump({"frames": {f["file"]: lab for f in frames}}, open(labels, "w"))
        cfg = _cfg()
        cfg["cameras"] = [{"id": "cam1", "mask": [[0, 0.3], [0.8, 0.3], [0.8, 0.8], [0, 0.8]]}]
        from PIL import Image
        os.makedirs(os.path.join(boxes, "cam1"))
        for f in frames:
            Image.new("RGB", (320, 180), (90, 70, 50)).save(os.path.join(boxes, f["file"]))
        sc = trial.score(st, cfg, boxes, labels, page_dir=d)
        a = sc["all"]
        assert a["frames"] == 4 and a["frames_not_played"] == 1 and a["your_boxes"] == 8 and a["found"] == 8
        assert abs(a["idf1"] - 0.5) < 1e-9 and list(sc["merged"]) == ["P1"] and sc["your_cows"] == 2
        # the page: your two names of its one cow side by side, the labels to save back
        html = open(sc["same_cow_page"], encoding="utf-8").read()
        data = json.loads(html.split("const DATA = ", 1)[1].split(";\n", 1)[0])
        assert [x["id"] for x in data["cards"][0]["ids"]] == ["4", "7"] and len(data["labels"]["frames"]) == 5
        assert all(os.path.exists(os.path.join(d, c["src"])) for x in data["cards"][0]["ids"] for c in x["crops"])
        # every moment box by box: the frames read where they are, the one outside the mask kept (not scored)
        page = open(sc["boxes_page"], encoding="utf-8").read()
        bd = json.loads(page.split("const DATA = ", 1)[1].split(";\n", 1)[0])
        assert len(bd["frames"]) == 4 and bd["mapping"] == sc["all"]["mapping"]
        f0 = bd["frames"][0]
        assert os.path.exists(os.path.join(d, f0["src"])) and [b[5] for b in f0["mine"]] == [True, True, False]
        assert sorted(map(tuple, f0["hit"])) == [(0, 0), (1, 1)]


def test_trial_says_why_a_track_has_no_cow():
    import report
    import trial
    from store import Store
    with tempfile.TemporaryDirectory() as d:
        s = Store(os.path.join(d, "s.sqlite"))
        s.seconds([("cam1", t, 100.0 + k, 0.1, 0.1, 0.2, 0.2, "lying", "none", 0.9)
                   for t in ("named", "short", "unsure", "split") for k in range(5)])
        b = lambda tr, st, cow, ts: s.burst(("cam1", tr, ts, st, cow, 0.9, 0.2, 0.9, 0.1, "lying", "none", None, 0.5, 100))
        for k in range(3):
            b("named", "confirmed", "P1", 100.0 + k)
            b("unsure", "tentative", "P2", 100.0 + k)
        for k, cow in enumerate(("P1", "P1", "P3", "P3", "P4")):             # 2 of 5 at most: under half
            b("split", "confirmed", cow, 100.0 + k)
        why = trial.unnamed(s, report.track_map(s))
        assert set(why) == {"short", "unsure", "split"}
        assert "no burst" in why["short"] and "none sure" in why["unsure"] and "split" in why["split"]


def test_trial_cross_camera_and_overlap():
    """Your cow on two cameras: the same cow of its on both or not, by cow and by moment; --overlap grows each
    mask to its tracking_mask and turns off the two rules that make two cameras' counts two cows."""
    import copy as _copy
    import trial
    from common import DEFAULTS
    seen = {"4": [("cam1", 100.0, "P1"), ("cam1", 105.0, "P1"), ("cam1", 110.0, "P1"),
                  ("cam2", 100.2, "P1"), ("cam2", 105.0, "P1"), ("cam2", 110.0, "P1")],
            "7": [("cam1", 100.0, "P2"), ("cam1", 105.0, "P2"), ("cam1", 110.0, "P2"),
                  ("cam2", 100.0, "P3"), ("cam2", 105.0, "P3"), ("cam2", 120.0, "P3")],
            "9": [("cam1", 100.0, "P4")] * 5}
    x = trial.cross_camera(seen)
    assert x["cows_on_two_cameras"] == 2 and x["same_cow_on_all"] == 1
    assert x["cows"]["4"]["same"] and not x["cows"]["7"]["same"] and "9" not in x["cows"]
    assert x["moments"] == 5 and x["moments_same_cow"] == 3            # 4 at 100/105/110, 7 at 100/105
    cfg = _copy.deepcopy(DEFAULTS)
    cfg["cameras"] = [{"id": "cam1", "mask": [[0, 0], [0.5, 0], [0.5, 1]], "tracking_mask": [[0, 0], [1, 0], [1, 1]]},
                      {"id": "cam2", "mask": [[0.5, 0], [1, 0], [1, 1]]}]
    trial.overlap(cfg)
    assert cfg["cameras"][0]["mask"] == [[0, 0], [1, 0], [1, 1]] and cfg["cameras"][1]["mask"] == [[0.5, 0], [1, 0], [1, 1]]
    assert cfg["identity"]["counted_apart_s"] == 0 and cfg["mct"]["unlink_s"] == 0


def test_trial_score_finds_frames_cut_with_another_time_zone():
    """Frames cut when timezone_offset_hours was one more: an hour off the run - found and scored."""
    import trial
    from store import Store
    with tempfile.TemporaryDirectory() as d:
        st = os.path.join(d, "s.sqlite")
        s = Store(st)
        s.seconds([("cam1", "t1", float(t), 0.1, 0.4, 0.3, 0.6, "lying", "none", 0.9) for t in range(5000, 5100)])
        for k in range(3):
            s.burst(("cam1", "t1", 5000.0 + k, "confirmed", "P1", 0.9, 0.2, 0.9, 0.1, "lying", "none", None, 0.5, 100))
        boxes = os.path.join(d, "boxes")
        os.makedirs(boxes)
        frames = [{"file": f"f{t}.jpg", "cam": "cam1", "ts": float(t) - 3600, "w": 1920, "h": 1080}
                  for t in range(5010, 5090, 10)]
        json.dump({"frames": frames}, open(os.path.join(boxes, "frames.json"), "w"))
        labels = os.path.join(d, "labels.json")
        json.dump({"frames": {f["file"]: {"status": "done", "boxes": [[0.1, 0.4, 0.3, 0.6, "4"]]} for f in frames}},
                  open(labels, "w"))
        cfg = _cfg()
        cfg["cameras"] = [{"id": "cam1", "mask": []}]
        sc = trial.score(st, cfg, boxes, labels)
        assert sc["clock_shift_s"] == 3600 and sc["all"]["frames"] == 8 and sc["all"]["idf1"] == 1.0, sc["all"]
        assert trial.score(st, cfg, boxes, labels, cameras=["cam2"])["all"]["frames"] == 0     # cam1 left out


def test_tracks_counted_by_two_cameras_at_once_are_two_cows():
    """Masks share no floor: a cow is counted by one camera at a time. Two tracks counted by cam1 and cam2 at
    the same second for counted_apart_s seconds are two cows; a moment on the line between masks is not;
    one track (joined across the cameras) is never apart from itself. Kept in the store by save()."""
    import pipeline
    from store import Store
    with tempfile.TemporaryDirectory() as d:
        st = Store(os.path.join(d, "s.sqlite"))
        cfg = _cfg(counted_apart_s=10)
        cfg["cameras"] = [{"id": "cam1", "mask": [[0, 0], [1, 0], [1, 1]]}, {"id": "cam2", "mask": [[0, 0], [1, 0], [1, 1]]}]
        g = pipeline.SharedGallery(type("G", (), {"save": lambda self: None, "migration_due": lambda self, ts: False})(),
                                   st, cfg, 0.0)
        g.next_nightly = 1e12
        for t in range(12):
            g.counted("cam1", 100.0 + t, ["a", "joined"])
            g.counted("cam2", 100.0 + t, ["b", "joined"])
        for t in range(3):                                    # a moment only
            g.counted("cam1", 200.0 + t, ["c"])
            g.counted("cam2", 200.0 + t, ["e"])
        assert g.apart("a", "b") and g.apart("a", "joined") and not g.apart("joined", "joined")
        assert not g.apart("c", "e")
        g.save()
        assert ("a", "b") in set(st.cannot_link_pairs())


def test_neighbours_without_floor_joined_by_look_in_their_strip():
    """cam4 sees, beyond its mask (its tracking_mask), the strip along the fence that cam3 counts. No floor
    mapping between them. A cow there - cam3's, seen by cam4 too - becomes one track: her frame ids
    clearly nearest to one of cam3's cows over look_min_s seconds; two look-alikes are left apart."""
    import mct
    rng = np.random.default_rng(4)
    A, B, C = (_unit(rng.normal(size=64)) for _ in range(3))
    near = lambda v: _unit(v + 0.1 * rng.normal(size=64))           # one frame: cos ~0.6 to her own
    cfg = _cfg()
    cfg["cameras"] = [{"id": "cam3", "mask": [[0, 0], [1, 0], [1, 1], [0, 1]]},
                      {"id": "cam4", "mask": [[0.3, 0], [1, 0], [1, 1], [0.3, 1]],
                       "tracking_mask": [[0, 0], [1, 0], [1, 1], [0, 1]]}]
    cfg["mct"].update(neighbours=[["cam3", "cam4"]], look_min_s=10, look_min_sim=0.5, look_margin=0.05)
    lk = mct.TrackletLinker(cfg)
    box = lambda x, y=0.5: [x - 0.05, y - 0.05, x + 0.05, y + 0.05]
    for k in range(15):
        out = lk.update_all(float(k), {
            "cam3": [{"box": box(0.2), "emb": near(A)}, {"box": box(0.6), "emb": near(B)}],
            "cam4": [{"box": box(0.1), "emb": near(A)},              # in cam4's strip: cam3's cow A
                     {"box": box(0.7), "emb": near(C)}]})            # cam4's own cow
    assert out["cam4"][0] == out["cam3"][0] and out["cam4"][1] not in out["cam3"]
    assert lk.stats["joined_by_look"] == 1

    # two of cam3's cows alike: the one in the strip is not given to either
    lk = mct.TrackletLinker(cfg)
    for k in range(15):
        out = lk.update_all(float(k), {"cam3": [{"box": box(0.2), "emb": near(A)}, {"box": box(0.6), "emb": near(A)}],
                                       "cam4": [{"box": box(0.1), "emb": near(A)}]})
    assert out["cam4"][0] not in out["cam3"] and lk.stats["joined_by_look"] == 0

    # cam4's own cow (once inside its mask) that walks into the strip is not a visitor: never joined
    lk = mct.TrackletLinker(cfg)
    for k in range(70):
        x = max(0.1, 0.5 - 0.02 * max(0, k - 10))              # walks from cam4's floor into the strip
        out = lk.update_all(float(k), {"cam3": [{"box": box(0.2), "emb": near(A)}],
                                       "cam4": [{"box": box(x), "emb": near(A)}]})
    assert out["cam4"][0] != out["cam3"][0] and lk.stats["joined_by_look"] == 0


class _WalkModels:
    """The detector reads the cow's place off the frame (its first pixel); posture and activity fixed."""
    crop_size, margin = 16, 0.1

    def detect(self, img, **kw):
        x = img[0, 0, 0] / 255.0
        return [[x - 0.05, 0.4, x + 0.05, 0.6]]

    def encode(self, crops, **kw):
        return None

    def frame_heads(self, feats, boxes, with_id=False, **kw):
        n = len(boxes)
        pp, pa = np.tile([0.1, 0.9], (n, 1)), np.tile([0.1, 0.1, 0.8], (n, 1))
        return (pp, pa, [None] * n) if with_id else (pp, pa)


def test_walking_cow_keeps_her_track_with_track_fps():
    """A cow walking 1.5 box widths a second: tracked once a second her boxes never overlap - a new track
    every second; with track_fps 4 the frames between keep her on one track (still one row a second)."""
    import mct
    import pipeline
    from store import Store
    tracks = {}
    for link, fps in itertools.product((False, True), (1.0, 4.0)):
        cfg = _cfg()
        cfg["sampling"]["track_fps"] = fps
        cfg["cameras"] = [{"id": "cam1", "mask": []}]
        cfg["mct"].update(enabled=link, mode="link")
        with tempfile.TemporaryDirectory() as d:
            store = Store(os.path.join(d, "s.sqlite"))
            shared = pipeline.SharedGallery(_gallery(d, {}), store, cfg, 0.0)
            cam = pipeline.Camera(cfg["cameras"][0], 0, 1, cfg, _WalkModels(), shared, store, 0.0)
            if link:                                              # [mct] link: the per-second rendezvous
                cam.glob = mct.FusedSeconds(mct.TrackletLinker(cfg, store, shared.separate), ["cam1"])
            for i in range(41):                                   # 8 frames a second, 5 s
                t = i / 8
                img = np.zeros((64, 64, 3), np.uint8)
                img[0, 0, 0] = int(round((0.1 + 0.15 * t) * 255))
                cam.push(t, img)
                cam.step_seconds(t)
            rows = store.query("SELECT track, ts FROM seconds ORDER BY ts")
            assert [r[1] for r in rows] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]       # one row a second either way
            tracks[(link, fps)] = len({r[0] for r in rows})
            assert cam.stats["track_frames"] == (0 if fps == 1.0 else 15)
    assert tracks == {(False, 1.0): 6, (False, 4.0): 1, (True, 1.0): 6, (True, 4.0): 1}, tracks


def test_join_undone_when_both_cameras_count_the_cow():
    """A join by look, then cam4's track goes on to one of cam4's own cows (inside its mask) while cam3 still
    counts its cow: counted by both cameras at once for unlink_s seconds - two cows: undone, and the
    store's link too; they are never joined again."""
    import mct
    from store import Store
    rng = np.random.default_rng(4)
    A, B = (_unit(rng.normal(size=64)) for _ in range(2))
    near = lambda v: _unit(v + 0.1 * rng.normal(size=64))
    cfg = _cfg()
    cfg["cameras"] = [{"id": "cam3", "mask": [[0, 0], [1, 0], [1, 1], [0, 1]]},
                      {"id": "cam4", "mask": [[0.3, 0], [1, 0], [1, 1], [0.3, 1]],
                       "tracking_mask": [[0, 0], [1, 0], [1, 1], [0, 1]]}]
    cfg["mct"].update(neighbours=[["cam3", "cam4"]], look_min_s=10, look_min_sim=0.5, look_margin=0.05, unlink_s=10)
    box = lambda x, y=0.5: [x - 0.05, y - 0.05, x + 0.05, y + 0.05]
    with tempfile.TemporaryDirectory() as d:
        st = Store(os.path.join(d, "s.sqlite"))
        lk = mct.TrackletLinker(cfg, st)
        for k in range(15):                                   # cam3's cow A seen by cam4 in its strip
            out = lk.update_all(float(k), {"cam3": [{"box": box(0.2), "emb": near(A)}],
                                           "cam4": [{"box": box(0.1), "emb": near(A)}]})
        assert out["cam4"][0] == out["cam3"][0] and st.track_roots()
        for k in range(15, 60):                               # cam4's track walks into its own floor
            x = min(0.6, 0.1 + 0.02 * (k - 14))
            out = lk.update_all(float(k), {"cam3": [{"box": box(0.2), "emb": near(A)}],
                                           "cam4": [{"box": box(x), "emb": near(B)}]})
        assert out["cam4"][0] != out["cam3"][0] and lk.stats["unlinked"] == 1
        assert not st.track_roots()                                          # the link gone from the store


def test_calibrated_cows_counted_by_two_cameras_near_stay_two():
    """Two calibrated cameras, a cow counted in each one's mask at nearly one floor place (the barn: two cows
    lying side by side, each camera seeing the nearer): joined by the floor at first, then undone as two
    cows - each camera counts its own; the place said once."""
    import contextlib
    import io
    import mct
    cfg = _cfg()
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    cfg["cameras"] = [{"id": "cam1", "mask": [[0, 0], [0.6, 0], [0.6, 1], [0, 1]], "floor_points": pts},
                      {"id": "cam2", "mask": [[0.4, 0], [1, 0], [1, 1], [0.4, 1]], "floor_points": pts}]
    cfg["mct"].update(neighbours=[["cam1", "cam2"]], link_dist=80, unlink_s=10)
    box = [0.45, 0.4, 0.55, 0.5]
    lk = mct.TrackletLinker(cfg)
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        for k in range(40):
            out = lk.update_all(float(k), {"cam1": [{"box": box}], "cam2": [{"box": [v + 0.03 for v in box]}]})
    assert out["cam1"][0] != out["cam2"][0] and lk.stats["linked"] == 1 and lk.stats["unlinked"] == 1
    assert lk.stats["counted_by_two_near"] > 0 and said.getvalue().count("nearly one floor place") == 1


def test_linker_llr_joins_through_wrong_seconds_and_keeps_neighbours_apart():
    """Three cows lying 1.2 m apart in a row, camera b's floor 60 cm off along the row and in 30% of the seconds
    1-2 m anywhere: counted second by second a neighbour is often the nearest; summed as evidence, each cow is
    joined to her own track and no two cows to one."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    box = lambda x: [x - 0.03, 0.45, x + 0.03, 0.5]
    rng = np.random.default_rng(0)
    cfg = _cfg()
    cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("a", "b")]
    cfg["mct"].update(link_rule="llr", link_dist=160.0, link_min_s=5)
    lk = mct.TrackletLinker(cfg)
    true_b = lk.floor["b"]

    def bent(b, pl=0.5):
        x, y = true_b(b, pl)
        if rng.random() < 0.3:
            a = rng.uniform(0, 2 * np.pi)
            return x + 150 * np.cos(a), y + 150 * np.sin(a)
        return x + 60 + rng.normal(0, 20), y + rng.normal(0, 20)
    lk.floor["b"] = bent
    xs = (0.40, 0.52, 0.64)
    for k in range(120):
        out = lk.update_all(float(k), {c: [{"box": box(x)} for x in xs] for c in ("a", "b")})
    assert out["a"] == out["b"]
    assert len(set(out["a"])) == 3


def test_linker_llr_learns_the_bend_between_two_cameras():
    """Camera b's floor 90 cm off everywhere: once the first cows are joined the offset is learnt from them."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    box = lambda x, y: [x - 0.03, y - 0.05, x + 0.03, y]
    cfg = _cfg()
    cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("a", "b")]
    cfg["mct"].update(link_rule="llr", link_dist=160.0, link_learn_offset=True, link_offset_min=10)
    lk = mct.TrackletLinker(cfg)
    true_b = lk.floor["b"]
    lk.floor["b"] = lambda b, pl=0.5: (lambda p: (p[0] + 90.0, p[1]))(true_b(b, pl))
    cows = [(0.1 + 0.2 * i, 0.3 + 0.4 * (i % 2)) for i in range(5)]
    for k in range(60):
        out = lk.update_all(float(k), {c: [{"box": box(x, y)} for x, y in cows] for c in ("a", "b")})
    assert out["a"] == out["b"]
    off = lk._offset("a", "b", np.array([[500.0, 500.0]]))[0]
    assert abs(off[0] - 90.0) < 5 and abs(off[1]) < 5


def test_cow_merges_puts_one_cows_two_names_together():
    """Each camera names a cow by her side (xa / xb): their tracks' evidence summed over pairs of names joins xa
    with xb, not with the neighbour ya her tracks were also near now and then; names seen together never."""
    import mct
    track_cow = {}
    ev = {}
    for c in "xyz":
        for k in range(4):                                   # four short visits to the overlap, each too weak alone
            ta, tb = f"{c}a{k}", f"{c}b{k}"
            track_cow[ta], track_cow[tb] = f"{c}a", f"{c}b"
            ev[(ta, tb)] = 20.0
    ev[("xa0", "yb0")] = 25.0                                # a neighbour, near once
    apart = [("xa", "ya"), ("xa", "za"), ("ya", "za"), ("xb", "yb"), ("xb", "zb"), ("yb", "zb")]
    got = dict(mct.cow_merges(ev, track_cow, apart, min_llr=60.0, margin=30.0))
    top = lambda n: top(got[n]) if n in got else n
    assert all(top(f"{c}a") == top(f"{c}b") for c in "xyz")
    assert len({top(f"{c}a") for c in "xyz"}) == 3
    kept = dict(mct.cow_merges(ev, track_cow, apart + [("xa", "xb")], min_llr=60.0, margin=30.0))
    top = lambda n: top(kept[n]) if n in kept else n
    assert top("xa") != top("xb") and top("ya") == top("yb")


def test_merge_by_place_merges_the_gallery_and_the_reports_follow():
    """The night: cow A (camera a's name) and cow B (camera b's) are one by their tracks' evidence - the gallery
    keeps one, the store aliases the other, the report counts her tracks on both cameras as one cow."""
    import pipeline
    import report
    from store import Store
    with tempfile.TemporaryDirectory() as d:
        store = Store(os.path.join(d, "s.sqlite"))
        for k in range(3):
            store.burst(("a", "ta", 100.0 + k, "confirmed", "A", 0.9, 0.2, 0.9, 0.1, "lying", "none", None, 0.5, 100))
            store.burst(("b", "tb", 100.0 + k, "confirmed", "B", 0.9, 0.2, 0.9, 0.1, "lying", "none", None, 0.5, 100))
        store.put_evidence([("ta", "tb", 250.0, 300, 400.0)])
        gal = _gallery(os.path.join(d, "g"), {"A": [1, 0, 0], "B": [0, 1, 0]})
        cfg = _cfg()
        cfg["mct"].update(enabled=True, mode="link", link_rule="llr")
        assert pipeline.merge_by_place(gal, store, cfg, 1000.0) == [("B", "A")]
        assert set(gal.cows) == {"A"} and len(gal.cows["A"]["prototypes"]) == 2
        assert report.track_map(store) == {"ta": "A", "tb": "A"}
        cfg["mct"]["link_rule"] = "near"                     # the old rule keeps no evidence: nothing merged
        assert pipeline.merge_by_place(gal, store, cfg, 1000.0) == []


# ------------------------------------------------------------------ the camera's tracker: Kalman, unsure boxes

def test_box_kalman_follows_a_walking_box():
    """A box moving 0.08 a second: after a few seconds the filter expects it where it will be, not where it was."""
    from common import BoxKalman, iou
    box = lambda x: [x, 0.4, x + 0.1, 0.5]
    kf = BoxKalman(box(0.1), 0.0)
    for k in range(1, 6):
        kf.update(float(k), box(0.1 + 0.08 * k))
    assert iou(kf.predict(6.0), box(0.1 + 0.08 * 6)) > 0.8
    assert iou(box(0.1 + 0.08 * 5), box(0.1 + 0.08 * 6)) < 0.5


def test_tracker_keeps_a_fast_walker_with_kalman():
    """A cow setting off and walking up to 0.08 of the frame a second with a box 0.1 wide: at 1 fps her boxes soon
    overlap too little for IoU alone (a new track every second); with the Kalman filter one track."""
    import mct
    import pipeline
    box = lambda x: [x, 0.4, x + 0.1, 0.5]
    xs = np.cumsum([0.05, 0.02, 0.035, 0.05, 0.065, 0.075, 0.08, 0.08, 0.08, 0.08])
    for kalman, ok in ((False, lambda n: n >= 5), (True, lambda n: n == 1)):
        cfg = _mct_cfg([("a", {})])
        cfg["tracker"]["kalman"] = kalman
        g = mct.GlobalTracker(cfg)
        t = pipeline.Tracker("a", 0.3, 5, kalman=kalman)
        gids, tids = set(), set()
        for k, x in enumerate(xs):
            gids |= set(g.update("a", float(k), [{"box": box(x)}]))
            tids |= {tid for tid, _ in t.update(float(k), [box(x)])}
        assert ok(len(gids)) and ok(len(tids)), (kalman, gids, tids)


def test_unsure_boxes_only_continue_a_track():
    """ByteTrack's second round: a cow's box under the threshold keeps her track; an unsure box where no track was
    starts none (None / left out)."""
    import mct
    import pipeline
    box = lambda x: [x, 0.4, x + 0.1, 0.5]
    g = mct.GlobalTracker(_mct_cfg([("a", {})]))
    t = pipeline.Tracker("a", 0.3, 5)
    first = g.update("a", 0.0, [{"box": box(0.2)}])[0]
    (tid, _), = t.update(0.0, [box(0.2)])
    for k in range(1, 4):                                  # the detector unsure of her for three seconds
        out = g.update("a", float(k), [{"box": box(0.2), "low": True}, {"box": box(0.7), "low": True}])
        assert out == [first, None]
        got = t.update(float(k), [], low=[box(0.2), box(0.7)])
        assert [x for x, _ in got] == [tid]
    assert g.update("a", 30.0, [{"box": box(0.5), "low": True}]) == [None]
    lk = mct.TrackletLinker(_mct_cfg([("a", {})]))
    lk.update_all(0.0, {"a": [{"box": box(0.2)}]})
    assert lk.update_all(1.0, {"a": [{"box": box(0.2), "low": True}, {"box": box(0.7), "low": True}]})["a"][1] is None


def test_models_split_the_detectors_boxes_at_its_threshold():
    """[tracker] low_score: the detector keeps boxes down to it; detect() still gives only the sure ones."""
    import pipeline

    class Det:
        threshold = 0.5

        def __call__(self, img):
            return [{"bbox": [0, 0, 0.1, 0.1], "det_score": 0.9}, {"bbox": [0.5, 0.5, 0.6, 0.6], "det_score": 0.3},
                    {"bbox": [0.7, 0.7, 0.8, 0.8], "det_score": 0.1}][:2 + (self.threshold < 0.1)]
    m = pipeline.Models.__new__(pipeline.Models)
    m.detector, m.det_high = Det(), 0.0
    m.gpu = lambda urgent, kind: __import__("contextlib").nullcontext()
    m.detector.threshold, m.det_high = 0.2, 0.5
    img = np.zeros((4, 4, 3), np.uint8)
    assert m.detect(img) == [[0, 0, 0.1, 0.1]]
    assert m.detect_split(img) == ([[0, 0, 0.1, 0.1]], [[0.5, 0.5, 0.6, 0.6]])


# ------------------------------------------------------------------ the night unsure: a person asked

def test_cow_merges_three_zones():
    """Sure pairs merged; pairs with some evidence but not enough go to a person; the rest nothing."""
    import mct
    track_cow = {f"{c}{k}": c for c in ("xa", "xb", "ya", "yb", "za", "zb") for k in range(2)}
    ev = {("xa0", "xb0"): 300.0, ("ya0", "yb0"): 90.0, ("za0", "zb0"): 20.0}
    apart = [("xa", "ya"), ("xa", "za"), ("ya", "za"), ("xb", "yb"), ("xb", "zb"), ("yb", "zb")]
    reviews = []
    got = mct.cow_merges(ev, track_cow, apart, reviews=reviews)
    assert got == [("xb", "xa")]
    assert [r[:2] for r in reviews] == [("yb", "ya")] and reviews[0][2] == 90.0


def test_unsure_pair_asked_then_merged_or_never_again():
    """The night stores an unsure pair; a person's "same" aliases it at once and the next night merges the gallery;
    "different" keeps it from being proposed again; the page shows both names' faces."""
    import merges
    import pipeline
    import report
    from store import Store
    with tempfile.TemporaryDirectory() as d:
        store = Store(os.path.join(d, "herd.sqlite"))
        for k in range(3):
            for cam, tr, cow in (("a", "ta", "A"), ("b", "tb", "B"), ("a", "tc", "C"), ("b", "td", "D")):
                store.burst((cam, tr, 100.0 + k, "confirmed", cow, 0.9, 0.2, 0.9, 0.1, "lying", "none", None, 0.5, 100))
        store.put_evidence([("ta", "tb", 120.0, 300, 400.0), ("tc", "td", 100.0, 300, 400.0)])
        store.add_cannot_link([("ta", "tc"), ("tb", "td")], 100.0)
        gal = _gallery(os.path.join(d, "gallery"), {c: v for c, v in zip("ABCD", np.eye(4))})
        cfg = _cfg()
        cfg["mct"].update(enabled=True, mode="link", link_rule="llr")
        cfg["store"]["path"] = os.path.join(d, "herd.sqlite")
        shared = pipeline.SharedGallery(gal, store, cfg, 0.0)
        for cow, cam in (("A", "a"), ("B", "b"), ("A", "a")):
            shared.face(cow, cam, 1000.0, np.full((224, 224, 3), 128, np.uint8))
        assert len(os.listdir(os.path.join(d, "gallery", "faces", "A"))) == 1      # one each face_every_s
        assert pipeline.merge_by_place(gal, store, cfg, 1000.0) == []
        assert {(r["old"], r["into"]) for r in store.reviews("pending")} == {("B", "A"), ("D", "C")}
        page = os.path.join(d, "merges.html")
        merges.main(["page", "--store", store.db.execute("PRAGMA database_list").fetchone()[2], "--out", page])
        html = open(page, encoding="utf-8").read()
        assert "gallery/faces/A/a_1000.jpg" in html and "gallery/faces/B/b_1000.jpg" in html
        dec = os.path.join(d, "decisions.json")
        json.dump({"decisions": [{"old": "B", "into": "A", "answer": "same"},
                                 {"old": "D", "into": "C", "answer": "different"}]}, open(dec, "w"))
        merges.main(["apply", "--store", os.path.join(d, "herd.sqlite"), "--decisions", dec])
        assert report.track_map(store)["tb"] == "A" and set(gal.cows) == set("ABCD")   # the reports at once
        assert pipeline.merge_by_place(gal, store, cfg, 2000.0) == [("B", "A")]      # the gallery the next night
        assert set(gal.cows) == {"A", "C", "D"}
        assert not store.reviews("pending")
        store.put_evidence([("tc", "td", 1000.0, 3000, 2500.0)])                    # however sure it looks now
        assert pipeline.merge_by_place(gal, store, cfg, 3000.0) == [] and "D" in gal.cows


# ------------------------------------------------------------------ the cameras' clocks

def test_linker_measures_how_late_a_cameras_frames_come():
    """Cows walking on two cameras whose floor plans agree, camera b's frames 1.2 s late: her two tracks are joined
    and the linker says b is 1.2 s late (what time_offset_s = -1.2 on b puts right)."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 2000, 0], [1, 1, 2000, 1000], [0, 1, 0, 1000]]
    box = lambda x, y: [x / 2000 - 0.03, y / 1000 - 0.08, x / 2000 + 0.03, y / 1000]
    cfg = _cfg()
    cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("a", "b")]
    cfg["mct"].update(link_rule="llr", link_dist=160.0)
    for late in (1.2, -0.7, 0.0):
        lk = mct.TrackletLinker(cfg)
        where = lambda t, y0: (200 + 60 * max(0.0, t - 30), y0)         # 30 s still, then walking 60 cm/s
        for k in range(150):
            out = lk.update_all(float(k), {"a": [{"box": box(*where(k, y))} for y in (300, 700)],
                                           "b": [{"box": box(*where(k - late, y))} for y in (300, 700)]})
        assert out["a"] == out["b"]
        (lag, n, sharp), = lk.clocks(min_n=1).values()
        assert abs(lag - late) <= 0.15 and sharp > 20, (late, lag, n, sharp)


def test_neighbours_on_floor_plans_of_their_own_joined_by_look():
    """cam3 and cam4 each calibrated on a plane of its own, placed far apart on the plan (the barn's config): by place
    they never meet, so their strip is joined by look, as for neighbours with no floor mapping."""
    import mct
    plan = lambda x0: [[0, 0, x0, 0], [1, 0, x0 + 1000, 0], [1, 1, x0 + 1000, 1000], [0, 1, x0, 1000]]
    cfg = _cfg()
    cfg["cameras"] = [{"id": "cam3", "mask": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]], "floor_points": plan(200000)},
                      {"id": "cam4", "mask": [[0.5, 0], [1, 0], [1, 1], [0.5, 1]], "floor_points": plan(400000)},
                      {"id": "cam5", "mask": [], "floor_points": plan(400500)}]
    cfg["mct"].update(neighbours=[["cam3", "cam4"], ["cam4", "cam5"]])
    assert mct.TrackletLinker(cfg).by_look == [("cam3", "cam4")]


def test_trial_says_how_often_one_cow_on_two_cameras_got_one_id():
    """Your cow in both cameras' frames at one moment: on one joined track, the same cow, two cows, or no name on one
    of them - counted per moment, per camera pair and per cow of yours."""
    import trial
    seen = {"4": [("cam1", 100.0, "g1", "P1"), ("cam2", 100.2, "g1", "P1"),            # one track, one id
                  ("cam1", 105.0, "g1", "P1"), ("cam2", 105.0, "g7", None)],           # her cam2 track: no name yet
            "7": [("cam1", 100.0, "g2", "P2"), ("cam2", 100.0, "g3", "P3"),            # two tracks, two cows
                  ("cam1", 110.0, "g2", "P2"), ("cam2", 130.0, "g3", "P2")]}           # not at one moment
    m = trial.cross_camera_moments(seen)
    assert (m["moments"], m["one_track"], m["same_cow"], m["two_cows"], m["no_name"]) == (3, 1, 1, 1, 1)
    assert m["cows"]["7"] == {"moments": 1, "one_track": 0, "same_cow": 0, "two_cows": 1, "no_name": 0}
    assert m["camera_pairs"]["cam1-cam2"]["moments"] == 3


def test_trial_relink_joins_a_recorded_trial_anew():
    """trial --relink: the second pass's tracks as they were, joined across cameras again with the config's floor -
    a copy in OUT/relink, the old joins cleared, the original store untouched."""
    import trial
    from store import Store
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "pass2"))
        st = Store(os.path.join(d, "pass2", "herd.sqlite"))
        rows = []
        for t in range(100, 220):
            for cam, tr, x in (("cam1", "a1", 0.3), ("cam1", "a2", 0.6), ("cam2", "b1", 0.3), ("cam2", "b2", 0.6)):
                rows.append((cam, tr, float(t), x - 0.03, 0.45, x + 0.03, 0.5, "lying", "none", 0.9))
        st.seconds(rows)
        st.link_tracks(100.0, "b2", "a1")                    # a wrong join of the trial: cleared
        cfg = _cfg()
        cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("cam1", "cam2")]
        cfg["mct"].update(link_rule="llr")
        dst = trial.relink(cfg, d)
        roots = Store(dst).track_roots()
        assert {frozenset((t, r)) for t, r in roots.items()} == {frozenset(("a1", "b1")), frozenset(("a2", "b2"))}
        assert Store(os.path.join(d, "pass2", "herd.sqlite")).track_roots() == {"b2": "a1"}


def test_joined_tracks_two_cameras_two_names_one_cow():
    """cam1 named her A (7 bursts), cam2 B (10): joined, the two-thirds rule over the group gave no name at all.
    Each camera clear on its own: the group takes B (more bursts), the night sees A and B as one cow. A camera
    split between names is left out: the other's clear C names the group (cam1's C/D/E 3/3/2 undid it before)."""
    import report
    from store import Store
    with tempfile.TemporaryDirectory() as d:
        store = Store(os.path.join(d, "s.sqlite"))
        for cam, tr, cow, n in (("cam1", "ta", "A", 7), ("cam2", "tb", "B", 10), ("cam1", "tc", "C", 3),
                                ("cam1", "tc", "D", 3), ("cam1", "tc", "E", 2), ("cam2", "td", "C", 5)):
            for k in range(n):
                store.burst((cam, tr, 100.0 + k, "confirmed", cow, 0.9, 0.2, 0.9, 0.1, "lying", "none", None, 0.5, 100))
        store.link_tracks(150.0, "tb", "ta")
        store.link_tracks(150.0, "td", "tc")
        assert report.track_map(store) == {"ta": "B", "tb": "B", "tc": "C", "td": "C"}
        assert report.track_map(store, joins=False) == {"ta": "A", "tb": "B", "td": "C"}


def test_boxes_page_shows_one_cow_joined_across_cameras():
    """boxes.html: your cow on both cameras at one moment - its two tracks joined: the group's number on both
    (joined), the page's data says which root each box is under."""
    import trial
    from store import Store
    with tempfile.TemporaryDirectory() as d:
        st = Store(os.path.join(d, "s.sqlite"))
        rows = []
        for t in range(100, 121):
            rows += [("cam1", "a1", float(t), 0.1, 0.4, 0.3, 0.6, "lying", "none", 0.9),
                     ("cam2", "b1", float(t), 0.5, 0.4, 0.7, 0.6, "lying", "none", 0.9),
                     ("cam2", "b2", float(t), 0.1, 0.1, 0.2, 0.2, "lying", "none", 0.9)]
        st.seconds(rows)
        for tr, cam, cow in (("a1", "cam1", "P1"), ("b1", "cam2", "P1"), ("b2", "cam2", "P2")):
            for k in range(3):
                st.burst((cam, tr, 100.0 + k, "confirmed", cow, 0.9, 0.2, 0.9, 0.1, "lying", "none", None, 0.5, 100))
        st.link_tracks(105.0, "b1", "a1")
        boxes = os.path.join(d, "boxes")
        os.makedirs(boxes)
        frames = [{"file": f"{c}/{t}.jpg", "cam": c, "ts": float(t), "w": 1920, "h": 1080} for c in ("cam1", "cam2")
                  for t in (100, 110)]
        json.dump({"frames": frames}, open(os.path.join(boxes, "frames.json"), "w"))
        lab = {"cam1": [[0.1, 0.4, 0.3, 0.6, "4"]], "cam2": [[0.5, 0.4, 0.7, 0.6, "4"], [0.1, 0.1, 0.2, 0.2, "9"]]}
        json.dump({"frames": {f["file"]: {"boxes": lab[f["cam"]], "status": "done"} for f in frames}},
                  open(os.path.join(d, "labels.json"), "w"))
        cfg = _cfg()
        cfg["cameras"] = [{"id": "cam1", "mask": []}, {"id": "cam2", "mask": []}]
        sc = trial.score(os.path.join(d, "s.sqlite"), cfg, boxes, os.path.join(d, "labels.json"), page_dir=d)
        assert sc["cross_camera_moments"]["one_track"] == 2
        bd = json.loads(open(sc["boxes_page"], encoding="utf-8").read().split("const DATA = ", 1)[1].split(";\n", 1)[0])
        assert bd["joined"] == {"a1": 1}
        cam2 = next(f for f in bd["frames"] if f["cam"] == "cam2")
        assert sorted(b[6] for b in cam2["its"]) == ["a1", "b2"]


def test_floor_point_uncertainty_through_the_cameras_mapping():
    """link_px (Sternig et al.): a far box's point is metres of floor along the camera's view, a near one's
    tens of cm - so 1.5 m off far away is still one cow, while 1.5 m off right under the camera is not."""
    import mct
    import mct_sim
    mct_sim.perspective(True)
    try:
        cams = [{"id": c, "mask": [], "floor_points": mct_sim.floor_points(c), "floor_at": "centre"} for c in ("a", "b")]
        far_a, near_a = mct_sim.cow_box("a", 1300.0, 600.0), mct_sim.cow_box("a", 150.0, 600.0)
    finally:
        mct_sim.perspective(False)
    cfg = _cfg()
    cfg["cameras"] = cams
    cfg["mct"].update(link_rule="llr", link_sigma=30.0, link_px=8.0)
    lk = mct.TrackletLinker(cfg)
    (pf,), (pn,) = lk._points("a", [{"box": far_a}]), lk._points("a", [{"box": near_a}])
    ev_far, ev_near = np.linalg.eigvalsh(pf[3]), np.linalg.eigvalsh(pn[3])
    assert np.sqrt(ev_far[-1]) > 2.5 * np.sqrt(ev_near[-1])         # far: much broader
    assert np.sqrt(ev_far[-1]) > 1.8 * np.sqrt(ev_far[0])            # and long along the view (x, the barn's length)
    exact = lambda p, dx: (((p[0][0] + dx, p[0][1]), (p[1][0] + dx, p[1][1]), p[2], np.eye(2) * lk.sigma ** 2 / 2))
    llr = lambda p, dx: float(lk._llr_cov("a", "b", [p], [exact(p, dx)])[0, 0])
    assert llr(pf, 150.0) > 0 > llr(pn, 150.0)
    flat = mct.TrackletLinker(dict(cfg, mct=dict(cfg["mct"], link_px=0.0)))
    assert float(flat._llr(np.array([[150.0]]))[0, 0]) < 0          # one sigma for all: far 1.5 m counts against


def test_fused_seconds_meet_by_the_recordings_clock_however_slow_a_camera():
    """Files: a camera a second ahead (pipeline.Lockstep allows one) met the other one second off, every second -
    by the wall clock (wait_s) the barn's trial joined no track across cameras. By the recordings' clock every
    second meets, a camera whose recording ends early or begins late holds no one up."""
    import threading
    import time
    import mct
    import pipeline

    class Rec:
        stats = {}

        def __init__(self):
            self.calls = []

        def update_all(self, ts, per):
            self.calls.append((ts, tuple(sorted(per))))
            return {c: [None] * len(d) for c, d in per.items()}

    def play(cam, fs, lock, start, seconds, busy):
        for k in range(seconds * 10):                      # 10 frames a second
            ts = start + k / 10
            lock.wait(cam, ts)
            if k % 10 == 0:
                time.sleep(busy.get(ts, 0.03))             # the second's work, a burst now and then
                fs.update(cam, ts, [{"box": [0, 0, 1, 1]}])
        lock.finish(cam)

    def run():
        rec = Rec()
        fs = mct.FusedSeconds(rec, ["a", "b", "c"], wait_s=0.02)
        lock = pipeline.Lockstep({"a": 100.0, "b": 100.0, "c": 108.0})
        fs.files(lock, stuck_s=20.0)
        th = [threading.Thread(target=play, args=("a", fs, lock, 100.0, 12, {103.0: 0.3})),
              threading.Thread(target=play, args=("b", fs, lock, 100.0, 9, {105.0: 0.2})),     # ends at 109
              threading.Thread(target=play, args=("c", fs, lock, 108.0, 4, {}))]               # begins at 108
        for t in th:
            t.start()
        for t in th:
            t.join(timeout=30)
        assert not any(t.is_alive() for t in th)
        return rec.calls
    calls = run()
    assert len(calls) == 12                                # each second once, every camera of it together
    got = dict(calls)
    assert all(got[float(t)] == ("a", "b") for t in range(100, 108))
    assert got[108.0] == ("a", "b", "c") and got[110.0] == ("a", "c")


def test_inside_low_a_piece_of_a_cow_takes_no_track():
    """[tracker] inside_low: a box inside a bigger one (a piece of a crowded cow) starts no track and takes no
    neighbour's; a cow half hidden behind another keeps the track that expects her."""
    import mct
    cfg = _cfg()
    cfg["mct"]["enabled"] = False
    cfg["tracker"]["inside_low"] = 0.8
    gt = mct.GlobalTracker(cfg)
    near, behind = [0.5, 0.3, 0.9, 0.9], [0.55, 0.35, 0.7, 0.6]           # behind: 100% inside near's box
    her = lambda x: {"box": [x, 0.33, x + 0.17, 0.6], "emb": None}         # a cow walking behind the near one
    a, b = gt.update("c1", 0.0, [{"box": near, "emb": None}, her(0.30)])
    assert a and b
    # a piece of the near cow shows up: no track of its own
    a2, b2, piece = gt.update("c1", 1.0, [{"box": near, "emb": None}, her(0.35),
                                         {"box": [0.6, 0.4, 0.75, 0.55], "emb": None}])
    assert (a2, b2) == (a, b) and piece is None
    # she walks on behind the near cow (at 0.5 wholly inside its box): her track expects her, she keeps it
    for t, x in ((2.0, 0.40), (3.0, 0.45), (4.0, 0.50)):
        got = gt.update("c1", t, [{"box": near, "emb": None}, her(x)])
        assert got == [a, b], (t, got)
    # off (0): the piece would have started a track
    cfg["tracker"]["inside_low"] = 0.0
    g0 = mct.GlobalTracker(cfg)
    g0.update("c1", 0.0, [{"box": near, "emb": None}])
    assert g0.update("c1", 1.0, [{"box": near, "emb": None}, {"box": behind, "emb": None}])[1] is not None


def _swap_scene(strayed):
    """Two cows on two cameras, given tracks: cam a's track of cow X swaps onto cow Y at second 60 and X goes on
    under a new track there; camera b follows both all along. -> (the linker, its answers at the end)."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    box = lambda x: [x - 0.03, 0.45, x + 0.03, 0.5]
    cfg = _cfg()
    cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("a", "b")]
    cfg["mct"].update(link_rule="llr", link_dist=160.0, link_min_s=5, link_strayed=strayed, link_rival=0.0)
    lk = mct.TrackletLinker(cfg)
    X, Y = 0.3, 0.7
    for k in range(200):
        # a: before 60 "a1" on X, "a2" on Y; after it "a1" on Y (a swap: a2 lost), "a3" on X
        a = [{"box": box(X), "track": "a1"}, {"box": box(Y), "track": "a2"}] if k < 60 else \
            [{"box": box(Y), "track": "a1"}, {"box": box(X), "track": "a3"}]
        out = lk.update_all(float(k), {"a": a, "b": [{"box": box(X), "track": "bX"}, {"box": box(Y), "track": "bY"}]})
    return lk, out


def test_link_strayed_a_swapped_track_leaves_and_the_cow_is_joined_again():
    """One swap on one camera: the track that went on with the other cow leaves its group, and the cow's new
    track joins her other camera's (link_strayed); without it she stays apart for good."""
    lk, out = _swap_scene(10.0)
    assert lk.root("a3") == lk.root("bX")                                  # X: her new track on a, and b's
    assert lk.root("a1") != lk.root("bX")                                  # the swapped track out of X
    assert lk.stats["unlinked_strayed"] >= 1
    lk0, _ = _swap_scene(0.0)
    assert lk0.root("a3") != lk0.root("bX") and lk0.root("a1") == lk0.root("bX")


def test_the_store_keeps_each_cameras_own_tracks_the_gallery_the_joined():
    """[mct] link: a cow joined across cameras is one track to the gallery, but the store keeps each camera's own
    track (the join is a track_link) - so a join undone, or played again by trial --relink, holds."""
    import pipeline
    from store import Store

    class Glob:                                   # cam2's own track "t2" is joined to cam1's "t1"
        def update(self, cam, ts, dets):
            return ["t1"]

        def raw(self, cam, ts):
            return ["t1" if cam == "cam1" else "t2"]

    cfg = _mct_cfg([("cam1", {}), ("cam2", {})], enabled=True)
    cfg["cameras"] = [dict(c, min_box_pct=0.0, min_box_side_px=0) for c in cfg["cameras"]]
    with tempfile.TemporaryDirectory() as d:
        store = Store(os.path.join(d, "s.sqlite"))
        shared = pipeline.SharedGallery(_gallery(d, {}), store, cfg, 0.0)
        models = _FakeModels()
        models.boxes, models.ids = [_box(0.5)], {0.5: _unit(np.ones(8))}
        seen = []
        shared.counted = lambda cam, ts, tracks: seen.append(tuple(tracks))
        for i, c in enumerate(cfg["cameras"]):
            cam = pipeline.Camera(c, i, 2, cfg, models, shared, store, 0.0)
            cam.glob = Glob()
            cam.second(0.0, np.zeros((64, 64, 3), np.uint8))
        assert sorted(store.query("SELECT cam, track FROM seconds")) == [("cam1", "t1"), ("cam2", "t2")]
        assert seen == [("t1",), ("t1",)]                                  # the gallery: one cow


def _crossed_scene(rival):
    """Two cows, given tracks: for the first 40 s camera b's floor puts each where the other is (the two joined
    crossed), then right for 300 s. -> the linker."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    box = lambda x: [x - 0.03, 0.45, x + 0.03, 0.5]
    cfg = _cfg()
    cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("a", "b")]
    cfg["mct"].update(link_rule="llr", link_dist=160.0, link_min_s=5, link_strayed=0.0, link_rival=rival)
    lk = mct.TrackletLinker(cfg)
    X, Y = 0.3, 0.5
    for k in range(340):
        bx, by = (Y, X) if k < 40 else (X, Y)
        lk.update_all(float(k), {"a": [{"box": box(X), "track": "aX"}, {"box": box(Y), "track": "aY"}],
                                 "b": [{"box": box(bx), "track": "bX"}, {"box": box(by), "track": "bY"}]})
    return lk


def test_link_rival_a_crossed_join_the_evidence_turned_against_is_undone():
    """Two cows joined crossed at first (each to the other's track on camera b): the evidence since says
    otherwise, and the join follows it (link_rival); without it they stay crossed."""
    lk = _crossed_scene(200.0)
    assert lk.root("aX") == lk.root("bX") and lk.root("aY") == lk.root("bY")
    assert lk.root("aX") != lk.root("aY")
    lk0 = _crossed_scene(0.0)
    assert lk0.root("aX") == lk0.root("bY")                                # crossed for good


def test_report_names_a_joined_cow_though_one_camera_is_unsure():
    """A joined cow whose bursts on one camera split 3/2/2 and on the other agree: named by the sure camera (the
    barn's cow 10 was unnamed for the whole recording); every camera unsure, by all their bursts together."""
    import report
    from store import Store
    row = lambda cam, tr, k, cow: (cam, tr, 100.0 + k, "confirmed", cow, 0.9, 0.2, 0.9, 0.1, "lying", "none", None, 0.5, 100)
    with tempfile.TemporaryDirectory() as d:
        store = Store(os.path.join(d, "s.sqlite"))
        for k, cow in enumerate("AAABBCC"):
            store.burst(row("cam1", "t1", k, cow))
        for k in range(2):
            store.burst(row("cam2", "t2", 10 + k, "A"))
        store.link_tracks(150.0, "t2", "t1")
        assert report.track_map(store) == {"t1": "A", "t2": "A"}
        store2 = Store(os.path.join(d, "s2.sqlite"))                    # both unsure, and together too
        for k, cow in enumerate("AAABBCC"):
            store2.burst(row("cam1", "u1", k, cow))
        for k, cow in enumerate("ABCD"):
            store2.burst(row("cam2", "u2", 10 + k, cow))
        store2.link_tracks(150.0, "u2", "u1")
        assert report.track_map(store2) == {}                           # 4 A of 11: no majority
        assert report.track_map(store2, joins=False) == {}


def _handover_scene(overlap):
    """Cow X on two cameras, given tracks: camera a follows her as "a1" for 100 s, then her box splits from a
    neighbour's - "a2" on her from 80 s, "a1" lingers on the neighbour's place to 110 s and ends; camera b
    follows her as "bX" all along. -> the linker."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    box = lambda x: [x - 0.03, 0.45, x + 0.03, 0.5]
    cfg = _cfg()
    cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("a", "b")]
    cfg["mct"].update(link_rule="llr", link_dist=160.0, link_min_s=5, link_overlap_s=overlap, link_rival=0.0,
                      link_strayed=0.0)
    lk = mct.TrackletLinker(cfg)
    X, N = 0.3, 0.45
    for k in range(300):
        a = []
        if k < 80:
            a.append({"box": box(X), "track": "a1"})
        elif k < 110:
            a.append({"box": box(N), "track": "a1"})
        if k >= 80:
            a.append({"box": box(X), "track": "a2"})
        lk.update_all(float(k), {"a": a, "b": [{"box": box(X), "track": "bX"}]})
    return lk


def test_link_overlap_s_a_handing_over_is_one_cow():
    """A camera's track of a cow handed on to a new one with 30 s of both: one cow on both cameras
    (link_overlap_s 60); without it the new track never joins."""
    lk = _handover_scene(60.0)
    assert lk.root("a2") == lk.root("bX") == lk.root("a1")
    lk0 = _handover_scene(0.0)
    assert lk0.root("a2") != lk0.root("bX")


def test_two_tracks_of_one_camera_seen_together_leave_one_group():
    """Two tracks of one camera in one group (joined while one seemed gone) seen together again: the one with less
    evidence with the group's other cameras leaves."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    box = lambda x: [x - 0.03, 0.45, x + 0.03, 0.5]
    cfg = _cfg()
    cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("a", "b")]
    cfg["mct"].update(link_rule="llr", link_dist=160.0, link_min_s=5)
    lk = mct.TrackletLinker(cfg)
    for k in range(60):                                   # a1 and bX: one cow, joined
        lk.update_all(float(k), {"a": [{"box": box(0.3), "track": "a1"}], "b": [{"box": box(0.3), "track": "bX"}]})
    for k in range(60, 120):                              # a1 gone, a2 on her: joined too
        lk.update_all(float(k), {"a": [{"box": box(0.3), "track": "a2"}], "b": [{"box": box(0.3), "track": "bX"}]})
    assert lk.root("a1") == lk.root("a2") == lk.root("bX")
    for k in range(120, 130):                             # a1 back, on another cow far off: two cows at once
        lk.update_all(float(k), {"a": [{"box": box(0.3), "track": "a2"}, {"box": box(0.8), "track": "a1"}],
                                 "b": [{"box": box(0.3), "track": "bX"}]})
    assert lk.root("a2") == lk.root("bX") != lk.root("a1")
    assert lk.stats["unlinked_seen_together"] == 1


def _steal_scene(cross):
    """Cows X and Y seen by two cameras a and b, joined. Then on camera a X is hidden and Y walks unseen into X's
    place; camera b sees X go off and Y come there. -> the track camera a gives the box at X's place."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    box = lambda x, y: [x - 0.05, y - 0.05, x + 0.05, y + 0.05]
    cfg = _cfg()
    cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("a", "b")]
    cfg["mct"].update(link_rule="llr", link_dist=160.0, link_min_s=5, link_cross_w=0.2 if cross else 0.0,
                      link_cross_confirm=2.0 if cross else 0.0)
    lk = mct.TrackletLinker(cfg)
    for k in range(90):
        xb = (0.3, min(0.9, 0.5 + 0.04 * max(0, k - 59)))                    # b: X walks off along y from 60
        yb = (max(0.3, 0.6 - 0.0375 * max(0, k - 61)), 0.5)                  # b: Y walks to X's place from 62
        a = [] if k < 60 else None
        if k < 60:
            a = [{"box": box(0.3, 0.5)}, {"box": box(0.6, 0.5)}]
        elif k < 64:
            a = [{"box": box(0.6, 0.5)}]                                      # a: X hidden, Y still there
        elif k < 70:
            a = []                                                            # a: Y unseen too
        else:
            a = [{"box": box(0.3, 0.5)}]                                      # a: Y at X's place
        out = lk.update_all(float(k), {"a": a, "b": [{"box": box(*xb)}, {"box": box(*yb)}]})
        if k == 59:
            x_a, x_b = lk.raw_last["a"][0], lk.raw_last["b"][0]
        if k == 75:
            return lk, x_a, x_b, lk.raw_last["a"][0]


def test_link_cross_a_lost_cows_track_takes_no_box_its_other_camera_says_is_another():
    """Camera a lost cow X; her neighbour walked unseen into X's place. X's track there, waiting at her place
    (still_s), took her box - unless her other camera, which sees X gone off, is asked (link_cross_confirm)."""
    lk, x_a, x_b, got = _steal_scene(True)
    assert lk.root(x_a) == lk.root(x_b)                                     # X joined across the cameras
    assert got != x_a                                                       # Y's box: not X's track
    lk0, x_a0, _, got0 = _steal_scene(False)
    assert got0 == x_a0                                                     # without: X's track took it


def test_report_two_cows_named_crossed_get_a_name_each():
    """Two joined cows alive at once, named crossed by the gallery (cam1 A / cam2 B and cam1 B / cam2 A, each
    camera sure): each takes one of the two names, the way most bursts say - not both the one with more bursts."""
    import report
    from store import Store
    row = lambda cam, tr, k, cow: (cam, tr, 100.0 + 60 * k, "confirmed", cow, 0.9, 0.2, 0.9, 0.1, "lying", "none", None, 0.5, 100)
    with tempfile.TemporaryDirectory() as d:
        store = Store(os.path.join(d, "s.sqlite"))
        for tr, cam, cow, n in (("x1", "cam1", "B", 6), ("x2", "cam2", "A", 8),      # cow X
                                ("y1", "cam1", "A", 8), ("y2", "cam2", "B", 5)):     # cow Y
            for k in range(n):
                store.burst(row(cam, tr, k, cow))
        store.link_tracks(150.0, "x2", "x1")
        store.link_tracks(150.0, "y2", "y1")
        tm = report.track_map(store)
        assert tm["x1"] == tm["x2"] != tm["y1"] == tm["y2"]
        assert tm["y1"] == "A" and tm["x1"] == "B"                          # 8 + 6 beats 8 + 5


def test_report_a_weak_name_beside_its_owner_goes():
    """The barn's 09 Nov cam4: a group named A by one burst of two on a camera joined to it (its own camera unsure),
    seen beside the group all its cameras name A most of its life: it has no other name of its own, so it goes
    unnamed - not two boxes of A in one frame. A track beside A's for under ONE_NAME_SHARE of its life (one that went
    over to a neighbour for its last minutes) keeps its A - but not a group whose cameras tied A with another name
    (the barn's cow 6: 08 by 2 bursts to 05's 2, beside 08's holder a third of its life): it takes the other. Two tracks of one camera together under
    5 s (a track ending as the next begins) do not count as seen together."""
    import report
    from store import Store
    row = lambda cam, tr, ts, cow: (cam, tr, ts, "confirmed", cow, 0.9, 0.2, 0.9, 0.1, "lying", "none", None, 0.5, 100)
    sec = lambda cam, tr, a, b: [(cam, tr, float(t), 0.1, 0.1, 0.2, 0.2, "lying", "none", 0.9) for t in range(a, b)]
    with tempfile.TemporaryDirectory() as d:
        store = Store(os.path.join(d, "s.sqlite"))
        store.seconds(sec("cam4", "own4", 0, 900) + sec("cam3", "own3", 0, 900)       # the cow A
                      + sec("cam4", "w4", 0, 900) + sec("cam2", "w2", 700, 880)       # the group named A by one burst
                      + sec("cam1", "s1", 0, 100) + sec("cam1", "s2", 97, 300)        # 3 s together: one after another
                      + sec("cam3", "late", 800, 1500)                                # beside own3 100 s of 700
                      + sec("cam4", "tie", 800, 1500) + sec("cam1", "tie1", 800, 1500))  # so: A or 9, tied
        for k in range(3):
            store.burst(row("cam3", "late", 1000.0 + 60 * k, "A"))
        for k in range(2):
            store.burst(row("cam4", "tie", 1000.0 + 60 * k, "A"))
            store.burst(row("cam1", "tie1", 1000.0 + 60 * k, "9"))
        for k in range(6):
            store.burst(row("cam4", "own4", 60.0 * k, "A"))
            store.burst(row("cam3", "own3", 60.0 * k + 5, "A"))
        for k, cow in enumerate(("B", "C", "D", "E")):                                # w4 its own: unsure
            store.burst(row("cam4", "w4", 60.0 * k + 10, cow))
        store.burst(row("cam2", "w2", 720.0, "A"))
        store.burst(row("cam2", "w2", 780.0, "F"))
        store.burst(row("cam1", "s1", 50.0, "G"))
        store.burst(row("cam1", "s2", 200.0, "G"))
        store.link_tracks(1.0, "own3", "own4")
        store.link_tracks(1.0, "w2", "w4")
        store.link_tracks(1.0, "tie", "tie1")
        tm = report.track_map(store)
        assert tm["own4"] == tm["own3"] == "A" and "w4" not in tm and "w2" not in tm
        assert tm["late"] == "A" and tm["tie"] == tm["tie1"] == "9"      # its other camera's name, no one's
        assert tm["s1"] == tm["s2"] == "G"


def test_a_camera_of_its_own_tiles_asks_the_detector_so():
    """[[cameras]] tiles = true: that camera's frames go to the detector in tiles (far cows seen as one box), the
    others as [detector] tiles says."""
    import pipeline
    from store import Store

    class Models(_FakeModels):
        def detect(self, img, **kw):
            self.asked.append(kw.get("tiles"))
            return self.boxes
    cfg = _mct_cfg([("cam1", {}), ("cam4", {"tiles": True})], enabled=False)
    cfg["cameras"] = [dict(c, min_box_pct=0.0, min_box_side_px=0) for c in cfg["cameras"]]
    with tempfile.TemporaryDirectory() as d:
        store = Store(os.path.join(d, "s.sqlite"))
        shared = pipeline.SharedGallery(_gallery(d, {}), store, cfg, 0.0)
        models = Models()
        models.boxes, models.ids, models.asked = [], {}, []
        for i, c in enumerate(cfg["cameras"]):
            pipeline.Camera(c, i, 2, cfg, models, shared, store, 0.0).second(0.0, np.zeros((64, 64, 3), np.uint8))
        assert models.asked == [None, True]


def test_report_two_cows_alive_at_once_do_not_share_a_name():
    """Two joined cows alive at once on one camera both took name X (cow 8's cam1 track named so by the gallery,
    cow 6's cam2 track too): the one whose other name costs it less (4 X / 3 Y against 6 X / 4 Z) takes Y."""
    import report
    from store import Store
    row = lambda cam, tr, k, cow: (cam, tr, 100.0 + 60 * k, "confirmed", cow, 0.9, 0.2, 0.9, 0.1, "lying", "none", None, 0.5, 100)
    with tempfile.TemporaryDirectory() as d:
        store = Store(os.path.join(d, "s.sqlite"))
        for tr, cam, cow, n in (("a1", "cam1", "X", 4), ("a2", "cam2", "Y", 3),      # cow 8
                                ("b2", "cam2", "X", 6), ("b1", "cam1", "Z", 4)):     # cow 6
            for k in range(n):
                store.burst(row(cam, tr, k, cow))
        store.link_tracks(150.0, "a2", "a1")
        store.link_tracks(150.0, "b1", "b2")
        tm = report.track_map(store)
        assert tm["a1"] == tm["a2"] == "Y" and tm["b1"] == tm["b2"] == "X"


def test_claims_hold_a_cow_against_a_neighbours_group_on_another_camera():
    """Cow A confirmed on cam2's track; cam1's track of her neighbour, never seen with it (another camera), whose
    joined group holds a cam1 track alive beside A's group's cam1 track: two cows - A is held there too."""
    import pipeline
    from store import Store
    a, b = np.eye(16)[0], np.eye(16)[2]
    with tempfile.TemporaryDirectory() as d:
        store = Store(os.path.join(d, "s.sqlite"))
        cfg = _cfg()
        cfg["identity"]["claim_s"] = 120.0                                 # off by default
        shared = pipeline.SharedGallery(_gallery(d, {"A": a, "B": b}), store, cfg, 1000.0)
        shared.groups = lambda x, y: {x, y} == {"g-A", "g-n"}        # the linker: two groups, two cows
        out = lambda v: {"fingerprint": v, "quality_max": 0.5, "quality_mean": 0.5}
        assert shared.decide(out(_unit(a)), 0.05, 1000.0, "g-A")["cow"] == "A"
        assert shared.decide(out(_unit(a * 0.9 + b * 0.25)), 0.05, 1010.0, "g-n")["cow"] != "A"
        assert shared.decide(out(_unit(a)), 0.05, 1020.0, "g-other")["cow"] == "A"   # not known apart: may be her


def test_linker_two_cows_by_their_groups():
    """Two joined groups with tracks of one camera alive at the same time are two cows; one group is one cow."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    box = lambda x: [x - 0.03, 0.45, x + 0.03, 0.5]
    cfg = _cfg()
    cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("a", "b")]
    cfg["mct"].update(link_rule="llr", link_dist=160.0, link_min_s=5)
    lk = mct.TrackletLinker(cfg)
    for k in range(60):
        lk.update_all(float(k), {"a": [{"box": box(0.3), "track": "a1"}, {"box": box(0.7), "track": "a2"}],
                                 "b": [{"box": box(0.3), "track": "b1"}, {"box": box(0.7), "track": "b2"}]})
    assert lk.root("a1") == lk.root("b1") and lk.root("a2") == lk.root("b2")
    assert lk.two_cows("b1", "b2") and lk.two_cows("a1", "b2")            # b2's group holds a2, alive beside a1
    assert not lk.two_cows("a1", "b1")


def test_a_camera_stopped_by_an_error_is_said_and_frees_the_others(monkeypatch, capsys):
    """An error in one camera's work ends that camera only (Lockstep lets the others on) - and is kept with how far
    its recording got, for herd.py trial to say beside the score instead of scoring a shorter recording silently."""
    import threading
    import pipeline

    class Cam:
        def __init__(self, cid, bad_at=None):
            self.id, self.bad_at = cid, bad_at

        def push(self, ts, img):
            pass

        def step(self, ts):
            if self.bad_at is not None and ts >= self.bad_at:
                raise KeyError("boom")

    monkeypatch.setattr(pipeline, "frames_from", lambda url, start: ((100.0 + i, None) for i in range(10)))
    lock = pipeline.Lockstep({"cam3": 100.0, "cam4": 100.0})
    ended = {}
    th = [threading.Thread(target=pipeline.run_file, args=(cam, "x.mp4", 100.0), kwargs={"lockstep": lock, "ended": ended})
          for cam in (Cam("cam3", bad_at=103.0), Cam("cam4"))]
    for t in th:
        t.start()
    for t in th:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in th)                   # cam4 did not wait for cam3 for ever
    assert ended["cam3"][0] == 3.0 and "KeyError" in ended["cam3"][1]
    assert ended["cam4"] == (9.0, None)
    out = capsys.readouterr()
    assert "[cam3] !! stopped at 0:03" in out.out and "boom" in out.err


def _walker_scene(walker_size):
    """23 Oct cam2 (its boxes): cow 23 stands still; cow 13 walks up, their boxes run into one, cow 13 stands in front
    of her for 10 s and walks on. -> [(t, gids)], the still cow's gid, the walker's."""
    import mct
    cfg = _cfg()
    cfg["mct"]["enabled"] = False
    cfg["tracker"]["kalman"] = True
    cfg["mct"]["walker_size"] = walker_size
    gt = mct.GlobalTracker(cfg)
    still = [0.739, 0.215, 0.792, 0.327]                                       # h 0.112
    walker = lambda t: [0.436 + 0.03 * (t - 50), 0.209, 0.556 + 0.03 * (t - 50), 0.363]   # h 0.154, 0.2 h a second
    front = [0.73, 0.211, 0.817, 0.347]                                       # the walker's box in front of her
    log = []
    for t in range(75):
        if t < 50:
            dets = [still]
        elif t <= 57:
            dets = [still, walker(t)]
        elif t == 58:                                   # she reaches her: the still cow's box swells with the walker
            dets = [walker(t), [0.735, 0.212, 0.812, 0.352]]
        elif t <= 69:                                   # one box, the walker's size, hiding the still cow
            dets = [front]
        else:                                           # the walker goes on; the still cow shows again
            dets = [[front[0] + 0.03 * (t - 69), front[1], front[2] + 0.03 * (t - 69), front[3]], still]
        log.append((t, gt.update("c1", float(t), [{"box": b, "emb": None} for b in dets])))
    return log, log[0][1][0], log[50][1][1]


def test_walker_takes_her_box_back_from_a_still_cows_track():
    """[mct] walker_size: the still cow's track (one size for minutes) must not take the walker's box when their
    boxes run into one - the walker's track, lost a second, has it by its speed, and the still cow's track waits at
    her place and takes her back when she shows again. Off, the still track keeps the walker and the two swap."""
    log, still, walker = _walker_scene(0.2)
    at = dict(log)
    assert all(at[t] == [walker] for t in range(59, 70))
    assert all(at[t] == [walker, still] for t in range(71, 75))
    log, still, walker = _walker_scene(0.0)
    at = dict(log)
    assert at[60] == [still]                            # off: the still cow's track follows the walker
    assert at[73] == [still, walker]                    # ... and the two cows end swapped


def _holes_linker(**mct_over):
    """Two cameras on one floor (the same mapping: a frame's x 0-1 is 0-1000 cm), a's mask x < 0.5, b's x > 0.6 - a hole
    between them, 0.5-0.6; b tracks only x > 0.3. Tracks given."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    cfg = _cfg()
    left, right = [[0, 0], [0.5, 0], [0.5, 1], [0, 1]], [[0.6, 0], [1, 0], [1, 1], [0.6, 1]]
    cfg["cameras"] = [{"id": "a", "mask": left, "floor_points": pts},
                      {"id": "b", "mask": right, "floor_points": pts, "tracking_mask": [[0.3, 0], [1, 0], [1, 1], [0.3, 1]]}]
    cfg["mct"].update(link_rule="llr", link_dist=160.0, link_min_s=5, neighbours=[["a", "b"]], **mct_over)
    return mct.TrackletLinker(cfg)


def test_a_cow_between_two_masks_is_counted_by_one_camera():
    """[mct] count_holes: a cow in the strip neither mask holds is counted by exactly one camera - joined, the one
    whose box of her is bigger; not joined, hers when the other camera counts no cow near her; never two cameras
    for one cow, and floor only her camera tracks, left out of its mask, stays uncounted."""
    box = lambda x, w=0.04: [x - w / 2, 0.45, x + w / 2, 0.55]
    lk = _holes_linker()
    for k in range(30):                    # one cow in the hole, both cameras on her: joined, b's box the bigger
        lk.update_all(float(k), {"a": [{"box": box(0.55), "track": "a1"}], "b": [{"box": box(0.55, 0.06), "track": "b1"}]})
    assert lk.root("a1") == lk.root("b1")
    assert lk.count_last == {"a": [False], "b": [True]}
    # in a's mask: a counts her, b (outside its own) does not
    lk.update_all(30.0, {"a": [{"box": box(0.45), "track": "a1"}], "b": [{"box": box(0.45, 0.06), "track": "b1"}]})
    assert lk.count_last == {"a": [True], "b": [False]}
    # a cow in the hole only a sees (b misses her) - a counts her; a cow b counts in its mask 4.3 m off (beyond
    # count_dist, 2.5 x link_dist) is no reason not to
    lk2 = _holes_linker()
    lk2.update_all(0.0, {"a": [{"box": box(0.55), "track": "a9"}], "b": [{"box": box(0.98), "track": "b9"}]})
    assert lk2.count_last == {"a": [True], "b": [True]}
    # not joined (one second), b's box of her in b's mask near her: b counts her, a does not
    lk2.update_all(1.0, {"a": [{"box": box(0.58), "track": "a8"}], "b": [{"box": box(0.62), "track": "b8"}]})
    assert lk2.count_last == {"a": [False], "b": [True]}
    # floor b does not track (x < 0.3, out of a's mask? no: a's mask holds it) - a cow at 0.2 is a's anyway;
    # a cow outside a's mask where b tracks nothing either is left out
    lk3 = _holes_linker()
    lk3.cam_cfg["a"] = dict(lk3.cam_cfg["a"], mask=[[0, 0], [0.1, 0], [0.1, 1], [0, 1]])
    lk3.masks["a"] = lk3.cam_cfg["a"]["mask"]
    lk3.update_all(0.0, {"a": [{"box": box(0.15), "track": "a7"}], "b": []})
    assert lk3.count_last["a"] == [False]                # 1.5 m: b tracks from 3 m on (a cell's margin: 2 m)
    # off: the masks alone
    lk4 = _holes_linker(count_holes=False)
    lk4.update_all(0.0, {"a": [{"box": box(0.55), "track": "a9"}], "b": [{"box": box(0.98), "track": "b9"}]})
    assert lk4.count_last == {"a": [False], "b": [True]}


def test_camera_writes_the_cow_the_tracker_says_it_counts_in_a_hole():
    """pipeline: a box outside the camera's mask is written when the tracker says this camera counts her (a cow in
    no camera's mask, [mct] count_holes) - and kept out of the gallery's "counted by two cameras at once"."""
    import pipeline
    from store import Store
    cfg = _mct_cfg([("cam1", {"mask": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]],
                              "tracking_mask": [[0, 0], [1, 0], [1, 1], [0, 1]]})], enabled=True)
    cfg["cameras"] = [dict(c, min_box_pct=0.0, min_box_side_px=0) for c in cfg["cameras"]]

    class Glob:                      # the linker's answers: two tracks, the one outside the mask counted here
        def update(self, cam, ts, dets):
            return ["t-in", "t-hole"][:len(dets)]

        def raw(self, cam, ts):
            return ["t-in", "t-hole"]

        def counts(self, cam, ts):
            return [True, True]

        def track_at(self, cam, ts, box):
            return None

    with tempfile.TemporaryDirectory() as d:
        store = Store(os.path.join(d, "s.sqlite"))
        shared = pipeline.SharedGallery(_gallery(d, {}), store, cfg, 0.0)
        seen = []
        shared.counted = lambda cam, ts, tracks: seen.append(list(tracks))
        models = _FakeModels()
        cam = pipeline.Camera(cfg["cameras"][0], 0, 1, cfg, models, shared, store, 0.0)
        cam.glob = Glob()
        models.boxes = [_box(0.3), _box(0.75)]
        models.ids = {0.3: _unit(np.ones(8)), 0.75: _unit(np.arange(8.0) + 1)}
        cam.second(0.0, np.zeros((64, 64, 3), np.uint8))
        rows = store.query("SELECT track FROM seconds ORDER BY x1")
        assert [r[0] for r in rows] == ["t-in", "t-hole"]
        assert seen == [["t-in"]] and cam._hole[0] == {"t-hole"}


def test_trial_scores_a_cow_counted_outside_the_mask_and_says_who_counted_none():
    """A box of yours outside the camera's mask is scored there when the camera counted her (a cow between two
    masks, [mct] count_holes); a cow of yours where the camera tracks that no camera counted is said."""
    import trial
    from store import Store
    with tempfile.TemporaryDirectory() as d:
        st = os.path.join(d, "s.sqlite")
        s = Store(st)
        s.seconds([("cam1", "t1", float(t), 0.1, 0.4, 0.3, 0.6, "lying", "none", 0.9) for t in range(100, 111)] +
                  [("cam1", "t2", float(t), 0.85, 0.4, 0.95, 0.6, "lying", "none", 0.9) for t in range(100, 111)])
        for tr, cow in (("t1", "P1"), ("t2", "P2")):
            for k in range(3):
                s.burst(("cam1", tr, 100.0 + k, "confirmed", cow, 0.9, 0.2, 0.9, 0.1, "lying", "none", None, 0.5, 100))
        boxes = os.path.join(d, "boxes")
        os.makedirs(boxes)
        frames = [{"file": f"cam1/{t}.jpg", "cam": "cam1", "ts": float(t), "w": 1920, "h": 1080} for t in (100, 105, 110)]
        json.dump({"frames": frames}, open(os.path.join(boxes, "frames.json"), "w"))
        # 4 in the mask, 7 outside it and counted (t2), 9 outside it where the camera tracks - counted by none
        lab = {"boxes": [[0.1, 0.4, 0.3, 0.6, "4"], [0.85, 0.4, 0.95, 0.6, "7"], [0.6, 0.7, 0.7, 0.9, "9"]], "status": "done"}
        labels = os.path.join(d, "labels.json")
        json.dump({"frames": {f["file"]: lab for f in frames}}, open(labels, "w"))
        cfg = _cfg()
        cfg["cameras"] = [{"id": "cam1", "mask": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]],
                           "tracking_mask": [[0, 0], [1, 0], [1, 1], [0, 1]]}]
        sc = trial.score(st, cfg, boxes, labels)
        a = sc["all"]
        assert a["your_boxes"] == 6 and a["found_with_a_cow"] == 6 and abs(a["idf1"] - 1.0) < 1e-9
        assert sc["counted_by_none"] == {"moments": 9, "none": 3, "cows": {"9": 3}}
        k = a["counts"]
        assert (k["idtp"], k["idfp"], k["idfn"]) == (6, 0, 0) and k["dataset"] == {"idtp": 6, "idfp": 0, "idfn": 0,
                                                                                   "your_boxes": 6}
        # one of your boxes given the other cow's name, one not found: IDFP and IDFN by their kinds
        labels2 = os.path.join(d, "labels2.json")
        lab2 = {"boxes": [[0.1, 0.4, 0.3, 0.6, "4"], [0.85, 0.4, 0.95, 0.6, "7"], [0.3, 0.1, 0.4, 0.2, "8"]],
                "status": "done"}
        lab_w = {"boxes": [[0.1, 0.4, 0.3, 0.6, "7"], [0.85, 0.4, 0.95, 0.6, "7"]], "status": "done"}
        json.dump({"frames": {frames[0]["file"]: lab_w, frames[1]["file"]: lab2, frames[2]["file"]: lab2}},
                  open(labels2, "w"))
        cfg["cameras"] = [{"id": "cam1"}]
        sc = trial.score(st, cfg, boxes, labels2)
        k = sc["cameras"]["cam1"]["counts"]
        # 8 boxes of yours: "8" never found (2), "7" on P1 once (the name P1 holds is your 4's): wrong
        assert k["dataset"]["idtp"] == 8 and k["idfn_by"]["not_found"] == 2 and k["idfn_by"]["wrong_name"] == 1
        assert k["idtp"] == 5 and k["idfp"] == k["idfp_by"]["wrong_name"] == 1 and k["idfn"] == 3
        assert abs(sc["cameras"]["cam1"]["idf1"] - 2 * 5 / (2 * 5 + 1 + 3)) < 1e-9
        trial.print_counts(sc)


def test_trial_pairs_two_cameras_frames_by_their_file_time_whatever_the_time_offset():
    """A camera with time_offset_s 2.8: its boxes are looked up 2.8 s later in the run, but your frames of one moment
    (one file time on both cameras) are still one moment of the cow on two cameras."""
    import trial
    from store import Store
    with tempfile.TemporaryDirectory() as d:
        st = os.path.join(d, "s.sqlite")
        s = Store(st)
        s.seconds([("cam1", "a", float(t), 0.1, 0.4, 0.3, 0.6, "standing", "none", 0.1) for t in range(100, 116)] +
                  [("cam2", "b", float(t), 0.5, 0.4, 0.7, 0.6, "standing", "none", 0.1) for t in range(100, 116)])
        for cam, tr in (("cam1", "a"), ("cam2", "b")):
            for k in range(3):
                s.burst((cam, tr, 101.0 + k, "confirmed", "P1", 0.9, 0.2, 0.9, 0.1, "standing", "none", None, 0.5, 100))
        boxes = os.path.join(d, "boxes")
        os.makedirs(boxes)
        frames = [{"file": f"{c}/{t}.jpg", "cam": c, "ts": float(t), "w": 1920, "h": 1080}
                  for c in ("cam1", "cam2") for t in (100, 105, 110)]
        json.dump({"frames": frames}, open(os.path.join(boxes, "frames.json"), "w"))
        box = {"cam1": [0.1, 0.4, 0.3, 0.6, "4"], "cam2": [0.5, 0.4, 0.7, 0.6, "4"]}
        labels = os.path.join(d, "labels.json")
        json.dump({"frames": {f["file"]: {"boxes": [box[f["cam"]]], "status": "done"} for f in frames}}, open(labels, "w"))
        cfg = _cfg()
        cfg["cameras"] = [{"id": "cam1"}, {"id": "cam2", "time_offset_s": 2.8}]
        sc = trial.score(st, cfg, boxes, labels)
        assert sc["all"]["found_with_a_cow"] == 6
        assert sc["cross_camera"]["moments"] == 3 and sc["cross_camera"]["moments_same_cow"] == 3
        assert sc["cross_camera_moments"]["moments"] == 3 and sc["cross_camera_moments"]["same_cow"] == 3


def test_trial_scores_the_posture_and_activity_you_gave_boxes():
    """The box page's posture / activity (a box's 7th field, with or without a cow id) against what the camera wrote
    at that second: right of found, the confusion, per camera; a box of yours it did not find is said apart."""
    import trial
    from store import Store
    with tempfile.TemporaryDirectory() as d:
        st = os.path.join(d, "s.sqlite")
        s = Store(st)
        s.seconds([("cam1", "t1", float(t), 0.1, 0.4, 0.3, 0.6, "lying", "feeding", 0.9) for t in range(100, 111)] +
                  [("cam1", "t2", float(t), 0.5, 0.4, 0.7, 0.6, "standing", "none", 0.1) for t in range(100, 111)])
        boxes = os.path.join(d, "boxes")
        os.makedirs(boxes)
        frames = [{"file": f"cam1/{t}.jpg", "cam": "cam1", "ts": float(t), "w": 1920, "h": 1080} for t in (100, 105, 110)]
        json.dump({"frames": frames}, open(os.path.join(boxes, "frames.json"), "w"))
        # rumination: once a burst - t2's burst at 103 ruminating, none of t1's
        s.burst(("cam1", "t2", 103.0, "confirmed", "P2", 0.9, 0.2, 0.9, 0.8, "standing", "none", None, 0.5, 100, 1))
        lab = {"boxes": [[0.1, 0.4, 0.3, 0.6, "4", 0, {"posture": "lying", "activity": "feeding"}],
                         [0.5, 0.4, 0.7, 0.6, "", 0, {"posture": "lying", "activity": "ruminating"}],   # no id: still scored
                         [0.8, 0.1, 0.9, 0.2, "", 0, {"activity": "drinking"}]], "status": "done"}   # not found
        labels = os.path.join(d, "labels.json")
        json.dump({"frames": {f["file"]: lab for f in frames}}, open(labels, "w"))
        cfg = _cfg()
        cfg["cameras"] = [{"id": "cam1"}]
        sc = trial.score(st, cfg, boxes, labels)
        p, a = sc["posture"], sc["activity"]
        assert (p["boxes"], p["right"], p["not_found"]) == (6, 3, 0)
        assert p["confusion"] == {"lying": {"lying": 3, "standing": 3}} and p["cameras"]["cam1"]["share"] == 0.5
        # ruminating is "neither" to the activity head ...
        assert (a["boxes"], a["right"], a["not_found"]) == (6, 6, 3) and a["confusion"]["none"] == {"none": 3}
        # ... and rumination scored against her track's burst nearest the moment (t1: none near)
        r = sc["rumination"]
        assert (r["boxes"], r["right"], r["not_found"]) == (3, 3, 3) and r["confusion"] == {"ruminating": {"ruminating": 3}}
        trial.print_score(sc)


def test_resolution_scores_each_width_on_your_labelled_frames():
    """herd.py resolution: at each width the detector's boxes against yours (by size), posture / activity of the
    crops of your boxes, the nearest named box the same cow, the costs and the cameras they allow."""
    import cv2
    import resolution
    import pipeline
    from PIL import Image

    class Models:                    # sees far cows only at Full HD; posture right when the crop is sharp
        crop_size, margin = 16, 0.1

        def detect_many(self, imgs, **kw):
            out = []
            for im in imgs:
                far = [[0.70, 0.10, 0.74, 0.16]] if im.shape[1] >= 1600 else []
                out.append([[0.1, 0.4, 0.3, 0.8]] + far)
            return out

        def encode(self, crops, **kw):
            return np.stack([c.astype(np.float32).std() + np.zeros(4) for c in crops])

        def frame_heads(self, feats, boxes, with_id=False, **kw):
            n = len(boxes)
            sharp = feats[:, 0] > 20
            pp = np.where(sharp[:, None], [[0.1, 0.9]], [[0.9, 0.1]])
            pa = np.tile([0.1, 0.1, 0.8], (n, 1))
            ids = np.array([[1.0, 0, 0] if b[0] < 0.5 else [0, 1.0, 0] for b in boxes]) + 0.01
            return pp, pa, ids

        def burst(self, *a, **kw):
            return {}

    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "frames", "cam1"))
        frames, labels = [], {}
        rng = np.random.default_rng(1)
        for k in range(4):
            f = f"frames/cam1/{k}.jpg"
            Image.fromarray(rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)).save(os.path.join(d, f))
            frames.append({"file": f, "cam": "cam1", "ts": 100.0 + 10 * k, "w": 1920, "h": 1080, "boxes": []})
            labels[f] = {"status": "done", "boxes": [[0.1, 0.4, 0.3, 0.8, "7", 0, {"posture": "lying", "activity": "none"}],
                                                     [0.70, 0.10, 0.74, 0.16, "9", 0, {"posture": "lying"}]]}
        json.dump({"frames": frames}, open(os.path.join(d, "frames.json"), "w"))
        json.dump({"frames": labels}, open(os.path.join(d, "labels.json"), "w"))
        cfg = _cfg()
        cfg["cameras"] = [{"id": "cam1"}]
        fr = resolution.labelled_frames(d, os.path.join(d, "labels.json"))
        assert len(fr) == 4 and fr[0]["boxes"][0][1] == "7"
        m = Models()
        hi, lo = resolution.one_width(m, fr, 1920, {}), resolution.one_width(m, fr, 800, {})
        assert hi["detector"]["recall"] == 1.0 and lo["detector"]["recall"] == 0.5
        assert lo["detector"]["recall_by_size"] == {"far": 0.0, "near": 1.0}
        assert hi["posture"]["boxes"] == 8 and hi["identity"]["all"] == 1.0 and hi["identity"]["questions"] == 8
        assert set(hi["ms"]) >= {"detector_frame", "crop", "encode_crop", "heads_box", "resize_from_full_hd"}
        c = resolution.capacity(dict(hi, width=1920), cfg, 2.0, 50.0, 8, 16.0, 16 / 9)
        assert c["cameras"] == min(c["cameras_by_gpu"], c["cameras_by_ram"]) and c["ring_buffer_mb"] > 1400
        assert "| 1920 |" in resolution.table([dict(hi, capacity=c)])
        # crop-size policies: a fixed side for every cow, or the box's own pixels
        imgs = [resolution.at_width(resolution.cv2_rgb(f["path"]), 1920) for f in fr]
        cp = resolution.crop_policies(m, fr, imgs, ["16", "8", "native"])
        assert set(cp) == {"16", "8", "native"} and cp["16"]["patches_vs_full"] == 1.0
        assert cp["8"]["patches_vs_full"] == 0.25 and cp["8"]["sides"] == {8: 8}
        assert cp["16"]["identity"]["all"] == 1.0 and "| 1920 | 8 |" in resolution.crop_table({1920: cp})
        big = np.zeros((1080, 1920, 3), np.uint8)
        assert resolution.crop_side("native", big, [0.70, 0.10, 0.74, 0.16], 0.1) == 112      # 78 px: up to 112
        assert resolution.crop_side("native", big, [0.10, 0.40, 0.20, 0.60], 0.1) == 224      # 259 px: down to 224
        assert resolution.crop_side("native", big, [0.10, 0.40, 0.18, 0.55], 0.1) == 196      # 194 px: its own


def test_burst_takes_burst_fps_frames_a_second():
    """[sampling] burst_fps: a burst keeps that many of the stream's frames a second, evenly; at the stream's rate
    or more (or 0) all of them."""
    import pipeline
    frames = [(100.0 + k / 25.0, k) for k in range(175)]                     # 7 s at 25 fps
    assert len(pipeline.thin_frames(frames, 25.0)) == 175 and len(pipeline.thin_frames(frames, 0)) == 175
    half = pipeline.thin_frames(frames, 12.5)
    assert len(half) == 88 and all(abs((b[0] - a[0]) - 0.08) < 1e-6 for a, b in zip(half, half[1:]))
    assert len(pipeline.thin_frames(frames, 8.0)) == 56


def test_collect_groups_two_cameras_cows_by_place_and_names_one_cow_at_a_time():
    """collect.py: two cameras each see cows A and B side by side 2 m apart for a minute; their tracks are grouped by
    where they stood (each the other's nearest, the next far), never two tracks one camera saw at once; each group
    named by its bursts - B's bursts mostly say A on one camera, but A's group holds A then: B gets B."""
    import collect
    import report
    from store import Store
    fp = [[0, 0, 0, 0], [1, 0, 1000, 0], [0, 1, 0, 1000], [1, 1, 1000, 1000]]       # frame 0-1 -> floor cm
    cfg = _cfg()
    cfg["cameras"] = [{"id": "cam1", "floor_points": fp}, {"id": "cam2", "floor_points": fp}]
    with tempfile.TemporaryDirectory() as d:
        s = Store(os.path.join(d, "s.sqlite"))
        rows = []
        for t in range(100, 160):
            for cam, (ta, tb), dx in (("cam1", ("c1-a", "c1-b"), 0.0), ("cam2", ("c2-a", "c2-b"), 0.004)):
                rows.append((cam, ta, float(t), 0.30 + dx, 0.30, 0.40 + dx, 0.50, "standing", "none", 0.0))   # A ~ (3.5 m, 5 m)
                rows.append((cam, tb, float(t), 0.50 + dx, 0.30, 0.60 + dx, 0.50, "standing", "none", 0.0))   # B 2 m on
        s.seconds(rows)
        for tr, cows in (("c1-a", "AAAB"), ("c2-a", "AAA"), ("c1-b", "BBB"), ("c2-b", "AAB")):
            for k, cow in enumerate(cows):
                s.burst(("cam1" if tr.startswith("c1") else "cam2", tr, 100.0 + 10 * k, "confirmed", cow, 0.9, 0.2, 0.9,
                         0.1, "standing", "none", None, 0.5, 100))
        groups, names = collect.collect(s, cfg)
        assert sorted(sorted(g) for g in groups) == [["c1-a", "c2-a"], ["c1-b", "c2-b"]]
        assert names == {"c1-a": "A", "c2-a": "A", "c1-b": "B", "c2-b": "B"}
        collect.write(s, groups, names)
        assert report.track_map(s) == names and len(s.track_roots()) == 2           # the reports follow
        # the encoder's vectors kept (burst_fp.frames): two cameras' tracks of one cow alike - the same groups
        rng = np.random.default_rng(5)
        look = {"a": rng.normal(size=16), "b": rng.normal(size=16)}
        for tr in ("c1-a", "c2-a", "c1-b", "c2-b"):
            s.burst_fp("cam1" if tr.startswith("c1") else "cam2", tr, 100.0, np.zeros(8),
                       frames=look[tr[-1]] + 0.05 * rng.normal(size=16))
        assert sorted(sorted(g) for g in collect.collect(s, cfg)[0]) == [["c1-a", "c2-a"], ["c1-b", "c2-b"]]
        assert set(collect.looks(s, {t: "cam1" if t.startswith("c1") else "cam2" for t in ("c1-a", "c2-a", "c1-b", "c2-b")})) == set(("c1-a", "c2-a", "c1-b", "c2-b"))


def test_store_keeps_burst_fingerprints():
    """[store] keep_fingerprints: a burst's fingerprint kept as float16 beside it, read back as float32."""
    from store import Store
    with tempfile.TemporaryDirectory() as d:
        s = Store(os.path.join(d, "s.sqlite"))
        v = np.linspace(-1, 1, 256).astype(np.float32)
        s.burst_fp("cam1", "t1", 100.0, v, 0.7, frames=v[:64])
        (cam, tr, ts, q, f), = s.burst_fps()
        assert (cam, tr, ts, q) == ("cam1", "t1", 100.0, 0.7) and f.dtype == np.float32 and np.abs(f - v).max() < 1e-3
        (_, _, _, _, f, fr), = s.burst_fps(frames=True)
        assert fr.shape == (64,) and np.abs(fr - v[:64]).max() < 1e-3


def _proj_cam(cid, C, look_deg, down_deg, f=1.1, ar=16 / 9):
    """A pinhole camera at C (cm) looking along look_deg on the floor, down_deg below the horizon: its proj_mat."""
    a, t = np.radians(look_deg), np.radians(down_deg)
    fwd = np.array([np.cos(a) * np.cos(t), np.sin(a) * np.cos(t), -np.sin(t)])
    right = np.array([np.sin(a), -np.cos(a), 0.0])
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    K = np.array([[f / ar, 0, 0.5], [0, f, 0.5], [0, 0, 1.0]])
    return {"id": cid, "mask": [], "proj_mat": (K @ np.c_[R, -R @ np.asarray(C, float)]).tolist(),
            "proj_size": [1.0, 1.0], "aspect": ar}


def _box_of(cam, X, Y, z=72.0, half=(0.03, 0.05)):
    P = np.asarray(cam["proj_mat"])
    q = P @ [X, Y, z, 1.0]
    u, v = q[0] / q[2], q[1] / q[2]
    return [u - half[0], v - half[1], u + half[0], v + half[1]]


def test_height_sigma_stretches_a_far_cows_point_along_the_cameras_view():
    """link_height_sigma: a cow's box centre is put on the floor at an assumed height; seen from far and low, 10 cm of
    height is ctg(angle) x 10 cm of floor along the camera's view (the barn's corner cameras: ~56 cm). So 2 m off
    along that view far away is still one cow; 2 m off across it, or near the camera, is not."""
    import mct
    cam = _proj_cam("a", (0.0, 0.0, 400.0), 0.0, 20.0)              # looking along +X
    cfg = _cfg()
    cfg["cameras"] = [cam, _proj_cam("b", (2000.0, 0.0, 400.0), 180.0, 20.0)]
    cfg["mct"].update(link_rule="llr", link_sigma=40.0, link_height_sigma=20.0)
    lk = mct.TrackletLinker(cfg)
    (far,), (near,) = lk._points("a", [{"box": _box_of(cam, 1800.0, 0.0)}]), lk._points("a", [{"box": _box_of(cam, 600.0, 0.0)}])
    w, v = np.linalg.eigh(far[3])
    assert abs(v[0, -1]) > 0.99                                     # the long axis along the view (X)
    ctg = 1800.0 / (400.0 - 72.0)                                    # the ray's slope at the cow
    assert 0.8 * 20 * ctg < np.sqrt(w[-1]) < 1.2 * np.hypot(20 * ctg, lk.sigma / np.sqrt(2))
    assert np.sqrt(np.linalg.eigvalsh(near[3])[-1]) < 0.5 * np.sqrt(w[-1])
    other = lambda p, dx, dy: ((p[0][0] + dx, p[0][1] + dy), (p[1][0] + dx, p[1][1] + dy), p[2],
                               np.eye(2) * lk.sigma ** 2 / 2)
    llr = lambda p, dx, dy: float(lk._llr_cov("a", "b", [p], [other(p, dx, dy)])[0, 0])
    assert llr(far, 200.0, 0.0) > 0 > llr(far, 0.0, 200.0)          # along the view: one cow; across: not
    assert llr(near, 200.0, 0.0) < 0                                 # near the camera: not either
    flat = mct.TrackletLinker(dict(cfg, mct=dict(cfg["mct"], link_height_sigma=0.0)))
    assert not flat.px and float(flat._llr(np.array([[200.0]]))[0, 0]) < 0
    # floor_points put both heights on one point: no ellipse from the height
    fp = dict(cfg, cameras=[{"id": "a", "mask": [], "floor_points": [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000],
                                                                      [0, 1, 0, 1000]]}])
    (p,) = mct.TrackletLinker(fp)._points("a", [{"box": [0.4, 0.4, 0.5, 0.5]}])
    assert np.allclose(p[3], np.eye(2) * lk.sigma ** 2 / 2)


def test_edge_weight_discounts_a_box_cut_by_the_frame():
    """link_edge_weight: a box the frame's edge cuts has its centre off the cow's - its second's evidence counts
    that much (0: nothing); a whole box's counts in full."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    ev = {}
    for wgt in (1.0, 0.25, 0.0):
        for name, bbox in (("whole", [0.90, 0.40, 0.98, 0.50]), ("cut", [0.92, 0.40, 1.0, 0.50])):
            cfg = _cfg()
            cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("a", "b")]
            cfg["mct"].update(link_rule="llr", link_dist=160.0, link_edge_weight=wgt)
            lk = mct.TrackletLinker(cfg)
            lk.update_all(0.0, {"a": [{"box": [0.5, 0.4, 0.58, 0.5]}], "b": [{"box": bbox}]})
            ev[(wgt, name)] = next(iter(lk.ev[next(iter(lk.ev))].values()))
    assert ev[(1.0, "cut")] != 0 and np.isclose(ev[(1.0, "cut")], ev[(1.0, "whole")], rtol=1e-3)
    assert np.isclose(ev[(0.25, "cut")], 0.25 * ev[(1.0, "cut")]) and ev[(0.0, "cut")] == 0
    assert ev[(0.25, "whole")] == ev[(1.0, "whole")]


def test_link_points_take_a_hidden_or_cut_cow_from_her_back():
    """link_points: a cow whose lower part a nearer cow's box covers, or the frame's edge cuts, has her box centre
    off hers - so far along the camera's view her centre ray misses her by metres; the box's top edge (her back)
    taken to the back's height still finds her. A whole box keeps its centre."""
    import mct
    cam = _proj_cam("a", (0.0, 0.0, 400.0), 0.0, 20.0)
    P = np.asarray(cam["proj_mat"])
    pix = lambda X, Y, z: (lambda q: (q[0] / q[2], q[1] / q[2]))(P @ [X, Y, z, 1.0])
    X, Y = 1500.0, 0.0
    top, mid = pix(X - 60, Y, 150.0), pix(X, Y, 90.0)          # her back's far line, her centre
    hidden = [mid[0] - 0.03, top[1], mid[0] + 0.03, mid[1] + 0.004]   # her lower part not in the box
    whole = [mid[0] - 0.03, top[1], mid[0] + 0.03, 2 * mid[1] - top[1]]
    nearer = [mid[0] - 0.05, mid[1] - 0.01, mid[0] + 0.05, mid[1] + 0.12]
    cfg = _cfg()
    cfg["cameras"] = [cam]
    cfg["mct"].update(link_rule="llr", link_points={"hidden": ["top", 140, 150], "cut_side": ["top", 140, 150]})
    lk = mct.TrackletLinker(cfg)
    plain = mct.TrackletLinker(dict(cfg, mct=dict(cfg["mct"], link_points={})))
    ds = [{"box": hidden, "p_lying": 0.0}, {"box": nearer, "p_lying": 0.0}]
    assert lk._kind(hidden, ds) == "hidden" and lk._kind(nearer, ds) == "clean"
    off = lambda p: float(np.hypot(p[1][0] - X, p[1][1] - Y))       # the standing point
    assert off(lk._points("a", ds)[0]) < 80 < off(plain._points("a", ds)[0])
    assert lk._points("a", [{"box": whole}])[0][:2] == plain._points("a", [{"box": whole}])[0][:2]
    cut = [0.0, 0.40, 0.06, 0.55]
    assert lk._kind(cut, [{"box": cut}]) == "cut_side" and lk._kind([0.4, 0.5, 0.5, 1.0], []) == "cut_bottom"
    # a camera calibrated by floor_points only has one plane: the edges change nothing there
    fp = dict(cfg, cameras=[{"id": "a", "mask": [], "floor_points": [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000],
                                                                      [0, 1, 0, 1000]]}])
    a, b = mct.TrackletLinker(fp), mct.TrackletLinker(dict(fp, mct=dict(fp["mct"], link_points={})))
    assert a._points("a", ds)[0][:2] == b._points("a", ds)[0][:2]


def test_group_veto_a_third_camera_that_saw_the_two_cows_apart():
    """link_group_veto: cam1's track is one cow with cam3's (joined); cam2's track lands on cam1's cow's place, but cam3
    sees cam2's cow 5 m from its own all along - the third camera vetoes cam1 = cam2. Without it they are joined."""
    import mct
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    here, there = [0.28, 0.45, 0.32, 0.50], [0.78, 0.45, 0.82, 0.50]     # 300 and 800 cm along x
    joined = {}
    for veto in (0.0, 30.0):
        cfg = _cfg()
        cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("cam1", "cam2", "cam3")]
        cfg["mct"].update(link_rule="llr", link_dist=160.0, link_min_s=3, link_llr=20.0, link_group_veto=veto)
        lk = mct.TrackletLinker(cfg)
        # first cam1 and cam3 alone: the cow at `here` on both - joined
        for k in range(30):
            lk.update_all(float(k), {"cam1": [{"box": here, "track": "c1"}], "cam3": [{"box": here, "track": "c3"},
                                                                                      {"box": there, "track": "c3b"}]})
        assert lk.root("c1") == lk.root("c3")
        # then cam2 comes in with a track whose cow is at `here` for cam1 - and cam3 says it is the cow `there`
        lk.floor["cam2"] = lambda b, pl=0.5, **k: (300.0, 500.0)         # cam2 puts its cow next to cam1's
        lk.recent[lk._key("c3", "c2")] = (-200.0, 30.0)                  # cam3 saw c2's cow far from its own
        lk.life["c2"] = ("cam2", 30.0, 30.0)
        for k in range(30, 70):
            lk.update_all(float(k), {"cam1": [{"box": here, "track": "c1"}], "cam2": [{"box": here, "track": "c2"}]})
        joined[veto] = lk.root("c1") == lk.root("c2")
        if veto:
            assert lk._cross("c1", "c2", 69.0) < -veto and lk.stats["link_group_veto"] > 0
    assert joined == {0.0: True, 30.0: False}


def test_priority_zone_low_discounts_a_cameras_evidence_there():
    """[[priority_zones]]: where a zone puts a camera "low", its boxes' evidence with the other cameras counts
    link_zone_low; "high", no zone, or a cow outside it count in full. "low" wins where two zones overlap."""
    import mct
    from common import PriorityZones
    pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
    rail = {"name": "rail", "floor": [[0, 0], [1000, 0], [1000, 300], [0, 300]], "cameras": {"a": "low", "b": "high"}}
    ev = {}
    for zones in ("none", "rail"):
        for where, box in (("in", [0.45, 0.10, 0.55, 0.20]), ("out", [0.45, 0.60, 0.55, 0.70])):
            cfg = _cfg()
            cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("a", "b")]
            cfg["mct"].update(link_rule="llr", link_dist=160.0, link_zone_low=0.25)
            cfg["priority_zones"] = [rail] if zones == "rail" else []
            lk = mct.TrackletLinker(cfg)
            lk.update_all(0.0, {"a": [{"box": box}], "b": [{"box": box}]})
            ev[(zones, where)] = next(iter(lk.ev[next(iter(lk.ev))].values()))
    assert ev[("none", "in")] > 0 and np.isclose(ev[("rail", "in")], 0.25 * ev[("none", "in")])
    assert ev[("rail", "out")] == ev[("none", "out")]
    both = PriorityZones({"cameras": [], "mct": {}, "priority_zones": [rail, dict(rail, cameras={"a": "high"})]})
    assert both.level("a", (500, 100)) == "low" and both.level("b", (500, 100)) == "high"
