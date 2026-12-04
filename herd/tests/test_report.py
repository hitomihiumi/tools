"""Store -> per-cow days -> 3-day CSV -> alerts -> vet verdicts, on 10 synthetic
days of three cows and one track nobody was identified on. On the last day
cow B lies far more and cow C ruminates far less; cow A stays normal."""
import copy
import csv
import datetime as dt
import os
import random
import tempfile

import _paths  # noqa: F401
import report
from common import load_config
from store import Store


def make(folder):
    cfg = load_config(None)
    cfg["store"]["path"] = os.path.join(folder, "herd.sqlite")
    st = Store(cfg["store"]["path"])
    rng = random.Random(0)
    day0 = dt.datetime(2026, 9, 28, 6, tzinfo=dt.timezone.utc).timestamp()
    cows = {"A": (0.5, 0.35), "B": (0.45, 0.40), "C": (0.55, 0.30)}
    for d in range(10):
        for cow, (lie, rum) in cows.items():
            if d == 9 and cow == "C":
                rum = 0.10
            if d == 9 and cow == "B":
                lie = 0.80
            lie += rng.uniform(-0.03, 0.03)
            rum += rng.uniform(-0.02, 0.02)
            track, t0 = f"cam1-{d}-{cow}", day0 + d * 86400
            rows = []
            for s in range(3 * 3600):
                post = "lying" if s < lie * 3 * 3600 else "standing"
                act = "feeding" if (post == "standing" and s % 3 == 0) else "none"
                rows.append(("cam1", track, t0 + s, .1, .1, .3, .3, post, act, 1.0 if post == "lying" else 0.0))
            # the same cow seen on a second track at the same seconds (a mask edge) must count once
            if cow == "A":
                rows += [("cam2", track + "-dup", t0 + s, .1, .1, .3, .3, "standing", "none", 0.0) for s in range(60)]
                st.burst(("cam2", track + "-dup", t0, "confirmed", "A", .8, .2, .99, 0.1, "standing", "none",
                          None, 0.01, 175))
            st.seconds(rows)
            for m in range(180):
                st.burst(("cam1", track, t0 + m * 60, "confirmed" if m % 4 else "tentative", cow, .8, .2, .99,
                          0.9 if m < rum * 180 else 0.1, "lying", "none", None, 0.01, 175))
        st.seconds([("cam2", f"cam2-{d}-x", day0 + d * 86400 + s, .5, .5, .7, .7, "standing", "none", 0.0)
                    for s in range(600)])
    return cfg, st, (dt.date(2026, 9, 28) + dt.timedelta(days=9)).isoformat()


def test_csv_alerts_verdicts():
    folder = tempfile.mkdtemp()
    cfg, st, last = make(folder)
    path = report.write_period_csv(st, cfg, last, os.path.join(folder, "r.csv"))
    rows = {r["cow_id"]: r for r in csv.DictReader(open(path))}
    assert set(rows) == {"A", "B", "C", "NaN"}
    assert float(rows["A"]["observed_min"]) == 540.0           # 3 days x 3 h, the duplicate seconds once
    assert float(rows["NaN"]["observed_min"]) == 30.0          # 3 days x 600 s nobody was identified on
    a = rows["C"]
    total = sum(float(a[k]) for k in ("feeding_min", "drinking_min", "ruminating_min", "idle_min"))
    assert abs(total - float(a["observed_min"])) < 1.0, total  # every observed minute is in one activity
    alerts = report.compute_alerts(st, cfg, last)
    kinds = {(r[2], r[3]) for r in alerts}
    assert kinds == {("B", "lying_high"), ("C", "rumination_low")}, kinds
    assert len(report.compute_alerts(st, cfg, last)) == 2     # a rerun adds nothing
    report.add_verdict(st, alerts[0][0], True, "checked")
    report.add_verdict(st, alerts[1][0], False)
    stats = {s["kind"]: s for s in report.alert_stats(st)}
    assert sum(s["confirmed"] for s in stats.values()) == 1 and all(s["answered"] == 1 for s in stats.values())


def test_store_from_older_version():
    """A store made while bursts still had a burst_quality column takes new bursts."""
    import sqlite3
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "old.sqlite")
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE bursts (cam TEXT, track TEXT, ts REAL, state TEXT, cow TEXT, sim REAL, "
                   "margin REAL, p REAL, rumination_p REAL, posture TEXT, activity TEXT, lameness REAL, "
                   "quality REAL, n_frames INTEGER, ruminating INTEGER, burst_quality REAL)")
        db.commit()
        db.close()
        st = Store(path)
        st.burst(("cam1", "t1", 1.0, "confirmed", "A", 0.9, 0.2, 0.99, 0.1, "lying", "none", None, 0.5, 175, 0))
        assert st.query("SELECT cow, ruminating, burst_quality FROM bursts") == [("A", 0, None)]


def test_priority_zones_weigh_a_groups_bursts_in_naming():
    """A group joined across two cameras: cam1 (low at the rail, zone_w 0.25) names it B four times, cam2 (high,
    zone_w 2) A twice - A wins (2 x 2 > 4 x 0.25); without weights B would. pipeline.fill_zone_weights puts each
    burst's weight from where its track's box was."""
    import tempfile
    from pipeline import fill_zone_weights
    with tempfile.TemporaryDirectory() as d:
        st = Store(os.path.join(d, "herd.sqlite"))
        pts = [[0, 0, 0, 0], [1, 0, 1000, 0], [1, 1, 1000, 1000], [0, 1, 0, 1000]]
        cfg = copy.deepcopy(load_config(None))                      # load_config(None) is DEFAULTS itself
        cfg["cameras"] = [{"id": c, "mask": [], "floor_points": pts} for c in ("cam1", "cam2")]
        cfg["priority_zones"] = [{"name": "rail", "floor": [[0, 0], [1000, 0], [1000, 300], [0, 300]],
                                  "cameras": {"cam1": "low", "cam2": "high"}}]
        rail, pen = (.45, .10, .55, .20), (.45, .60, .55, .70)
        st.seconds([(c, t, s, *rail, "standing", "none", 0.0) for c, t in (("cam1", "t1"), ("cam2", "t2")) for s in range(300)])
        st.seconds([("cam1", "t3", s, *pen, "standing", "none", 0.0) for s in range(300)])
        for k in range(4):
            st.burst(("cam1", "t1", 10.0 + 60 * k, "confirmed", "B", .8, .2, .99, 0.1, "standing", "none", None, 0.01, 175))
            st.burst(("cam1", "t3", 10.0 + 60 * k, "confirmed", "C", .8, .2, .99, 0.1, "standing", "none", None, 0.01, 175))
        for k in range(2):
            st.burst(("cam2", "t2", 10.0 + 60 * k, "confirmed", "A", .8, .2, .99, 0.1, "standing", "none", None, 0.01, 175))
        st.link_tracks(5.0, "t2", "t1")
        assert report.track_map(st)["t1"] == "B"                     # no weights: the most bursts
        assert fill_zone_weights(st, cfg) == (4, 2)                  # t3 stood in the pen: no zone
        assert sorted(set(st.query("SELECT track, zone_w FROM bursts"))) == [("t1", 0.25), ("t2", 2.0), ("t3", None)]
        tm = report.track_map(st)
        assert tm["t1"] == tm["t2"] == "A" and tm["t3"] == "C"
