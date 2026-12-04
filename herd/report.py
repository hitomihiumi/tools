"""From the store to what the farm sees: who is who, per-cow times, the
3-day CSV, alerts for the vet, and how right those alerts were.

Which cow a track is: the cow most of its confirmed bursts say (at least
two thirds of them), else the track stays unidentified - its time goes to
the NaN row, never to a guessed cow. Seconds of one cow seen on two tracks
at once (a mask edge) count once.

Times per cow and day (farm local time):
  lying, standing                   seconds of the 1 fps path
  feeding, drinking                 seconds of the 1 fps path
  ruminating                        the share of her bursts that say ruminating (and
                                    that she is neither feeding nor drinking),
                                    times her observed minutes (bursts sample
                                    rumination once a minute)
  idle ("did nothing")              the rest: neither feeding, drinking nor ruminating
  lameness                          mean score of her bursts and how many there were
                                    (empty until a lameness head is trained)
  observed                          minutes she was seen at all - cameras do not see
                                    the whole barn, so compare shares, not hours

Alerts compare a cow with herself: her median over the previous days and how
much she normally varies (MAD). Rumination: a drop. Lying: a drop, a rise or
both (alerts.lying_directions) - which way is "worse" is the vet's call.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import os
import statistics
import sys

from common import load_config
from store import Store

FIELDS = ("observed_min", "lying_min", "standing_min", "feeding_min", "drinking_min", "ruminating_min",
          "idle_min", "lying_share", "rumination_share", "lameness_score", "lameness_bursts", "bursts")


def rumination_threshold(cfg):
    """The cut-off calibrated at training (heads.json next to the model): the one
    that keeps the share of ruminating bursts true, since reports sum minutes;
    older models only have the per-burst one; else 0.5."""
    path = os.path.join(os.path.dirname(os.path.abspath(cfg["model"]["checkpoint"] or ".")), "heads.json")
    try:
        h = json.load(open(path, encoding="utf-8"))
        return float(h.get("rumination_threshold_time", h["rumination_threshold"]))
    except (OSError, KeyError, ValueError):
        return 0.5


def day_expr(cfg):
    off = cfg["farm"]["timezone_offset_hours"] * 3600
    return f"date(ts + {off}, 'unixepoch')"


def track_map(store, min_share=0.5, joins=True, lost=None):
    """track -> cow from its confirmed bursts; tracks without a majority are left out.

    min_share 0.5: half of a camera's bursts name her (a tie: the first cow by name) - an unnamed track is all
    missed, a named one right more often than a third of the time is worth its name (eight replays of the barn's
    recording: +1.75 IDF1 on average over 2/3, worst -0.5; GUIDE). The night compares at 2/3 (pipeline).

    joins (store.track_links, mct): tracks joined into one cow are named together - by each camera whose bursts in
    the group have a clear majority (min_share) of their own, a camera unsure left out (the barn's cow 10: cam1 4
    to 3, cam2 2 to 0 - unnamed for the whole recording while any camera unsure undid the group); none sure, all
    the group's bursts together. When two cameras' majorities name her differently (the same cow under each
    camera's name for her side: the join is the evidence), the group takes the name with more bursts - the night
    makes the two names one (pipeline.merge_by_place). Two groups seen together on one camera never take one name
    (_one_name_each: the most bursts first, the other its next name or none). joins=False: each track by its own
    bursts alone (what the night compares). lost {}: filled with {group: (the cow _one_name_each took from it, the group
    beside it that holds her)}. A burst counts its zone_w ([[priority_zones]]: a camera "low" where the
    cow stood less, "high" more; none 1)."""
    aliases = store.aliases() if hasattr(store, "aliases") else {}   # a merged profile counts as its cow
    named = store.track_names() if joins and hasattr(store, "track_names") else {}
    if named:                                    # collect.py named every group of the stretch at once: its names
        return {t: aliases.get(c, c) for t, c in named.items()}
    roots = (store.track_roots() if hasattr(store, "track_roots") else {}) if joins else {}
    votes = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))   # group -> cam -> cow
    for track, cam, cow, n in store.query("SELECT track, cam, cow, SUM(COALESCE(zone_w, 1.0)) FROM bursts "
                                          "WHERE state='confirmed' GROUP BY track, cam, cow"):
        votes[roots.get(track, track)][cam][aliases.get(cow, cow)] += n
    out, options, totals = {}, {}, {}
    for group, per_cam in votes.items():
        tops = {}
        for cam, v in per_cam.items():
            cow, n = v.most_common(1)[0]
            if n >= min_share * sum(v.values()):
                tops[cam] = cow                                # a camera unsure which cow: left out
        total = collections.Counter()
        for v in per_cam.values():
            total.update(v)
        totals[group] = total
        if tops:
            ranked = sorted(set(tops.values()), key=lambda c: (total[c], c), reverse=True)   # ties: as before
            out[group] = ranked[0]
            if len(ranked) > 1:                                # its cameras named it differently
                options[group] = [(c, total[c]) for c in ranked]
        elif len(per_cam) > 1:                                 # every camera unsure: all their bursts together
            cow, n = total.most_common(1)[0]
            if n >= min_share * sum(total.values()):
                out[group] = cow
    if joins and len(out) > 1:
        _one_name_each(store, roots, aliases, out, options, totals, lost)
    for track, root in roots.items():                          # every joined track is its root's cow
        if root in out:
            out[track] = out[root]
    return out


ONE_NAME_OVERLAP_S = 5        # two groups' tracks on one camera this many seconds at once: two cows (collect.name)
ONE_NAME_SHARE = 0.6          # ... a group gives up its own name only beside its holder this share of its life (GUIDE)
ONE_NAME_MARGIN = 0           # ... and only for a name its cameras gave by more bursts than this over their next (GUIDE)


def _one_name_each(store, roots, aliases, out, options, total, lost=None):
    """Two groups with tracks of one camera alive at once are two cows: not one name. Each group's names to choose
    from: the one it was given, then the others its sure cameras named it (options); the (group, name) with the most
    bursts first (collect.name's rule). A group beside one that took its name first: another of its names only if no
    group beside it has that one; its own name kept unless it spent ONE_NAME_SHARE of its life beside the holder (a
    track switched to a neighbour's cow for its last minutes was hers before) - a group left with none goes unnamed
    (a box with no name is missed; with another cow's, wrong as well).

    The barn's 09 Nov (v2 trial): 36 pairs of groups seen together under one name, 37% of the named boxes sharing
    their name with another box of their frame - one cam4 group named -10 by one burst of two on a camera it was
    joined to for 3 minutes, beside the group 20 bursts named -10; cam1's 8, its own bursts 3 to 3, -11 from the
    cameras joined to it, beside the cow all four cameras named -11. IDF1 66.0 -> 75.1%; the eight replays of that
    recording +0.4 to +3.7 (+1.85 on average). Never a name beside its holder (share 0): +9.6 there, -1.3 on average
    on the replays (to -4.3: the switched tracks' right minutes gone); 0.45 +2.1 (worst -1.1), 0.75 +0.75, 0.9 +0.3.
    The lives: the tracks' seconds (store.seconds), their bursts where a track has none."""
    life = collections.defaultdict(list)                       # group -> [(cam, first, last)]
    have = set()
    for track, cam, first, last in store.query("SELECT track, cam, MIN(ts), MAX(ts) FROM seconds GROUP BY track, cam"):
        life[roots.get(track, track)].append((cam, first, last))
        have.add(track)
    for track, cam, first, last in store.query("SELECT track, cam, MIN(ts), MAX(ts) FROM bursts GROUP BY track, cam"):
        if track not in have:
            life[roots.get(track, track)].append((cam, first, last))
    need = ONE_NAME_OVERLAP_S if have else 0                   # bursts alone: any overlap

    def ovl(g, h):
        return sum(max(0.0, min(l1, l2) - max(f1, f2)) for c1, f1, l1 in life[g] for c2, f2, l2 in life[h] if c1 == c2)

    def clash(g, h):
        return any(c1 == c2 and min(l1, l2) - max(f1, f2) >= need for c1, f1, l1 in life[g] for c2, f2, l2 in life[h])
    span = {g: max(1.0, sum(l - f for _, f, l in v)) for g, v in life.items()}

    def beaten(g, h, cow, first, sure):
        """g may not take cow beside h, who took it first: its other names never; its own one only where most of its
        life (ONE_NAME_SHARE) is beside h - a track that went over to a neighbour's cow for its last minutes was hers
        before, and keeps her name; not sure (its cameras tied that name with another: ONE_NAME_MARGIN) - never."""
        if not clash(g, h):
            return False
        return not (first and sure) or ovl(g, h) >= ONE_NAME_SHARE * span.get(g, 1.0)
    cand = []
    for g, cow in out.items():
        names = [cow] + [c for c, _ in options.get(g, []) if c != cow]
        n = {c: total[g].get(c, 0) for c in names}
        for i, c in enumerate(names):                          # a tie: the group that loses more without it first
            regret = n[c] - max((v for o, v in n.items() if o != c), default=0)
            cand.append((n[c], regret, i == 0, g, c))
    cand.sort(key=lambda x: (-x[0], -x[1], not x[2], x[3], x[4]))
    got, holders = {}, collections.defaultdict(list)
    for _, regret, first, g, cow in cand:
        sure = regret > ONE_NAME_MARGIN                        # its cameras' names tied: no leniency (GUIDE)
        if g in got or any(beaten(g, h, cow, first, sure) for h in holders[cow]):
            continue
        got[g] = cow
        holders[cow].append(g)
    if lost is not None:                                       # the names it took away, and who holds them
        lost.update({g: (cow, next((h for h in holders[cow] if clash(g, h)), None)) for g, cow in out.items() if g not in got})
    out.clear()
    out.update(got)


def daily(store, cfg, since=None, until=None):
    """{(cow, day): {field: value}}; cow None = the unidentified (NaN) row."""
    tm = track_map(store)
    store.execute("DROP TABLE IF EXISTS temp.trackmap")
    store.execute("CREATE TEMP TABLE trackmap (track TEXT PRIMARY KEY, cow TEXT)")
    with store.lock:
        store.db.executemany("INSERT INTO temp.trackmap VALUES (?,?)", tm.items())
        store.db.commit()
    day = day_expr(cfg)
    where = []
    if since is not None:
        where.append(f"s.ts >= {float(since)}")
    if until is not None:
        where.append(f"s.ts < {float(until)}")
    w = ("WHERE " + " AND ".join(where)) if where else ""
    sec = lambda cond: f"COUNT(DISTINCT CASE WHEN {cond} THEN CAST(s.ts AS INTEGER) END)"
    rows = store.query(f"""
        SELECT m.cow, {day.replace('ts', 's.ts')} AS d, COUNT(DISTINCT CAST(s.ts AS INTEGER)),
               {sec("s.posture='lying'")}, {sec("s.posture='standing'")},
               {sec("s.activity='feeding'")}, {sec("s.activity='drinking'")}, {sec("s.activity='none'")}
        FROM seconds s LEFT JOIN temp.trackmap m ON s.track = m.track {w}
        GROUP BY m.cow, d""")
    # unidentified tracks overlap in time, so their seconds are counted per track (once per second)
    nan_rows = store.query(f"""
        SELECT {day.replace('ts', 's.ts')} AS d, COUNT(DISTINCT s.track || ':' || CAST(s.ts AS INTEGER))
        FROM seconds s LEFT JOIN temp.trackmap m
        ON s.track = m.track {w + (' AND' if w else 'WHERE')} m.cow IS NULL GROUP BY d""")
    bw = w.replace("s.ts", "b.ts")
    bursts = store.query(f"""
        SELECT m.cow, {day.replace('ts', 'b.ts')} AS d, COUNT(*),
               SUM(COALESCE(b.ruminating, b.rumination_p >= {rumination_threshold(cfg)} AND b.activity = 'none')),
               AVG(b.lameness), SUM(b.lameness IS NOT NULL)
        FROM bursts b JOIN temp.trackmap m ON b.track = m.track {bw} GROUP BY m.cow, d""")
    out = {}
    for cow, d, obs, lying, standing, feed, drink, none in rows:
        if cow is None:
            continue
        out[(cow, d)] = {"observed_min": obs / 60, "lying_min": lying / 60, "standing_min": standing / 60,
                         "feeding_min": feed / 60, "drinking_min": drink / 60, "_none_min": none / 60}
    for d, n in nan_rows:
        out[(None, d)] = {"observed_min": n / 60}
    for cow, d, n, rum, lame, nlame in bursts:
        r = out.setdefault((cow, d), {"observed_min": 0.0})
        r["bursts"] = n
        r["rumination_share"] = (rum or 0) / n if n else None
        r["lameness_score"] = lame
        r["lameness_bursts"] = nlame or 0
    for (cow, d), r in out.items():
        if cow is None:
            continue
        obs = r.get("observed_min") or 0
        share = r.get("rumination_share")
        r["ruminating_min"] = share * obs if share is not None else None
        r["idle_min"] = max(0.0, r.pop("_none_min", 0) - (r["ruminating_min"] or 0))
        r["lying_share"] = r.get("lying_min", 0) / obs if obs else None
    return out


def names(cfg):
    path = os.path.join(os.path.dirname(os.path.abspath(cfg["store"]["path"])), "names.json")
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}


def write_period_csv(store, cfg, end_day, out_path, days=None):
    """Sum of the last `days` days up to end_day (inclusive), one row per cow + NaN."""
    days = days or cfg["report"]["period_days"]
    end = dt.date.fromisoformat(end_day)
    wanted = {(end - dt.timedelta(days=i)).isoformat() for i in range(days)}
    per = daily(store, cfg)
    label = names(cfg)
    tot = {}
    for (cow, d), r in per.items():
        if d not in wanted:
            continue
        t = tot.setdefault(cow, {"_rum_bursts": 0.0})
        for k in ("observed_min", "lying_min", "standing_min", "feeding_min", "drinking_min", "ruminating_min",
                  "idle_min", "bursts", "lameness_bursts"):
            if r.get(k) is not None:
                t[k] = t.get(k, 0) + r[k]
        if r.get("lameness_score") is not None and r.get("lameness_bursts"):
            t["_lame_sum"] = t.get("_lame_sum", 0) + r["lameness_score"] * r["lameness_bursts"]
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["period_start", "period_end", "cow_id", "label", *FIELDS])
        start = min(wanted)
        for cow in sorted(tot, key=lambda c: (c is None, c or "")):
            t = tot[cow]
            obs = t.get("observed_min", 0)
            row = {**t, "lying_share": t.get("lying_min", 0) / obs if obs and cow else None,
                   "rumination_share": t.get("ruminating_min", 0) / obs if obs and cow and t.get("ruminating_min") is not None else None,
                   "lameness_score": t["_lame_sum"] / t["lameness_bursts"] if t.get("lameness_bursts") else None}
            w.writerow([start, end_day, cow if cow else "NaN", label.get(cow, "") if cow else "unidentified",
                        *[("" if row.get(f) is None else round(row[f], 3)) for f in FIELDS]])
    return out_path


def compute_alerts(store, cfg, day):
    """Alerts for one day against each cow's own baseline; stored (once) and returned."""
    a = cfg["alerts"]
    per = daily(store, cfg)
    target = dt.date.fromisoformat(day)
    base_days = {(target - dt.timedelta(days=i)).isoformat() for i in range(1, a["baseline_days"] + 1)}
    out = []
    for (cow, d), r in per.items():
        if cow is None or d != day or (r.get("observed_min") or 0) < a["min_observed_minutes"]:
            continue
        hist = [per[(cow, b)] for b in base_days if (cow, b) in per
                and (per[(cow, b)].get("observed_min") or 0) >= a["min_observed_minutes"]]
        if len(hist) < a["min_baseline_days"]:
            continue
        checks = [("rumination_low", "rumination_share", "low", a["rumination_drop"])]
        checks += [(f"lying_{d_}", "lying_share", d_, a["lying_change"]) for d_ in a["lying_directions"]]
        for kind, field, direction, change in checks:
            today = r.get(field)
            past = [h[field] for h in hist if h.get(field) is not None]
            if today is None or len(past) < a["min_baseline_days"]:
                continue
            med = statistics.median(past)
            mad = statistics.median([abs(x - med) for x in past]) * 1.4826
            z = (today - med) / max(mad, 0.02)
            hit = (today <= med * (1 - change) and z <= -a["mad_z"]) if direction == "low" else \
                  (today >= med * (1 + change) and z >= a["mad_z"])
            if hit:
                detail = f"{field} {today:.2f} vs her median {med:.2f} over {len(past)} days (z {z:.1f})"
                out.append((day, cow, kind, today, med, detail))
        if cfg["lameness"]["enabled"] and r.get("lameness_score") is not None and \
                r["lameness_score"] >= cfg["lameness"].get("alert_score", 3.0):
            out.append((day, cow, "lame", r["lameness_score"], None,
                        f"lameness score {r['lameness_score']:.1f} over {r.get('lameness_bursts')} walking bursts"))
    now = dt.datetime.now().timestamp()
    for day_, cow, kind, val, base, detail in out:
        store.execute("INSERT OR IGNORE INTO alerts (created, day, cow, kind, value, baseline, detail) "
                      "VALUES (?,?,?,?,?,?,?)", (now, day_, cow, kind, val, base, detail))
    return store.query("SELECT id, day, cow, kind, round(value, 3), round(baseline, 3), detail FROM alerts "
                       "WHERE day = ? ORDER BY cow, kind", (day,))


def add_verdict(store, alert_id, confirmed, diagnosis="", note=""):
    store.execute("INSERT INTO verdicts VALUES (?,?,?,?,?)",
                  (alert_id, dt.datetime.now().timestamp(), 1 if confirmed else 0, diagnosis, note))


def alert_stats(store):
    """Per kind: alerts, answered by the vet, confirmed, and the share that were right."""
    rows = store.query("""SELECT a.kind, COUNT(DISTINCT a.id), COUNT(v.alert_id), SUM(v.confirmed)
                          FROM alerts a LEFT JOIN verdicts v ON v.alert_id = a.id GROUP BY a.kind""")
    return [{"kind": k, "alerts": n, "answered": ans, "confirmed": conf or 0,
             "precision": (conf or 0) / ans if ans else None} for k, n, ans, conf in rows]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("csv", help="the 3-day (report.period_days) CSV")
    r.add_argument("--end", default=dt.date.today().isoformat())
    r.add_argument("--out", default=None)
    a = sub.add_parser("alerts", help="compute and list alerts for a day")
    a.add_argument("--day", default=dt.date.today().isoformat())
    v = sub.add_parser("verdict", help="the vet's answer to an alert")
    v.add_argument("--alert", type=int, required=True)
    v.add_argument("--confirmed", choices=("yes", "no"), required=True)
    v.add_argument("--diagnosis", default="")
    v.add_argument("--note", default="")
    sub.add_parser("alert-stats", help="how often alerts were right, per kind")
    d = sub.add_parser("daily", help="per cow per day, as JSON lines")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    store = Store(cfg["store"]["path"])
    if args.cmd == "csv":
        out = args.out or os.path.join(os.path.dirname(os.path.abspath(cfg["store"]["path"])),
                                       f"report_{args.end}.csv")
        print(write_period_csv(store, cfg, args.end, out))
    elif args.cmd == "alerts":
        for row in compute_alerts(store, cfg, args.day):
            print("#{}  {}  cow {}  {}  {} (baseline {})  {}".format(*row))
    elif args.cmd == "verdict":
        add_verdict(store, args.alert, args.confirmed == "yes", args.diagnosis, args.note)
        print("saved")
    elif args.cmd == "alert-stats":
        for s in alert_stats(store):
            print(json.dumps(s))
    elif args.cmd == "daily":
        for (cow, day_), row in sorted(daily(store, cfg).items(), key=lambda kv: (kv[0][1], kv[0][0] or "")):
            print(json.dumps({"cow": cow, "day": day_, **{k: (round(v, 3) if isinstance(v, float) else v)
                                                          for k, v in row.items()}}))


if __name__ == "__main__":
    sys.exit(main())
