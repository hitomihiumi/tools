# herd — in short: how it works, how to deploy it, how to set it up

A short overview for anyone seeing the system for the first time. The details: [GUIDE.md](GUIDE.md) (everything),
[SETUP.md](SETUP.md) (a server, step by step), [../docker/README.md](../docker/README.md) (Docker Desktop).

---

## 1. What the system does

- **knows every cow by itself**, without RFID tags: it enrols new cows on its own (`new-<date>-<n>`) and says
  **NaN** ("don't know") when it is not sure;
- **every second** records what each cow does: lying or standing, feeding, drinking or nothing;
- **once a minute** takes 7 seconds of video (a **burst**) and decides from it who the cow is and whether she
  is ruminating;
- **every 3 days** writes a CSV per cow, and **alerts** for the vet when a cow lies or ruminates clearly
  differently from her own previous week; the vet's answers are kept, so it is known how many alerts were
  false;
- survives the **weekly change-over** (Tuesday 10:00 by default): cows that left are retired, new ones
  enrolled.

It all runs on one computer with an NVIDIA card, locally, with no internet.

---

## 2. How it works

```
IP cameras (RTSP) -> per camera, a buffer of the last ~10 s of video

EVERY SECOND, on every camera:
  frame -> cow detector (RF-DETR) -> grey zones and the camera's mask -> tracker
        -> each cow's crop -> DINOv2-S -> posture and activity -> table seconds

ONCE A MINUTE, cameras in turn (a burst):
  the last 7 s (175 frames) -> the cows' boxes -> 175 crops per cow
        -> identity model -> the cow's fingerprint + rumination
        -> gallery: which known cow the fingerprint looks like
        -> confirmed / tentative / unknown -> table bursts

AT NIGHT (02:00 by default):
  the gallery rebuilds each cow's looks from the week's confirmed bursts,
  makes new cows of the bursts it could not place, retires the cows gone after a change-over

REPORTS:
  track -> cow (by the track's confirmed bursts) -> minutes per cow and day
        -> 3-day CSV, alerts, the vet's verdicts
```

**The main parts and what they do:**

| Part | What it does | File |
|---|---|---|
| Detector | finds the cows in a frame | `cowbench/detector.py` |
| Masks and zones | each camera owns its piece of floor (`mask`), so each cow is counted by one camera; far cows and other pens (`exclude`, `[zone]`) are not looked at | `common.py` |
| Tracker | follows a cow from frame to frame within a camera; keeps a lying cow in place even when she is hidden | `pipeline.py`, `mct.py` |
| Joining cameras (`[mct] mode = "link"`) | knows from the floor calibration where on the floor each cow stands; two cameras' tracks that stand at one spot long enough are one cow, and are joined into a group | `mct.py` |
| Posture and activity | small heads on DINOv2-S, once a second | `model.py` |
| Identity | a model taught on public sets with cow ids (`[model] identity`) makes the burst's fingerprint | `reid.py` |
| Gallery | up to 6 "looks" per cow (k-means centres) over 7 days; enrols new cows at night | `gallery.py` |
| NaN model | from the similarity, the margin to the next cow, frame quality and the cow's size decides whether to name her; tuned for ≤1% wrong | `abstain.py` |
| Naming tracks | a group gets the cow that half of a camera's confirmed bursts name; two groups seen at the same time on one camera are two cows and never share a name | `report.py` |
| Store | SQLite: seconds, bursts, joins, alerts | `store.py` |
| Reports | CSV, alerts, the vet's verdicts | `report.py` |

**Why it is built this way:**

- **Only small models on small crops** — otherwise 5 cameras in real time would not keep up.
- **One burst per camera, not per cow:** 7 seconds show every cow in view at once.
- **Each cow is counted by one camera:** the masks do not overlap. A camera still follows a cow a little past
  its mask (`tracking_mask`), to hand her over to the neighbour.
- **"Don't know" beats someone else's name:** unsure time goes to the NaN row, not to another cow.

---

## 3. Deploying (Docker Desktop)

Needed: a computer with an NVIDIA card, a current driver, Docker Desktop (on Windows with WSL 2). Memory: about
1.5 GB a camera plus 4 GB (on Windows the limit is in `%UserProfile%\.wslconfig`).

1. **Models.** Put the archives into `docker/models/`:
   - `herd_models_*.tgz` — required: the herd model, the detectors, DINOv2;
   - `herd_reid_*.tgz` — the identity model;
   - `herd_rumination_*.tgz` — the rumination model (optional).
2. **Build the image** (in `docker/`):

   ```powershell
   docker compose build
   ```

   RTX 50 series: `$env:TORCH_BACKEND="cu128"; docker compose build`. Without NVIDIA:
   `docker compose -f compose.cpu.yaml build` — only good for the labelling pages and short recordings.
3. **Check it:**

   ```powershell
   docker compose run --rm herd models
   ```

   It lists the models and the GPU. `GPU: none` means Docker does not see the card: update the driver and
   Docker Desktop, restart Docker Desktop.

`docker/data/` on the computer is `/data` in the container. Everything the commands read and write lives there:
the config `barn.toml`, the camera recordings, the store, the gallery, the reports.

---

## 4. Setting it up

1. **Create the config** — `docker/data/barn.toml`, with the image's model paths filled in:

   ```powershell
   docker compose run --rm herd init
   ```

2. **Fill in the basics** in `barn.toml`:
   - `[farm]`: the time zone (`timezone_offset_hours`), the change-over day and hour;
   - `[[cameras]]`: each camera's `id` and `url` (`rtsp://...`);
   - `[identity] max_cows`: the herd's size (no new ids beyond it);
   - `[store] path`: where the store and the gallery live (default `/data/barn/herd.sqlite`).
3. **Record the cameras** — the video is needed to draw the zones and for the checks:

   ```powershell
   docker compose run --rm herd record --config /data/barn.toml --out /data/rec --minutes 60 --fps 5 --gpu
   docker compose run --rm herd fix-videos --videos /data/rec --out /data/rec_fixed
   ```

4. **Zones and the floor calibration, on one page (studio):**

   ```powershell
   docker compose run --rm -p 8765:8765 herd studio --config /data/barn.toml --videos /data/rec_fixed
   ```

   Open <http://localhost:8765> and draw:
   - **Mask** — the floor this camera counts; every patch of floor in exactly one mask;
   - **Exclude** — neighbouring pens and alleys, where cows are not to be seen;
   - **Tracking** — where the camera follows a cow: into the neighbour's floor, to hand her over;
   - **Floor** and **Spots** — the floor calibration: the pen's corners and shared spots on every camera,
     measured in cm where possible. A spot's colour says whether the cameras agree: green yes, red no.

   Saving writes it all straight into `barn.toml`. Without a floor calibration the cameras are not joined
   (`[mct]`).
5. **Joining cameras** in `barn.toml`: `[mct] enabled = true`, `mode = "link"`, `link_dist` — how far apart
   (cm) two cameras may see one cow. When a camera's stream runs late, `run` and `trial` say which
   `time_offset_s` to give it.

---

## 5. Checking before going live: a dress rehearsal on the recordings

Before the barn goes live, the whole system is played on the recordings:

```powershell
docker compose run --rm herd trial --config /data/barn.toml --videos /data/rec_fixed --out /data/trial
```

The recording is played twice: the first pass fills the gallery, a "night" enrols the cows, the second pass
names them. What to look at:

- `docker/data/trial/show_<camera>/index.html` — video with each cow's box in her own colour, the same on every
  camera; grey = NaN;
- the log: the seconds, the tracks, the share of time named, and "what cannot be" (one cow twice in the same
  second).

**How right it is, in numbers: IDF1 against your own labels.** On the `boxes` page you write each cow's number on
her box; then:

```powershell
docker compose run --rm herd boxes frames --config /data/barn.toml --videos /data/rec_fixed --out /data/boxes
docker compose run --rm herd trial --config /data/barn.toml --videos /data/rec_fixed --out /data/trial --boxes /data/boxes --labels /data/labels.json
```

IDF1 is the share of your boxes that got the right cow. `trial/score.json` and `trial/boxes.html` show the
mistakes per camera: a box with no name (and why), a box with the wrong one. After changing only the joining
settings, `trial --relink` scores again quickly, with no video; `trial --score-only` only re-scores.

---

## 6. Running in the barn

```powershell
docker compose --profile live up -d barn
```

The `barn` service runs `run --config /data/barn.toml` and restarts with Docker.

**The first days.** The gallery enrols the cows by itself, ~20 bursts a new cow: the first hours to a day. What
it knows:

```powershell
docker compose run --rm herd gallery --config /data/barn.toml
```

- **Ear tags in the reports:** `docker/data/barn/names.json`, e.g. `{"new-20261020-03": "UA1234"}`. Which cow has
  which id: the video with ids drawn on it (`show-ids`).
- **One cow under two names** (each camera named her its own way): the night proposes merges; decide them on
  `merges page`, apply with `merges apply`.

**Every day:**

```powershell
docker compose run --rm herd report --config /data/barn.toml alerts --day 2026-12-03
docker compose run --rm herd report --config /data/barn.toml csv
docker compose run --rm herd report --config /data/barn.toml verdict --alert 12 --confirmed yes --diagnosis "ketosis"
docker compose run --rm herd report --config /data/barn.toml alert-stats
```

Alerts start once a cow has 3 days of history. The CSV has a `NaN` row: the time on tracks no cow could be given.

---

## 7. Where it stands now

On two recordings of the barn with hand labels (the settings as committed):

| Recording | Cameras | Cows | IDF1 |
|---|---|---|---|
| rec_09_11 | 4 | 13 | 82.2% |
| rec_first10 | 2 | 30 | 78.7% |

- **Why some boxes have no name:** mostly the system rightly declining a wrong name; the rest are tracks that
  jumped from one cow to another, and groups whose confirmed bursts name different cows. In detail: GUIDE, "The
  boxes found without a name".
- **The weak spot is knowing a cow by her look:** from a single frame the model tells cows apart poorly. Names
  rest on the tracks and the camera joins: the bursts of one track, of one group, are one cow.
- **Not ready:** lameness (no labels; off: `[lameness] enabled = false`); rumination works, but weakly.

---

## 8. Where things are

| Path | What is there |
|---|---|
| `herd/herd.py` | the one entry point: `herd.py <command>`; the commands are listed at the top of the file |
| `herd/pipeline.py` | real time: cameras, seconds, bursts |
| `herd/mct.py` | the tracker and the camera joins |
| `herd/gallery.py`, `herd/abstain.py` | the cows' gallery and the NaN model |
| `herd/report.py` | naming tracks, days per cow, CSV, alerts |
| `herd/trial.py` | the dress rehearsal and IDF1 |
| `herd/studio.py` | the zones and floor calibration page |
| `herd/config.example.toml` | every setting, explained |
| `docker/` | the image, `compose.yaml`, the data folder `data/` |
