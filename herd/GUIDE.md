# herd — the full guide

For anyone opening this code for the first time: what the system does, which part of
the code does what, how to train and run it, what has been checked, and what is left
to do.

`README.md` is the short overview; this is the long one.

---

## 1. What the system is

A barn of up to 60 cows, 4–5 IP cameras looking down (their views partly overlap),
the video streamed to the cloud. The system must:

- **identify every cow without RFID** — the network names the cows itself, and says
  **NaN** when it is not sure;
- **every second**, record each cow's posture and activity: lying / standing, feeding /
  drinking / nothing;
- **once a minute**, take 7 seconds of video (a burst) and from it detect
  **rumination**, confirm **who the cow is** (gait, coat pattern) and, once labels
  exist, **lameness**;
- **every 3 days**, produce a CSV per cow; **alert** the vet when a cow lies or
  ruminates clearly differently from her usual; collect the **vet's verdicts** and
  count how many alerts were false;
- survive the **Tuesday 10:00** change-over, when some cows leave and new ones arrive.

Until the barn's own footage exists, everything is trained and checked on the public
**CBVD-5** dataset (side-view cow videos, 10 s per clip, posture and activity
annotated on one frame a second). What CBVD-5 cannot provide is built as a ready
scaffold that switches on with the barn's footage (section 8).

---

## 2. Map: requirement → where in the code → state

| Requirement | Where | State |
|---|---|---|
| Find the cows in a frame | RT-DETRv2 detector (`cowbench/detector.py`, class `Live`) | works; on CBVD-5 finds 74% of cows (51% of the far ones), see section 6 |
| Cameras overlap | a mask per camera in the config: a cow counts where her box centre is (`common.in_mask`) | works |
| Far cows are not tried at all | working zone (`common.in_zone`): boxes under `[zone] min_box_pct` (% of the frame) / `min_box_side_px` are dropped before tracking; optional `exclude` polygons are greyed out before the detector | works; `eval-det` suggests both cuts (section 4.0) |
| Follow a cow between frames | `pipeline.Tracker` / `mct.GlobalTracker` (box overlap once a second; `[tracker] kalman`: where her speed puts her; `low_score`: unsure boxes keep a track) | works |
| Posture and activity every second | `model.FrameHeads` on the DINOv2 vector of the crop (`pipeline.Camera.second`) | works; error 2.4–2.6% posture, 17–19% activity (on annotated boxes) |
| A 7 s, 25 fps burst a minute, cameras in turn | `pipeline.Camera.burst`, `step_burst` | works, tested with 5 cameras (section 6) |
| A small Temporal Transformer attends to the burst's frames | `model.TemporalModel` (3 layers, d=256) | works and is trained |
| The cow's embedding (fingerprint) = weighted average over the frames | `quality` head → frame weights → `fingerprint` | works; weights are learnt (directly with `--quality 1`) |
| Good burst / bad burst (mud, hidden behind another cow) | `--quality 1`: spoilt frames (`degrade.py`) teach the frame `quality` head; the NaN model judges the burst from the match and the frame qualities | **built, to be trained on the pod** (section 5, step 6) |
| Gait, identification across days | scaffold `barn_dataset.py` + `train.py --extra-train` | **waits for barn footage** (section 8.1) |
| K-means over the herd's week, the cluster closest to the fingerprint | `gallery.py`: per cow up to 6 k-means centres of her bursts over 7 days | works (tested on synthetic data) |
| NaN when unsure | `abstain.py`: p(right) from similarity, margin, quality; a cut-off | works: on CBVD-5 val answers ~86–91% of the time at ~0.3–1% wrong |
| New cows on Tuesdays 10:00 | `gallery.migration_due`, `enroll`, `retire` | works (synthetic data) |
| Rumination | `rumination` head on the burst + motion rhythm (`motion.py`) | works, but weak: F1 ≈ 0.39 on CBVD-5 (section 8.5) |
| Lameness | `lameness` head exists, **switched off** | **no labels** (section 8.3) |
| Time lying, standing, feeding, drinking, ruminating, idle | `report.py daily`, `store.py` | works |
| CSV every 3 days | `herd.py report csv` | works |
| Alerts: lame cows, lying and rumination deviations | `report.py alerts` (against the cow's own week) | works; which direction of lying is "worse" is a **setting** (section 8.4) |
| Vet verdicts, false alarms | `report.py verdict`, `alert-stats` | works |
| Is one GPU enough | `herd.py stress` | tested: 5 cameras, GPU busy 18% (section 6) |
| How many cameras live, at each width (`[sampling] burst_fps` too) | `bash herd/stress_pod.sh` (herd.py stress) | the barn's recordings as N cameras at once, more until it no longer keeps up |
| Which frame width (`[sampling] frame_width`) | `herd.py resolution` | on your labelled frames: detector, posture / activity, identity and the cameras a machine keeps up with, at each width |

---

## 3. How it runs in the barn (data flow)

```
IP cameras (RTSP)  ->  per camera a ring buffer of the last ~10 s (Full HD)
                       per camera 3 threads: reader, once-a-second, bursts

once a second (every camera):
   frame -> detector -> camera mask -> tracker -> a 224x224 crop of each cow
         -> DINOv2-S (frozen) -> FrameHeads -> posture, activity -> table seconds

once a minute (cameras in turn, 60/N s apart):
   the buffer's last 7 s (175 frames) -> detector on 5 of every 25 frames -> box chains,
   interpolated in between -> 175 crops per cow
         -> DINOv2-S -> 175 vectors
         -> pixel rhythm (motion.py, on the CPU alongside)
         -> TemporalModel -> weight of every frame, fingerprint (512 numbers),
                             rumination, posture, activity, lameness
         -> gallery: nearest cow + NaN model -> confirmed / tentative / unknown
         -> table bursts (who, ruminating or not, quality ...)
         -> (if enabled) every N-th burst into the training cache

at night (02:00): the gallery rebuilds its k-means centres from confirmed bursts,
                  enrols new cows, retires the ones that left
Tuesday 10:00:    the change-over starts

reports: track -> cow (if >= 2/3 of the track's confirmed bursts name one cow, else NaN)
         -> minutes per cow and day -> 3-day CSV, alerts, verdicts
```

Why it is built this way:

- **Only small models, only on small crops.** The detector and DINOv2-S are light. A
  large vision-language model (Muse) was tried before: about 2 frames a second, too
  slow for 5 cameras.
- **A burst per camera, not per cow:** one 7 s window gives every cow in view at once.
- **The GPU is shared batch by batch,** and the once-a-second work goes first, so a
  large burst never delays a tick by more than one batch (`pipeline.GpuLock`).
- **A cow is counted by one camera:** each camera's mask covers only the floor it owns.
- **Reports do not pretend to see everything:** they carry observed minutes and
  shares, not just hours.

---

## 4. The models one by one

### 4.0 Working zone — far cows are not tried

A bigger detector did not fix far cows: in a side view they are a few dozen pixels,
too small to find reliably, read a posture from or identify. So the system does not
try. The cut is the box's size — it works for any camera and angle, with no line to
draw:

- `[zone] min_box_pct` — boxes smaller than this percentage of the frame are dropped
  before tracking (0.6 = 0.6% of the frame);
- `[zone] min_box_side_px` — and/or boxes whose short side is under this many pixels
  of the kept frame (`frame_width`, Full HD by default): what a crop has to go on;
- both can be set again per camera; a dropped box never becomes a track, a posture,
  an identity or a NaN (counted as `boxes_outside_zone` in the camera stats);
- optional per camera `exclude` polygons, greyed out before the detector, for what
  size alone does not catch (a neighbour's pen behind a rail);
- the camera `mask` (box centre) as before: which camera owns which floor.

Reports show observed minutes, so time a cow spent too far from every camera is "not
observed", not NaN.

How to choose the cut: `herd.py eval-det` prints two sweeps — by % of the frame and by
short side in pixels. Each drops the smallest cows step by step (a tenth more at each
step) and shows the share still covered, the detector's recall on them and the error of
the whole path, and suggests the smallest cut at which the detector finds
`--target-recall` (90%) of the cows left. `--min-box-pct` / `--min-box-side-px` then
score that zone: cows outside it are neither missed nor wrong. A cow is scored only if
clearly inside (1.25x the % cut, 1.12x the pixel cut), so one just over the line whose
detected box is a little smaller is not counted as missed.

To see it: `python herd/show_zone.py --root /workspace/cbvd5 --clip 371 --ts 5
--min-box-pct 0.8 [--detector D]` draws a frame with every cow kept (green) or dropped
as too small (orange; red for an `exclude` zone), above the frame the detector actually
gets; `--config barn.toml --camera cam1 --image cam1.jpg` shows a barn camera's own
zone.

### 4.1 Detector (`cowbench/detector.py`)

RT-DETRv2 (a ResNet-50 CNN + a transformer), fine-tuned on the CBVD-5 boxes. Returns
cow boxes with a score. Settings that matter:

- **threshold** — lower finds more far cows and adds more boxes that are no cow;
  `herd.py eval-det` prints the error of the whole system at each threshold
  (section 6);
- **tiles** — besides the whole frame the detector also looks at two square halves; a
  far cow is 1.8x wider there; about 3x the work;
- a new detector for Full HD: `bash herd/run_pod.sh detector` (1088 input, zoom crops
  in training, threshold chosen by F2 — a missed cow costs more than an extra box).
  It trains the deeper R101 backbone by default (`PekingU/rtdetr_v2_r101vd`, ~76M
  parameters, Apache-2.0, never tried before); `DET_MODEL=PekingU/rtdetr_v2_r50vd`
  trains the R50 (~42M) used so far, for a like-for-like comparison.

RF-DETR (Roboflow; sizes N/S/M/L are Apache-2.0, XL/2XL are not) can replace
RT-DETRv2: `DET_ARCH=rfdetr bash herd/run_pod.sh detector` (`cowbench/rfdetr_det.py`)
trains it on the same CBVD-5 boxes and held-out clips and writes a `best/` folder the
rest of the system loads like any detector (`detector.Live` reads `"kind": "rfdetr"`
from `det_train_meta.json`). Its backbone is DINOv2 too, but it does not replace the
frame encoder below: the detector's features are tuned to find boxes at frame
resolution, where a far cow is a few patches, while the encoder sees each cow at
224x224.

**Box calibration.** CBVD-5's annotators drew boxes with a margin, the detector draws
them tight: for a small far cow the margin alone pushes the overlap under 0.5, so a
cow the detector found counts as missed, and the frame heads (trained on annotated
crops) get tighter crops than they learnt on. `herd.py calibrate --detector D`
measures, on the detector's own held-out train clips (never val), the median ratio of
the annotation's box to the detector's and the shift of its centre, per size of box,
and writes `<detector>/box_calib.json`; `detector.Live` applies it to every box from
then on (pipeline, keys, eval-det, show_zone). `run_pod.sh` does it in step 7
(`CALIB=1`); `eval-det --calib 0` scores the raw boxes for comparison.

**Public cow boxes (`cowbench/extra_det.py`).** Three more sets can join RF-DETR's
training, all downloaded on the pod itself (`fetch` reads the zips through HTTP Range
requests and takes only the frames it needs; a small zip is downloaded whole):

| set | licence | view | what it adds |
|---|---|---|---|
| `zenodo` (HAMK, Zenodo 20426189) | CC BY 4.0 | angled barn camera, 11 videos | 769 frames, ~8.7k whole-cow boxes, crowded stalls |
| `mmcows` (Purdue, MmCows) | CC BY-NC-SA 4.0 | 4 high cameras over one pen, 4480x2800 | one day, a frame per 2 min per camera (`MM_EVERY=8`): ~2.5k frames, whole-cow boxes, day and night |
| `opencows` (Bristol, OpenCows2020) | UK Non-Commercial Government Licence | straight down: indoor walkway, drone over a field | 3.7k real frames; boxes are the body **without the head**, cows cut by the frame edge often unboxed |

Two are non-commercial: fine for herd as a research system, not for a product. Each
set is split into train / valid without neighbouring frames on both sides (zenodo by
video, mmcows by hour, opencows by its authors' fold 0) and stored as COCO (one
class, `cow`), images at most 1920 px on the longer side.

    EXTRA=zenodo,mmcows DET_ARCH=rfdetr bash herd/run_pod.sh detector
    EXTRA=zenodo,mmcows,opencows DET_ARCH=rfdetr bash herd/run_pod.sh detector   # then compare

This downloads the sets to `WORK/extra_det`, trains `detector_rfdetr_large_<sets>`
(train = CBVD-5 + the sets' train; the checkpoint is chosen on CBVD-5's held-out clips
+ the sets' valid; the threshold on CBVD-5 alone), scores it and every other
`detector_*/best` on each set's valid frames (`WORK/extra_det/eval_extra.json`: recall
and precision at IoU 0.5 and 0.3 at the detector's own threshold, best F1), calibrates
its boxes to CBVD-5's habit and runs eval-det on CBVD-5 val. Keep the new detector only
if CBVD-5 val holds up and the other sets improve; opencows' head-less boxes may make
the boxes shorter, which is why it is tried separately. `EXTRA_MAX=N` caps the train
frames taken from each set.

On a new pod, `bash herd/run_pod.sh setup` first (the environment and CBVD-5 only,
steps 1-2), then copy the earlier detector's whole `best/` folder back
(`checkpoint.pth`, `det_train_meta.json`, `box_calib.json`).

**Seeing the boxes.** `herd.py show-dets --src <folder / pictures / videos> --detector
<best/> [--detector <another best/>]` draws every box on every picture into one HTML
gallery (`<out>/index.html`); with an annotation beside the pictures (COCO
`_annotations.coco.json`, or YOLO `.txt` beside them / in `labels/`) found, boxes
disagreeing, missed and extra are coloured as in eval-det, `--pick worst` shows the
pictures with the most misses and extras first, `--cbvd <root>` takes CBVD-5 val.

**Fine-tuning a detector trained before.** `DET_INIT=<its best/>` starts RF-DETR from
that detector's weights instead of rfdetr's COCO ones (same size; its input side is
kept), with fewer epochs and a lower learning rate (`DET_EPOCHS=12`, `DET_LR=5e-5`),
and `_ft` in the tag:

    EXTRA=zenodo,mmcows DET_INIT=/workspace/herd/detector_rfdetr_large/best DET_ARCH=rfdetr bash herd/run_pod.sh detector

A stopped RF-DETR run (Ctrl+C, `stop detector`, a lost pod) goes on from its last
finished epoch when the same command is run again: rfdetr writes `rf/last.ckpt`
after every epoch (`--fresh` starts over). To start a run with other data from a
stopped one instead, point `DET_INIT` at its `rf/checkpoint_best_total.pth`.

CBVD-5 stays in the training set, so the detector does not forget it while it learns
the new sets; it is ~2.5x quicker than training afresh. Compare both ways with
`eval_extra.json` and eval-det.

### 4.2 Frame encoder — DINOv2-S (`model.FrameEncoder`)

Frozen. Turns a 224x224 crop into a vector: CLS + the patch tokens pooled over a
GRID x GRID grid (GRID=2: 384·5 = 1920 numbers). The grid keeps "what is where" in
the crop (head / body). Training ("Stage A") runs on vectors computed once in advance,
which is why it is fast.

### 4.3 Frame heads — `FrameHeads`

Posture (standing / lying) and activity (feeding / drinking / none) from one vector —
the once-a-second path. With `POS=1` they also get the box's position in the frame
(the feed barrier is a place in a fixed camera's picture). With `DET_KEYS=1` they also
learn on the detector's boxes, not only on the annotation's.

### 4.4 Temporal Transformer — `TemporalModel`

Input: the burst's 175 frame vectors + the real time of each frame (a sinusoidal
encoding, so dropped frames do not break the rhythm). Every frame attends to every
other frame of the burst. Outputs:

| Output | What | How it is trained |
|---|---|---|
| `quality` (per frame) | how useful the frame is → frame weights (softmax) | through the ID loss; with `--quality 1` also directly: spoilt frames (`degrade.py`) must score low |
| `frame_ids` (per frame) | one frame's fingerprint (512) | ID loss |
| `fingerprint` | **the weighted average of the frame fingerprints** — the burst's fingerprint | SupCon: two pieces of one burst are one cow, the rest of the batch other cows. With barn data: all bursts of one cow |
| `rumination` | probability of rumination | from the CBVD-5 labels; with `MOTION=1` it also gets the motion rhythm |
| `posture`, `activity` | posture, activity over the burst | from the labels |
| `lameness` | lameness score | **no labels** — off |

### 4.5 Motion rhythm (`motion.py`)

Rumination is chewing about once a second. Over the burst's 175 crops, the spectrum of
every pixel's change (grey, 56x56) over the 7 s is computed; on a 4x4 grid, the power
and the share of motion in bands around 1 Hz are taken. On CBVD-5 (side view, from
afar) it barely helped: the jaw is a couple of pixels.

### 4.6 Gallery (`gallery.py`) — k-means per cow

Every cow has up to 6 k-means centres (spherical, cosine) of her confirmed
fingerprints over the last 7 days: lying, walking, dirty and clean look different, and
one average would blur them. A burst's fingerprint is compared with every centre of
every cow:

- the nearest cow, its similarity, **the margin to the second-best cow**, the burst's
  quality → NaN model → p(right);
- p ≥ cut-off → **confirmed** (the cow's name);
- similar to someone but p below the cut-off → **tentative** (NaN in reports);
- similar to no one → **unknown** → pooled; a group of tracks seen often enough becomes
  a new cow `new-<date>-<n>`.

On the first start the gallery is empty and enrols the whole herd this way. Every
night the centres are rebuilt from confirmed bursts only, so a mistake is not learnt.
`[identity] enroll_joined = true` groups tracks of two cameras joined by where the cow
stood (`[mct] mode = "link"`) first, as one cow whatever they look like - unless one camera
saw two of them at once (`cannot_link`). Off by default: on the 09 Nov barn (four corner
cameras, 13 cows, 33 groups by look) the place joins were about half two neighbours, and it
mixed cows in the gallery (second half IDF1 60% -> 51%).
From Tuesday 10:00 the gallery expects new cows and retires those not seen for 48 h
after it. `names.json` (optional) maps the names to ear tags in reports.

The difference from the letter of the brief: the brief says "one k-means over the
whole herd". Here every cow has her own k-means, and names come from enrolment — the
same "nearest cluster to the fingerprint", only sturdier.

### 4.7 NaN model (`abstain.py`)

A small logistic regression: p(the answer is right) from the similarity, the margin to
the second cow, frame quality and cow size.
It is fitted on the dev clips (spoilt bursts included, when they have been made). The
cut-off is set so that at most `MAX_ERROR` (1% by default) of the answers given are
wrong. "Not sure" is a NaN in the reports.

### 4.8 One cow, one track across cameras (`mct.py`, `[mct]`)

Without it each camera has its own IoU tracker: a cow walking from one camera to the
next gets a new track, and the two tracks are joined only if the gallery names both.
What holds even without `[mct]`:

- **seen together = two cows.** Two tracks one camera sees together for
  `cannot_link_min_s` (5) seconds with boxes apart (IoU < `cannot_link_max_iou`, 0.3),
  and the chains of one burst, are written to `cannot_link` (`mct.CoSeen`). One second
  was not enough: two boxes on one cow made 3–5% of the pairs wrong on MmCows. A burst's cows are matched to the
  gallery together (best assignment, no cow twice), and a cow confirmed on one track
  can be held by it for `claim_s` (off: 0; it held the wrong ones too, see below): another track seen at the
  same time gets her only with a burst surer by `claim_steal_margin` (0.08), else the next cow
  (`claim-kept` events). With `[mct]` the joins count too: a track joined to one seen
  together with the cow's track on another camera is another cow.
- **new cows** are grouped by average linkage of whole tracks, never joining two
  tracks seen together; with `max_cows` set (the herd's size) no new ids are made at
  the limit — the bursts wait (`held_back_herd_full` in the nightly event).
- a cow's split profile can be merged into another by an alias (`cow_aliases`;
  `store.alias_cow` / `unalias_cow`, reversible); reports follow the aliases.

With `[mct] enabled = true` one `GlobalTracker` serves all cameras. Every box gets a
**frame id** (`model.frame_fingerprint`): the herd model's own temporal transformer
run on a burst of that one frame — a vector in the burst fingerprint's space, with no
extra training and no other dataset. (Later, on the barn's own data, `herd.py
frame-id --features F --out RUN` can teach a small head to do the same faster; the
model then uses the head.) A box gets its global track (`gid`):

1. from the same camera — IoU with the frame id (`w_iou`), and a cow hidden for up to
   `reacquire_s` comes back near where she was if her frame id matches (`reacquire_sim`);
   a cow lying still whose box comes back at the same place (IoU ≥ `still_iou`) within
   `still_s` (60 s) is hers whatever she looks like;
2. **by place on the floor** — with calibrated cameras: per camera `floor_points` (≥ 4
   marks on the floor: where they are in the frame, 0–1, and their measured X, Y in cm,
   the same axes for all cameras; the box's bottom centre is mapped) or `proj_mat`
   (a 3×4 projection matrix, as MmCows has; the box centre at the cow's body height,
   55 cm lying / 90 cm standing by the posture head). A cow another camera saw in the
   last `handover_s`, within `handover_dist` (100 cm) of this box's floor point, the
   next one at least `handover_dist_margin` (50 cm) further. `apart_dist` > 0: cows
   two cameras see that far apart at the same second are two cows (`cannot_link`);
3. from a neighbour (`neighbours` = pairs of cameras with shared floor) — a cow the
   neighbour saw in the last `handover_s`, by frame id ≥ `handover_min_sim` and
   `handover_margin` ahead of the next cow (otherwise a new track: two look-alikes are
   not guessed). `handover_zone` (per camera, optional) is where that may happen;
4. through a portal (`[[mct.portals]]`: a blind passage `from` → `to` taking `min_s` to
   `max_s`) — at `handover_min_sim + portal_extra_sim`;
5. otherwise a new `gid`.

**One canvas (`[mct] mode = "fused"`, calibrated cameras).** Instead of tracking in each
camera and handing over, every second all cameras are put on one floor plan
(`mct.FloorTracker`): each box becomes a floor point, points of different cameras within
`fuse_dist` (160 cm) are one cow — never two of one camera — and one tracker follows the cows
on the floor (gate `fuse_gate` + `max_speed` × time lost; a lost cow keeps her place for
`still_s`). Each box takes its cow's track. The spread is cut where it comes from: a box cut by
the frame's edge weighs `edge_weight`; a point off `floor_area` (the pen's floor, a polygon in
floor units) is a phantom — a box on two cows, a cow of the next pen — and stays with its
camera's own IoU tracking; and the height: a lying cow's centre is ~55 cm up, a standing one's
~90, and a wrong posture throws the point a metre off, so each point is kept at both heights and
two cameras' points are one cow at the height where they agree, the posture head only a prior
(`height_penalty`). On MmCows' labelled boxes with 30% of postures wrong: 1.18 clusters a cow and
13% mixed, against 1.31 and 20% with the posture taken as it comes. Live, the cameras' threads
meet once a second (`mct.FusedSeconds`; a camera down does not hold the others).

**Joined tracks (`[mct] mode = "link"`, calibrated cameras).** On MmCows the one canvas
put a cow seen by two cameras on one track 77% of the time (handover by place: 23%), but its
floor tracker, matching points a second at a time, swapped cows lying a metre or two apart
(33 switches a cow an hour, tracks 50% pure). Within a camera boxes are reliable (IoU tracks
93% pure), so `mct.TrackletLinker` keeps both: each camera follows its own cows, and a track of
one camera is joined to a track of another when for `link_min_s` (5) seconds they were each
other's nearest on the floor within `link_dist` (160 cm, at the height where they agree), in
`link_share` (60%) of the seconds both were seen — never two tracks one camera saw at the same
time. Joins are written to `track_links`; reports read every track under the one it was finally
joined to. MmCows (60 min, 4 cameras): IDF1 over all cameras 0.499 (the system without `[mct]`
0.244, handover by place 0.351), 6.9 tracks a cow (24.2), a cow in two cameras on one track 44%,
but tracks 73% pure - some joins chain wrong cows (A=B, B=C, so A=C). Against that,
`link_margin` (50 cm, on by default): a pair counts as each other's nearest only with the next
cow that much further — wrong joins 2330 → 1309, tracks 78% pure, IDF1 the same (0.498).
`link_contra` (no join putting together two tracks of other cameras seen together
`link_contra_s` seconds yet near in less than that share of them) barely helped and is off.
**For calibrated cameras this is the mode to use** (`mode = "link"`): IDF1 over all cameras
0.244 → 0.498, tracks a cow 24 → 9. With the identity model set `reacquire_sim = 0.9` (its space is tighter: at 0.7 a
camera took back the wrong cow).

**The collector (`herd.py collect`, `trial --collect`).** The linker above joins pairs as the seconds come;
`collect.py` takes a whole stretch at once: tracks of 15 s or more grouped into cows by where two cameras saw them
at one second (each the other's nearest within `near`, the next `margin` further; far apart: never one cow), one
camera's track going on as another, never two tracks one camera saw at once, the bursts' names a little; then each
group named by its bursts' votes, one name to one cow at a time. Written as `track_links` and `track_names`
(`report.track_map` reads them first). The 09 Nov barn (4 corner cameras, 13 cows, 30 min): IDF1 over all cameras
46.1% -> 52.4%, its second half 54.4% -> 65.0%; on the five other runs of that recording +2 to +9 over all cameras
(wrong names 1372 -> 690 boxes; unnamed 333 -> 920: a group it is not sure of keeps no name). With the encoder's
vectors kept (`[store] keep_fingerprints`, on in a trial) two cameras' tracks that look alike count a little
(`look_w`): 48.3% -> 49.9%, second half 57.0% -> 59.3% on a run that kept them.

**By look alone, cows are not passed between cameras.** MmCows (60 min, 4 cameras):
a cow seen by two cameras at once got one track in 0.1–1.4% of the cases, and every
looser `handover_min_sim` only merged different cows (1285 false merges at 0.5) —
from opposite corners a cow shows another side, and the fingerprint (trained without
cow ids) knows the view, not the cow. By place: one cow seen from two cameras is
within 1 m of herself in 63% of the pairs, two different cows in 0.7%. So: calibrate
the cameras (`floor_points`) before turning `[mct]` on; without calibration keep
handover off (`handover_min_sim = 0.8`).

**A plan from the cows' widths has the depth anyhow (`crosscam --depth auto`).** `autocalib`
straightens a camera's floor so that cows are one width near and far: that fixes the across, not the
depth along its view - the barn's cam1 had its 23 cows on a strip 3 m deep. `crosscam` finds, from
your labels, the stretch of the plan (1.5-32 times along one direction) under which a cow's two points
match best, and with `--depth auto` writes it to every camera of that floor and `link_dist` to the new
scale (docker/README.md: the barn's cam1-cam2, on 5 minutes it was not fitted on, 29% of the cows
right unstretched, 51% stretched 24x).

**Evidence, not seconds near (`[mct] link_rule = "llr"`).** The barn's cam1/cam2 floor
mapping puts a cow's true partner nearest in ~70% of the seconds; `link_share` asks for 60%
of the seconds near *and* no other cow within `link_margin`, which cows lying side by side
under such a mapping never give (a trial joined nothing). With `llr` every second two tracks
of two cameras are both seen adds the log-likelihood that they are one cow, from their floor
distance `d`:

    log( (1 - link_wrong) * link_spread² / (2 link_sigma²) * exp(-d² / (2 link_sigma²)) + link_wrong )

one cow's two points a normal of `link_sigma` (0: `link_dist` / 2.5) in all but `link_wrong`
(0.3) of the seconds, two cows anywhere within `link_spread` (0: 4 x `link_dist`) - a near
second counts for, a far one against (at most log 0.3), a wrong one costs little. A pair is
joined at `link_llr` (40) when the two cameras' tracks of this second, matched one to one by
their evidence (best assignment), keep it, and forbidding it costs that assignment
`link_llr_margin` (20): a row of cows seen shifted by half a stall is told by the row, which
no rule of one cow and her nearest can do. The joins weigh the evidence fading over
`link_window_s` (120 s): summed over whole lives, a cow's new track (her old one lost) was
outweighed by the hours her neighbour's track had had. `link_learn_offset = true` learns the
floor's bend between the two cameras from the pairs joined (median per `link_offset_cell`).

`python herd/mct_sim.py` tries the rules on a made-up barn where the truth is known (two cameras
facing each other over a shared strip, 40 cows, most lying in rows of stalls 1.2 m apart, each
camera's floor bent by up to 60 cm and 0.8-2 m off in 15% of the seconds, so that a cow's true
partner is the other camera's nearest in 50-70% of the seconds - the barn's cam1/cam2: ~70%;
minutes on any computer, not a pod). 30 min, 3 seeds:

| rule | IDF1 both cameras | cow on both at once, one track | track purity |
|---|---|---|---|
| `link_share` (the default) | 0.613 | 28.7% | 93.6% |
| `link_vote = 2` | 0.638 | 42.4% | 93.2% |
| **`link_rule = "llr"`** | **0.683** | **70.1%** | 91.8% |
| `llr` + `link_learn_offset` | 0.681 | 68.1% | 91.1% |

The joins it makes wrong are mostly two neighbours the bend swaps (each cow of the pair nearer the
other's point than her own, for minutes): place alone cannot tell them; the look can, once the identity
model tells cows apart across views. Learning the bend did not help here (it learns from joins already
made, wrong ones included) - it stays off. `mct_eval` scores `+llr`, `+llr+learn`, `~bent80+llr` and
`~bent80+llr+learn` on MmCows; the barn's verdict is `trial` with `link_rule = "llr"` on your labels.

How far to trust these numbers: a 30-minute run makes only ~20-25 joins across the two cameras, and
one wrong join of two long-lying cows moves IDF1 by a few points - the same rule on the same seeds
moved by up to ~0.07 when only the noise of the run changed (a camera's frames 1.5 s late: two wrong
joins of 25 fewer). Differences of a few hundredths here are noise; the large ones (the joined share,
the camera's tracker below) are not. All runs: `mct_sim` with a deterministic noise, the commands as
given.

**Each point its own uncertainty (`link_px`, off).** After Sternig et al. (Hough-homography): a
box's point is off by a few pixels, and a pixel far along a camera's view is metres of floor, under
it centimetres. With `link_px = 8` each floor point gets the covariance of `link_px` pixels (of a
1920 x 1080 frame; plus `link_px_sigma` of the box's size) through the floor mapping's derivative
there, plus `link_sigma`'s (then smaller, e.g. 30: the calibration's floor); two points are compared
by Mahalanobis distance under the sum of theirs. `link_learn_spread = true` replaces that, per
`link_offset_cell`, by the spread and shift of the pairs already joined there. `mct_sim
--perspective` (cameras looking along the barn from its ends, the errors put in the picture: 6 px +
2% of the box, 15% of the seconds 30-80% of it, the calibration up to 10 px off), 30 min, 3 seeds:

| rule | IDF1 both cameras | cow on both at once, one track | track purity |
|---|---|---|---|
| `llr` | 0.677 | 52.8% | 88.3% |
| `llr`, `link_sigma = 30` | 0.645 | 32.4% | 86.5% |
| `llr`, `link_sigma = 30`, `link_px = 8` | 0.673 | 50.9% | 88.5% |
| ... + `link_learn_spread` | 0.673 | 52.1% | 88.1% |

With the picture's errors 2.5x larger (15 px, the calibration 30 px): `llr` 0.663, `link_px = 8`
0.667, `link_px = 16` 0.671. Noise, both: the error that matters between two cameras is the
calibration's, smooth over the floor and the same for every cow there - a cow's two points are off
by it whatever the distance; where the cameras overlap both look from mid-distance, so the
per-point spread changes little. On the barn's trial (cam1-cam2 replayed, `link_sigma = 30`,
`link_px = 8`): 6 of the 23 labelled cows seen by both under one name, against 4 with `llr` alone -
too few to tell. It stays off; a better calibration of cam1-cam2 is worth more.

**Where the metre between one cow's two points comes from (`link_edge_weight`, `link_height_sigma`).** The
barn's corner cameras (`proj_mat`, 09 Nov, the 11 723 pairs of one labelled cow on two cameras at one moment):
the two cameras' rays through her box centres pass within 15 cm of each other (median, 90th percentile 45 cm) -
the calibration holds - yet her two floor points lie 70 cm apart (90th: 251), 55 cm along the farther camera's
view against 27 across it. Each point is the ray met at an assumed height (55 / 90 cm), and a camera 4 m up seeing
a cow 16 m away sees her ~10 degrees below its horizon: 10 cm of height is ~56 cm of floor along its view. The long
tail is the boxes: cut by the frame's edge (23% of the pairs) median 101 cm, 90th 369; partly behind a nearer cow
72 / 248; whole and clear 60 / 114 - 82% of the pairs over a metre have a cut or hidden box.
`link_edge_weight` (llr; 1 = off) gives a second's evidence of a box within `edge_margin` of the frame's edge that
weight. `link_height_sigma` (cm, llr, a `proj_mat` camera; 0 = off) gives each point an ellipse along its camera's
view, that much height through the floor's rate per cm of height (the point at both heights), as `link_px` does
for pixels. `trial --relink` on the 09 Nov barn (barn_rec.toml, labels_09_11_fixed): IDF1 50.3% as it was;
`link_edge_weight` 0 / 0.1 / 0.2: 54.3 / **55.8** / 53.3% (`edge_margin` 0.02: 52.1); `link_height_sigma` 20: 48.7%
(a cow on both cameras at once on one track 60 -> 67%, but neighbours joined), with `link_sigma = 30` 50.9%, with
`link_edge_weight = 0` 53.4-54.3%. The height's ellipse stays off.

**A hidden or cut cow's point from what of her box is hers (`link_points`, proj_mat cameras).** A box whose lower
part is a nearer cow's (another box lower in the picture over it, across 30% of its width) or that the frame's
edge cuts has its centre off the cow's; its top edge is still her back. `link_points` names, per kind of box
(`hidden`, `cut_side`, `cut_bottom`), the edge (`centre` / `top`) and the heights (lying, standing) her point is
taken from; a whole box keeps its centre at `body_height_*`. Fitted on half the 09 Nov moments and checked on the
other half, then both cameras by the same rule: a labelled cow's partner the other camera's nearest 71.4% ->
78.0% (cut at the side 50.5 -> 71.8%, hidden 63.0 -> 69.4%), her two points 70 / 251 -> 65 / 188 cm (median /
90th); the top edge for the hidden too: 76.3%, 63 / 156 cm. `trial --relink` (barn_rec.toml, labels_09_11_fixed):
IDF1 50.3% as it was, `link_edge_weight = 0.1` alone 55.8%, `link_points = {hidden = ["centre", 90, 90],
cut_side = ["top", 80, 160], cut_bottom = ["top", 180, 180]}` **58.0%** (with `link_edge_weight` 0.1 / 0.5:
56.6 / 55.1%; the hidden by their top: 53.0-53.5%). The barn sets that `link_points`, its cut boxes weighed in
full. Checked on the config the barn's trials play (barn_rec_plan.toml, its own calibration and clocks, `trial
--relink --overlap`) and on a second trial of the same recording (its tracks a little other): IDF1 53.1 -> 56.2% and
54.3 -> 59.5%; a third trial played with it live (the image rebuilt): 51.3 -> 51.0%. The three trials' own tracks
moved IDF1 by 3-8 points, more than most settings: the first two (the image of 23 Nov) had the same boxes and the same
first pass, and parted at 670-840 s of the second; the third (the image rebuilt 26 Nov) has other boxes from its first
second (the 4th decimal: the libraries). On the rebuilt image the second pass played three times (two with the
tracker's every input logged, one live with its own gallery) is the same to the last box over all 1776 s: a trial
there is one sample of its config, and a relink of it says what a setting does. One recording of 30 min, the heights fitted on it: check on another.

A relink reproduces its trial only with the trial's own config and flags: `--relink --overlap --config` the one the
trial played (the barn's: barn_rec_plan.toml), then its evidence is the live one's to the last digit and IDF1 within
0.3. And `docker compose run` plays the code built into the image (`docker compose build` after a change): a setting
the image's code does not know is ignored without a word.

**A cow's own height: tried, not kept.** Where one cow's two rays through whole boxes meet: 74 cm (median; 10th-90th
48-91), within one cow over a minute 6 cm apart, cow to cow 10 cm - so her own height (a joined cow's, the median of
her last 2-10 minutes) changes little: offline, the labels as perfect tracks, the partner nearest 78.0 -> 79.8%,
and `body_height_*` 70 / 85 instead of 55 / 90 as much (79.3%) with no code. `trial --relink` (barn_rec.toml with
the `link_points` above, 58.0%): the cow's height over 120 / 300 / 600 s 53.5 / 53.6 / 56.3%, heights 70 / 85
55.8%, both 51.2% - more of a cow on both cameras on one track (59 -> 63-65%), more neighbours joined. Not in the
code; 55 / 90 stay.

**A third camera that saw the two cows apart (`link_group_veto`, llr): tried, not kept.** Pairs of cameras are joined one pair at a
time; where four cameras see one floor (the barn's drinker), a's group and b's may already hold tracks of the other
two cameras. `link_group_veto` sums the recent evidence (faded with `link_window_s`) between every two tracks of the
two groups on two other cameras, the pair itself left out: under -`link_group_veto` the pair is not joined. Offline
(labels as tracks, one second at a time) the third and fourth cameras as a check: partner nearest 78.0 -> 79.5%,
where two neighbours are within 1.5x of each other 51.7 -> 55.9%. `trial --relink` (barn_rec.toml with the
`link_points` above, 58.0%): veto 20 / 40 / 60: 56.4 / 59.2 / 59.5%, **80-240: 59.9%**; the same sum added to the
pair's evidence instead (x 0.5, x 1): 58.0 / 58.6%, not kept. That gain did not hold: on the trials' own config
(barn_rec_plan.toml with `link_points`, `--overlap`) veto 80 gave nothing on either of two trials (56.2 / 59.5% with
and without), nor on barn_rec.toml's on the second trial (55.0% both). It stays in the code, off (0).

**A camera's track cut where it went over to another cow: tried, not kept.** A track holding two cows (cam2, cam4:
15-18% of the labelled boxes on another cow's track) shows it on the other cameras: its partner there (the other
camera's track her mutual nearest on the floor, within 110 cm, the next one 30 cm further) is one track for half a
minute, another the next, and no third camera's partner stays the same across. Cut there (offline, 09 Nov,
barn_rec_plan.toml with `link_points`): 131 cuts, a third where the labels change cow; the tracks named by their
majority 77.2 -> 85.2% IDF1 at best, the joined groups 67.6 -> 80.0% - but the names come from the gallery, which
made each cow of the first pass's uncut tracks, and a piece of 1-3 minutes has 1-3 bursts. `trial --relink` of the
cut stores: 56.2 -> 47.7-52.6% and 59.5 -> 49.4-56.6% (the cuts on two cameras at once only: the least lost);
with `--collect` 54.7 -> 49.4 / 54.5%, 54.8 -> 53.9 / 54.8%; the gallery made again of the cut first pass (offline
from burst_fp, the second pass's bursts named again: 41.1 -> 40.5-44.4%, the same made uncut 12 points under its
trial) no surer. Not in the code: the cows' look, not where the tracks break, names them.

**Priority zones of the floor (`[[priority_zones]]`, herd.py studio: tool Priority).** A place where some cameras see
the cows badly (the feed rail from behind the heads, half hidden) and others well: a polygon of the floor (the plan's
cm), drawn once - on any calibrated camera or on the plan - and shown on every camera, each camera set "high", "low"
or not set on it. Where a camera is low, its boxes' evidence with the other cameras counts `[mct] link_zone_low`
(0.25) and its confirmed bursts count `[identity] name_zone_low` (0.25) when a joined group is named
(report.track_map, collect.py); a high camera's bursts count `name_zone_high` (2). A burst's weight is kept with it
(bursts.zone_w: the zone where its cow stood, from its middle box); `trial --relink` weighs an older trial's bursts
by the config's zones. No zones: nothing changes. Tried on 09 Nov with a zone guessed from where cam1 sees cows
feeding (x 300-1500, y -100-200 cm; cam1, cam3 low, cam2, cam4 high), three trials' relinks: 59.5 / 56.2 / 50.4% as
they were; cam1, cam3 low in joining only 54.8 / 54.4 / 53.0, in naming only 59.5 / 56.2 / 51.0, both 54.8 / 54.4 /
51.6; with cam2, cam4 high too 51.1 / 53.8 / 52.2 - there cam1 and cam3 join cows well (cam1 sees most of the
feeding). The zone drawn in the studio along the whole rail (x 0-2580, y -150-350 cm; 44% of the bursts in it), cam2
and cam4 high: 55.8 / 56.3 / 50.4% (high 1.5 alike); cam1, cam3 low too 47.3 / 54.7 / 52.0; every camera low in
naming only (0.25 or 0.05) 56.4 / 56.0 / 51.0 - none better. At the rail every camera names badly: its confirmed
bursts right 46-62% (cam1), 35-52% (cam2), 58-73% (cam3), 49-66% (cam4) against 72-100% elsewhere, cam2 the worst -
so no camera there is one to trust, and weighing the rail's bursts down does not help either: the groups the rail
mixes (cows packed head to head, one camera's track onto a neighbour) are wrong before any name.

**A cow one camera misses at the rail, filled in from another: tried, not kept.** 74% of the labelled boxes are at
the rail; there cam1 and cam3 miss 34% / 42% of the cows (cows seen from behind, only the backs), cam2 and cam4 6-7%,
and cam2, cam4 put 16-20% on another cow's track. Every cow cam1 or cam3 missed there the other two saw. Offline (three
trials, the joins as relinked): where cam2 / cam4 see a cow at the rail and cam1 / cam3 have no box within 120 cm,
a box there - her floor point taken into the camera at her body's height, the camera's own median box size at that
place - under a track joined to her group: not found 1595 -> 1318, IDF1 59.5 -> 59.1, 56.2 -> 55.9, 51.0 -> 50.7%;
relinked with the filled boxes instead 58.4 / 53.3 / 49.7; only for groups with a sure name (80% of 4 bursts or
more) +-0.1. Of 277 filled boxes on a labelled cow 190 fell on a neighbour: the floor between two cameras is known to
50-100 cm there and the cows stand ~75 cm apart. A box placed by geometry needs the geometry finer than the cows'
spacing.

**A camera's own tracker at the rail (`[tracker]`): `iou = 0.5` measured best.** The second pass played again from
the video (the gallery of `trial_new_labels_2`'s first pass, `barn_rec_plan.toml` without zones, `--overlap`; one
replay each, ~25 min): as it is (`iou` 0.3) 49.0%. `iou` 0.5: 52.2% (cam2 54.2 -> 55.1, cam4 50.1 -> 58.2, cam3
45.6 -> 42.9); at the rail the boxes on another cow's track 817 -> 553 (cam2 16 -> 11%, cam4 20 -> 13%, cam1 15 -> 9%),
missed the same; wrong names 2939 -> 2335, unnamed 104 -> 623. `iou` 0.6: 51.2% (cam2 58.9, wrong names 2003, unnamed
1142 - a track broken more often has fewer bursts to be named by). `low_score` 0.15: 52.2% for another reason - missed
at the rail 1291 -> 810 (cam3 42 -> 22%, cam3's IDF1 55.1) but on another cow's track 817 -> 1223 (cam4 29%);
with `iou` 0.5 together 46.2%. `max_age_s` 2: 43.7%. The tracker's switches at the rail are cows standing still, a
neighbour's box overlapping hers by 0.3-0.5: a stricter match keeps them apart; a weak box let in at the rail is as
often the neighbour's.

**Each camera its own tracker (`[[cameras]] iou`, `low_score`): tried, not kept.** A camera's entry may set its own
`iou` and `low_score` (over `[tracker]`'s). The same replay: `iou` 0.5 everywhere, `low_score` 0.15 on cam1 and cam3
only: 48.4% (cam3 at the rail missed 19%, but 30% on another cow's track); cam2, cam4 at `iou` 0.5 and cam1, cam3 at 0.3
with `low_score` 0.15 - each the setting it measured best with - 47.2% (cam2 60.3, but cam1 53.7, cam4 52.6, wrong
names 3269). cam3 at the same settings as in the `low_score`-everywhere replay (55.1) names 46.1 here: a camera's
IDF1 follows the joins with the other cameras as much as its own tracks, and one camera's weak boxes on a neighbour
carry over to the others' names. `iou` 0.5 on every camera, no `low_score`, stays the best measured (52.2%).

**A track named by half its bursts, not two thirds (`report.track_map` min_share 0.5): kept.** A camera's confirmed
bursts in a group name it when one cow has `min_share` of them. The eight replays above scored again (no play, only
the naming; IDF1 against 2/3): 0.5 (a tie: the first cow by name) +1.75 on average, better in 6, worst -0.5 (base
49.0 -> 48.5; `iou` 0.5 52.2 -> 55.8, unnamed 623 -> 164, wrong names 2335 -> 2364; `max_age_s` 2 43.7 -> 48.8);
over half strictly (0.501) +1.0, worst -1.3 - on `iou` 0.5 none: its whole gain is ties. An unnamed track is all
missed; a named one counts if right more than about a third of the time. Not kept: each vote weighed by its burst's
margin (capped 2): -1.65 at 2/3, +-0 at 0.5 (+2.5 on two replays, -6.0 / -5.5 on others); the tentative bursts'
votes too at 0.3: -0.2 at 2/3, +1.15 at 0.5 (worst -1.8). `p` of a confirmed burst is ~0.99: nothing to weigh by.
The night's merge by place still compares names at 2/3 (pipeline: a wrong merge is hard to undo). One recording,
one gallery: ~+2 is the size, not the number.

**Two groups seen together on one camera not given one name (`report._one_name_each`, `ONE_NAME_SHARE` 0.6):
kept.** Each joined group was named by its own votes alone; the old check moved a group only to another name its
cameras gave it, and only if free - so a group named by almost nothing kept a name another group held by twenty
bursts. The v2 trial on rec_09_11: 36 pairs of groups alive together on one camera under one name, 2990 of 8178
named boxes (37%) sharing their name with another box of their frame (676 of 680 frames). E.g. cam4's track 20,
its own bursts -04 4 / -12 3 / -13 2 (unsure), named -10 by one burst of two of a cam2 track joined to it for 3
minutes (a tie at 0.5), beside the group 20 bursts named -10; that track was cow 10's until 12:16:18 and cow 5's
after (the camera's tracker), so cow 5 showed as -10 beside cow 10. Now (collect.name's rule) the (group, name)
with the most bursts first; beside a group that took its name, a group takes another of its names only where no
group beside it has it, and keeps its own unless it spent 60% of its life beside the holder; with none, no name.
The naming alone scored again (IDF1 against the old check): the v2 trial 66.0 -> 75.1% (right boxes 5444 -> 5770,
wrong names 2632 -> 1201, unnamed 163 -> 1268; cam1 67.2 -> 76.4, cam2 66.7 -> 75.5, cam3 56.6 -> 65.3, cam4 75.0 ->
81.8); the same trial with v1 58.4 -> 61.2%; the eight replays +0.4 to +3.7, +1.85 on average. The share: 0 (never beside the holder) +9.6 on v2 but -1.3
on average on the replays, to -4.3 - a track switched to a neighbour for its last minutes was right before, and
lost every right minute; 0.3 +0.9 (worst -1.3); 0.45 +2.1 (worst -1.1); 0.75 +0.75; 0.9 +0.3. A cap on how much
weaker the loser's votes must be (a half, a quarter): no better than the share.

**No 60% leniency for a name its cameras tied (`ONE_NAME_MARGIN` 0): kept.** The trial on the rebuilt image
(rec_09_11, v2, 77.7%): your cow 6 under -08 on cam1-cam3, 169 boxes, all wrong - the name -08 is cow 12's (512
boxes, 48 bursts). Her group (4 cameras, 12:02-12:16) had 2 bursts -08 and 2 -05, none of her own; its cameras
tied and the name order gave -08. Beside -08's holder on cam1 and cam2 for 483 s, 32% of its 1523 s - under 0.6,
so it kept -08. Now a group's own name is kept beside its holder only if its cameras gave it by more bursts than
their next name; a tie takes the other name or none. The trial 77.7 -> 77.9% (wrong names 1023 -> 732, unnamed
1229 -> 1689; cam3 64.2 -> 67.4, cam2 83.4 -> 80.8), -08 no longer on two of your cows; the v2 trial (old run)
75.1 -> 75.1; the eight replays +0.24 on average, never worse (0 to +1.3). A margin of 1 or 2: +0.9 on the trial
but -0.15 on average, to -2.9; a tie counted over all the group's bursts (not only its cameras' names): -0.5, to
-2.2; at least 3 bursts of its own: +0.2, worst -0.8 and -1.1 on the v2 trial.

**The gallery's claims off (`identity.claim_s` 0, was 120): kept.** A cow confirmed on a track was held by it for
two minutes; another track seen at the same time got her only with a burst surer by 0.08 - but `p` saturates
(575 of 777 confirmed bursts at 0.999 or more), so no burst was ever surer: the first track confirmed kept her,
right or wrong. rec_09_11 (v2, trial 77.9%), its 242 claim-kept with both tracks labelled: 123 took the cow from
her own track (85 left unknown, 37 given another cow - e.g. cam1 12:03, cow 11's track confirmed as cow 10's -02,
cow 10's own -02 burst then given -12), 45 kept her where she was, 74 neither. The second pass replayed from the
trial's first-pass gallery: no claims 77.9 -> 82.2% (right boxes 5818 -> 6420, unnamed 1689 -> 1021, wrong names
732 -> 798; cam1 80.1 -> 84.7, cam2 80.8 -> 81.5, cam3 67.4 -> 75.4, cam4 81.8 -> 86.5); claims compared by `sim`
instead of `p` 79.9%. v1 (its own trial's gallery): 61.2 -> 64.6% (every camera up, wrong names 1347 -> 1280).
One pen and one recording; two cows at once on two tracks are kept apart by the naming (`_one_name_each`).

**The joins with cam3 made stricter: tried, not kept.** With the claims off (82.2%) 1021 boxes have no name, 740 of
them in groups whose name another group held - most of them mixed (#13: cows 7, 9 and 3 from four cameras). Every
join of the relink judged by the labels (tracks' main cows): wrong cam3-cam4 13 of 28, cam2-cam4 6 of 26, the
other pairs 0-2 of 14-28; a join is made when the faded evidence crosses `link_llr` (40), so the wrong ones as
the right ones sit at 42-46. `trial --relink` of 8 stores (the two claims-off replays, trial_tie,
trial_detector_v1, four replays of v1): `link_llr` for cam3-cam4 alone 120: -1.1 on average (to -3.7);
`link_group_veto` 80: -0.3 (to -3.3); `link_contra` 0.5: -10; `link_llr` 60 / 80 / 120 on one store: 82.6 / 80.7 /
83.1 - noise. Even every wrong join refused by the labels: 82.2 -> 85.3, 77.8 -> 78.9, v1 64.2 -> 63.2, the unnamed
boxes 1021 -> 1085: those cows are unnamed because they are not recognised, not because of the joins. The cameras'
clocks as measured (all `time_offset_s` 0, what the linker's lags say): 82.2 -> 81.6.

**rec_first10 with its two cameras joined.** `barn_first10.toml` had `[mct]` off (no floor for the cameras of
23 Oct); barn_own.toml's calibration of 30 Oct is theirs (the same `exclude`; crosscam from the labels, cam2 onto
cam1, depth x4). One cow's two points on the labels 53 / 166 cm apart (50th / 90th), another cow nearer 32% of the
time (the pen packed). `trial --relink` of the trial without joins at `link_dist` 70-230: 67.5 / 67.8 / 68.8 (110) /
66.2 / 67.1 / 66.5 / 64.8 / 61.1%. The trial with the joins (v2, claims off, 110): IDF1 over both cameras 52.7 ->
72.3% (cam1 73.9 -> 77.5, cam2 73.3 -> 78.9; unnamed 580 -> 84, wrong names 773 -> 593).

**rec_first10's floor stretched again (`crosscam --depth auto` on its own labels).** Its trial drawn pair by pair
(cam1 | cam2, the labelled moments): joined groups held two cows on the two cameras at 296 of 814 moments seen on
both - 3 with 15, 8 with 9, 1 with 2, 8 with 6 - each joined from the start and kept. The linker chose the
nearest: cam1's 8 lay 16 cm from cam2's 6 and 225 cm from cam2's 8. The cows' two points apart along one diagonal
of the plan, one way for cows near cam2, the other for those far, up to 1-4 m in the middle of the pen (the ones
at cam2's right edge within 25 cm): the depth, again. Fitted on one 5-minute half of the labels, checked on the
other: the plan as it was matched the right cow 68% / 56%, stretched (4x along 60 / 45 deg) 80% / 74%; cam2 put
onto cam1's floor anew (`--apply --onto cam1`, one homography) 61% / 58% - worse. `trial --relink` (which gives the
trial's own number: 72.35 with the old floor), scored on the half not fitted on: 76.0 -> 77.5-82.3 and 74.9 ->
77.5-83.4 at link_dist 110-233. Fitted on all of it: 6x along 60 deg; relink at link_dist 145-500 74.8 / 77.1 /
76.8 / 78.7 (320) / 79.2 / 76.7 - kept 320. IDF1 72.3 -> 78.7% (cam1 77.5 -> 79.5, cam2 78.9 -> 79.1); boxes on a
group joined to another cow's 272 -> 108, wrong names 593 -> 389, unnamed 84 -> 122; one cow, one name on both
cameras at once 600 -> 792 of ~1000. Fitted on the recording it is scored on: the halves' numbers are the honest
ones. What is left: the detector's misses (211, cam2's far right corner, cows of 40x50 px behind the rail; cam1
sees them), a camera's track going over to another cow (150, cam2's far rail), names (146 another's, 107 none).

**Masks in place of boxes for the camera's tracker (Mask R-CNN, COCO): tried offline, not kept.** torchvision's
`maskrcnn_resnet50_fpn_v2` (COCO weights, no training) on the 680 labelled frames, each labelled cow given the mask
of the animal detection that fits her box (box IoU 0.3). A mask for 99% of cam2's and cam4's cows, 79% / 76% of cam1's
and cam3's at the rail (the backs). Two neighbours at the rail in one frame overlap far less as masks: box IoU 0.13-0.19
(over 0.3: 4-18% of pairs), mask IoU 0.03-0.06 (2-6%). But the tracker's own question - a cow at the rail, a
neighbour near, 10 s later: whose box overlaps hers most - the labelled boxes answer it already: she 94%, a
neighbour 3% (4152 cows); masks she 86%, a neighbour 4% (a mask changes shape more than a box, and a fifth of
cam1's and cam3's have none); her margin over the neighbour the same (+0.52-0.61 either way). So the switches at the
rail (11-13% of cam2's and cam4's boxes on another cow's track at `iou` 0.5) are not two true boxes overlapping: they
come where the detector's boxes are not the cows' (two cows in one box, a cow missed) and where a track lost is
taken back by look. A second model on every frame for the GPU would not pay.

**Where a camera's track goes over to another cow at the rail (cam2, cam4, the `iou` 0.5 replay).** A switch: a
track on cow A at one labelled moment, on B at the next two; the second it went over: the first its box overlaps B's
labelled place more than A's; what the camera's boxes were then. 71 switches, 1405 labelled boxes on the wrong cow
after them: the track's box between two cows of a packed row (A's and B's labelled boxes overlapping each other by
about half; the detector's box half on each, a second later half a cow along; a box over both counted in it) 38
switches / 656 boxes; the detector lost A and the track took the box beside 11 / 311; taken back after a gap
(1-5 s or more) 15 / 245; B walked into the place 7 / 193. Seen on the frames: the same pairs again and again
(cam4's cows 5 and 7, 4 and 5), cows standing side by side in the row the camera looks along. By distance (the
labelled box's height, quarters): cam2's farthest quarter 21% on another's track and 22% missed, the next 9% / 4%,
the nearer 1-10% / 0.5%; cam4 8-16% in every quarter (1.3-1.9 neighbours over each cow's box everywhere along its
row). So it is the detector's boxes in a packed row, more than the tracker or the joins: training it on the rail
(8300 labelled boxes there), or tiles (`[[cameras]] tiles`, ~3x the detector's time: cam2's far cows) - none here.

**The detector fine-tuned on the barn's labels (v2): kept beside v1.** v1 = `detector_rfdetr_large_zenodo_mmcows_
opencows_ft/best` as it was; v2 = `..._ft_rail/best`: v1's weights trained 12 epochs on `labels_09_11_fixed.json`
(`herd.py boxes export --block-min 5`: 531 frames / 6560 cows to train, 149 / 1770 held out by 5-minute blocks of a
camera; no cam4 among them) on the 6 GB laptop GPU - batch 1, 8 accumulated, activations checkpointed, one scale,
lr 5e-5, ~20 min (`train_rail.py` beside it; an image `herd:latest` + `rfdetr[train]==1.12.1`). No `box_calib.json`
for v2 (v1's is fitted to CBVD-5's habit). The test: `boxes_first10` (23 Oct, cam1 and cam2 placed as they were then
- other views, cows nearer; 120 frames, 2879 cows; neither has seen them), `barn_first10.toml` (every setting of
`barn_rec_plan.toml`, the two cameras' own `exclude`, `[mct]` off: no floor for them, `max_cows` 30). Boxes at the
config's 0.35 (IoU 0.5): found 79.8 -> 90.6% (cam1 74.0 -> 93.0, cam2 84.8 -> 88.5), right 92.0 -> 92.3%, F1 0.855 ->
0.914 (missed 582 -> 271, extra 199 -> 217); the best F1's threshold 0.35 for v2 (0.3 for v1). The rail's held-out
blocks (the same recording - flattering): found 76.3 -> 97.2% (cam3 64 -> 98), F1 0.847 -> 0.962. The trial on
rec_first10 (both passes, scored on labels_first10; per camera, `[mct]` off so a cow has a name per camera): cam1
IDF1 56.7 -> 74.6%, cam2 76.1 -> 72.7% (not found 484 -> 204, unnamed 556 -> 527, wrong names 621 -> 818; right
boxes 1610 -> 1866). One 10-minute trial; cam2's -3.4 is within what one gallery's luck moves. (With `max_cows` 13
from the plan config only 13 of the 30 cows got names: cam1 42.7 -> 49.4, cam2 56.5 -> 55.1.) The trial on rec_09_11
(`barn_rec_plan.toml`, only `weights` changed; v2 there scores on the frames it learnt from - flattering): IDF1 58.4 ->
66.0% (not found 1587 -> 90 boxes, cam3 50.9 -> 56.6, cam4 57.5 -> 75.0); with the naming below 61.2 -> 75.1%.

**Each point its own uncertainty, on the corner cameras (`link_px`, `link_px_sigma`): not kept.** The same
`trial --relink` (with `link_points` and `link_group_veto = 80`, 59.9%): `link_px_sigma` 0.05 / 0.1 / 0.2: 56.2 / 56.3 /
50.5% (0.1 with `link_sigma = 20`: 57.3%); `link_px` 4 / 8 / 12 with `link_sigma = 30`: 52.3 / 58.7 / 58.6%, 8 with
`link_sigma` 20 / its default: 58.6 / 52.0%. At `link_px = 8`, `link_sigma = 30` fewer moments of two cows on one
track (23 -> 16%) and more of a cow on both cameras on one track (59 -> 68%), but IDF1 a point lower and its
neighbours anywhere from 52 to 59: it stays off.

**Moving together as evidence: tried, not kept.** A cow's floor move between two labelled moments (10 / 20 s apart,
she walked 80 cm or more) is off by 126-130 cm between two cameras (mean): the point's error changes as she walks
(posture, the cows in front), so it does not cancel - by her move alone the partner nearest 32-38%, place and move
together 67.3 -> 67.3% (10 s), 69.8 -> 70.3% (20 s). When she moves tells more (autocalib's correlation of the
per-second speeds in her own box heights, the trial's tracks, the labels naming them): two cameras' tracks of one
cow 0.40 (median), of two cows within 3 m 0.17; a veto under 0.1 would stop 41% of two cows as near as one cow's
two points, and 16% of one cow's. In the linker (a join vetoed when both moved over the last 120 / 300 s at a
correlation under 0 / 0.1 / 0.2, clock lags within 3 s) `trial --relink`: 59.9 -> 60.3-60.4% - noise; most pairs
lie still. Not in the code.

**A cow's points from an animal pose model, untrained on cows: tried, not kept.** ViTPose++ base
(`usyd-community/vitpose-plus-base`, its AP-10K expert: eyes, nose, neck, tail's root, shoulders, elbows, knees, hips,
four paws) on every labelled box of the 09 Nov frames (8 329 boxes, 140 s on a laptop RTX A3000): the floor point
from the paws at the floor, the neck and tail's root at the back's height, or the shoulders and hips, else the box's
(`link_points`). A labelled cow's partner the other camera's nearest: 78.0% by the box's edges; paws (score 0.3 /
0.5 / 0.7) 54.9 / 60.4 / 69.2%, neck and tail 76.5%, shoulders and hips 70.3%. Where both cameras found her paws
sure (639 pairs) her two points 66 cm apart by the box, 137 by the paws at the floor, 81 at best taken at 40 cm: the
paws land on legs and knees, near and far ones mixed. Points of the body would need a pose model taught on these
cameras' cows (labelled keypoints); the box's edges stay.

**One swap must not keep a cow apart for good (`link_strayed`, 10).** Two tracks of one camera that lived
at the same time are never one cow - so when a camera's track of a joined cow swapped onto her neighbour and
went on there, the cow's new track on that camera could never join her other camera's again: her old track
still sat in the group, beside the new one. With `link_strayed` a join refused only by such a track takes it out
of its group instead, when its recent evidence with the group's other cameras is under -`link_strayed` (it is
with another cow now). The barn's three trials of 23 Oct played again (`trial --relink`): IDF1 66.3 -> 67.8%,
71.2 -> 72.5%, 71.1 -> 73.1%; a cow on both cameras at one moment under one name 54 -> 59%, 62 -> 70%,
55 -> 64%. 20 alike, 40 worse; `mct_sim` 0.683 -> 0.688, the wrong joins 421 -> 386.

**A join the evidence turned against is undone (`link_rival`, 200).** Joins are for good, and a join made in
the first seconds can be wrong: the barn's cows 6 and 9, standing side by side, were joined crossed (cam1's
track of 6 to cam2's of 9 and back) and stayed so for ten minutes while the evidence went the other way (the
crossed pairs -33 and 924, the right ones 1518 and 1389). With `link_rival` a join refused only by a track of the
same camera in the other group takes that track out when the newcomer's evidence with the group's other cameras,
summed, is `link_rival` above its own, and a second together at least half as good (a neighbour lying 1.2 m off
for hours sums up as much as the cow on a shorter track; a second at a time she is several times better). The
barn's four trials of 23 Oct played again: IDF1 67.8 -> 68.2%, 72.5 -> 74.0%, 73.1 -> 77.7%, 71.9 -> 76.1%; a cow
on both cameras at one moment under one name 62 -> 74% (trial_36). `mct_sim`: IDF1 alike (0.688 -> 0.692), one
track on both 73 -> 79%, but two cows on one track 386 -> 553 seconds - the four trials are one recording:
check it on another of yours (`trial --relink` with `link_rival = 0` against the default).

**A handing over is one cow (`link_overlap_s`, 60).** The barn's cow 19 lay with her neighbour in one box for
4.5 minutes on cam1; then the detector split them - her own box, a new track - and the old track lingered 31 s on
the neighbour's part and ended. 31 s of two tracks at once kept her two cameras apart for the rest of the
recording. Two tracks of one camera alive together at most `link_overlap_s`, the earlier one ended (gone 10 s)
before the later, may be one cow now; and any group holding two tracks of one camera seen at the same second (a
track taken back after a join, or a handing over that was none) is taken apart, the one with less recent
evidence with the group's other cameras leaving (before, a track taken back late could leave two cows in one group
for minutes). The barn's four trials relinked: IDF1 68.2 -> 69.0%, 74.0%, 77.7 -> 79.1%, 77.5 -> 78.9%; cow 19 on
one track on both cameras 27 -> 56 of 56 moments; `mct_sim` alike (0.692 -> 0.693).

**A track gone off with another cow, taken out without a join asking (tried, not kept).** rec_09_11's moments drawn
camera by camera (the claims-off replay): at 12:15 cow 5 at the drinker was one group on cam1 and cam4 and another
on cam2 and cam3 - cam3's track had gone over from cow 4 to her at the rail and taken cam2's track of her along into
cow 4's group, cam1 still on cow 4 four metres off. A group's tracks on two cameras over 3 m apart at once: 4% of
87585 pair-seconds, some for minutes (267 s apart, 13 near). `link_strayed` takes such a track out only when it
stands in the way of a join. Every second instead (any track seen whose recent evidence with its group's other
cameras is under -X leaves, the weakest one a group a second): rec_09_11 82.2 -> 80.2 / 80.3 / 81.5% at 20 / 50 /
100, rec_first10 (recalibrated) 78.7 at all three. Not kept. The same replay's other checks held: two tracks of
one camera at once in one group only as `link_overlap_s` hands over (15 pairs, 1-13 s; first10 one of 31 s, the
newer track itself gone over from cow 12 to 11); no box between two cameras' masks unseen by both (first10's 67
cow-moments counted by none are all the detector's misses); one name on two groups seen together on one camera
only where `ONE_NAME_SHARE` keeps it (11 pairs, 3-44% of the later group's life beside the holder).

**The boxes found without a name: why, and what did not help (tried, not kept).** rec_09_11's claims-off replay
(82.2%) finds 1021 of your boxes and names none of them (`trial` explains each group on the boxes page: the name
`_one_name_each` took and who holds it, or what its bursts said). Against your labels: 564 lost a name that was
wrong - the group beside them held it rightly; 176 lost a right name, but each such group is several cows (a camera's
track gone from one cow to the next and back: 3-7 of your ids on one group), so its boxes come back half wrong; 192
are groups whose sure bursts name a different cow each (one of 48 boxes, all your 9: three sure bursts, three cows);
75 have no burst at all (tracks of seconds). So an unnamed box is mostly the rule declining a wrong name. Tried: a
group left with none takes the name most of its bursts gave it (`ONE_NAME_FROM_VOTES`, at 1-3 bursts): the nine
replays -0.04 / 0 on average, first10 unchanged. The gallery: 90% of its bursts are its cow's (2988 of 3330 by your
labels; its worst cow two thirds one id). Cleaned before the second pass (offline, the kept fingerprints decided
again): a cow's track pieces nearer another cow's on that camera dropped - 82.2 -> 76.6 / 68.0% (margin 0.05 / 0;
what it dropped was another cow's 17-20% of the time, 10% by chance), moved there 72.1; single far bursts dropped
81.4; even exactly the bursts your labels give another id dropped: 79.3 (696 unnamed, but wrong names 798 -> 1220 -
a purer cow is matched more readily, rightly or not). The next step is the fingerprints themselves (more of a cow's
sides in the gallery: `--seed-labels`), or tracks that keep their cow.

**A joined track asks its other camera (`link_cross_w` 0.2, `link_cross_confirm` 2).** On 19 Oct three cows
side by side swapped tracks on cam2 (one walked in front of another and hid her: the hidden cow's track, waiting
at her place - `still_s` - took the walker's box, an unsure one because a merged box held it) while cam1 saw each
where she was. A camera's track joined across cameras now chooses its box with the other camera's word: where
its joined track there sees the cow now (the pair's own offset over the last minute taken off), in sigmas of
`link_cross_sigma` (0: `link_sigma`, else `link_dist` / 2.5) - a bonus of up to `link_cross_w` for a box right
there, and a box taken other than by overlap (at her place when lost, taken back, an unsure box) only if her
other camera sees her within `link_cross_confirm` sigmas, and never one another joined cow's other camera says
is hers. Both cameras' tracker played again over the trials' boxes: on 19 Oct none of the three swapped, a cow on
her own track cam2 88 -> 92% (changes 7 -> 3); on 23 Oct cam1 56 -> 68%, a cow on both cameras in her one group
51 -> 59%; `mct_sim` one track on both 80 -> 83%, two cows on one track 554 -> 378 seconds. `link_cross_veto`
(no box at all farther than that many sigmas) helped 19 Oct but lost on 23 Oct, where the two floors lie
farther apart: off. A wrong join can lead a track astray with it - the joins' own rules undo those.

**A walker's box goes back to the walker (`walker_size` 0.2).** 23 Oct, cam2: cow 13 walked up to cow 23, who
had stood still for 270 s, and stopped in front of her. For a second their boxes ran into one; cow 13's track lost
hers, cow 23's track took it - cow 23's box had been one size all along (0.111 +- 0.003 of the frame), this one
was 23% taller - and followed cow 13 for the rest of the recording (cam1 the same with cows 17 and 14). With the
camera's Kalman tracker on, a track still for `still_for_s` whose box this second is `walker_size` taller or
shorter than its own over the last minute (that minute one size, within `walker_stable` 5%), while a track lost
`walker_s` (5 s) ago at most was walking (`walker_speed`, 0.15 box heights a second) and its speed puts it on that
box better than the still cow's own place, at a size nearer its own: the box goes back to the walker, and the
still track waits for its cow at her place (`still_s`, `still_long_s`). The three trials of 23 Oct replayed (both
cameras' trackers and the linker over their boxes): it fires once or twice a recording; cow 13 on her own track 20
-> 39 of 42 moments, cow 23 6 -> 22 of 43, a cow on both cameras in her group 54 -> 57% / 53 -> 55%, no other cow
changed; 19 Oct and `mct_sim` unchanged (it never fires there). Looser (a crowd's boxes running together, a cow at
the frame's edge, a "walker" only jittering) it fired a dozen times on cam1 and lost 5 points there - hence the
one-size minute and the walking speed.

**How wide (`link_dist`).** llr's sigma is `link_dist` / 2.5: at 230 (what `crosscam --depth` said with a margin
for minutes it had not learnt from) a neighbour 1.3 m off still adds +2.6 a second against the cow's +3.5 - the
barn's cows 25 and 35 of 19 Oct, joined crossed in the first two minutes (25 then hid 35 on cam2), stayed so. The
two recordings played again (`trial --relink`) at 110 / 140 / 160 / 180 / 230: 19 Oct IDF1 78.2% at 110-180 (a cow
on both cameras under one name 92%) against 78.1% (82%) at 230; 23 Oct 78.0 / 79.4 / 79.7 / 79.5 / 78.9%. 160 for
the barn's cam1-cam2; `crosscam --depth` now says about 2.1 x one cow's two points' median distance (no margin).
Yours: `trial --relink` at a few values - minutes, no GPU.

**Two cows named crossed get a name each.** While two cows' joins were crossed the gallery named them so (the
barn's cows 25 and 35 of 19 Oct: cam1 -18 / cam2 -07 and cam1 -07 / cam2 -18); the joins put right, each group
held both names and took the one with more bursts - both -07. Two groups alive at once on one camera, each named
A by one camera and B by the other, the other way round, each camera all but sure (90% of its bursts): each takes
one, the way most of their bursts say. 19 Oct relinked: IDF1 78.2 -> 80.2%; the four trials of 23 Oct unchanged.
Any other two groups alive at once on one camera that took one name (23 Oct: cam1's gallery named cow 8 as cam2's
had named cow 6 - both -01 for 975 s): the one whose other name (its cameras named it differently) costs it less to
take, takes it, if no group beside it has it. trial_39 of 23 Oct: IDF1 77.4 -> 78.9%, one cow twice on one camera
975 -> 2 s; the other trials unchanged (one -0.1).

**The gallery's claims see the joins.** A cow confirmed on one track is held by it for `claim_s`; another track
seen at the same time gets her only with a surer burst. "At the same time" was one camera's: a cow on cam1 could
take a neighbour cam2 held, though cam2's track of hers was alive beside cam2's track of the neighbour. trial_39 of
23 Oct: cow 10 (cam1 and cam2 joined, 43 moments) was never enrolled - her bursts went to cow 12 (-03) and cow 11
(-10) at 0.92-0.98 while those two were held on cam2, and her group was left without a name 40 of 43 moments. The
claims now also ask the linker: two tracks whose joined groups hold two tracks of one camera alive at once are two
cows (`TrackletLinker.two_cows`), so her bursts go to the next cow or a new one. Only a full `trial` shows it
(`--relink` keeps the names; the fingerprints are not stored).

**A cow between two masks is counted by one camera (`count_holes`, on).** Each camera counts only its mask, and
the masks are drawn on two pictures: where the floor mapping is 1.5-2 m off their edges do not meet. 23 Oct, the
barn's masks: 286 of 859 cow-moments of your cows were in neither mask - tracked by both cameras, counted by none,
no burst, no name (cow 14 after 420 s). The camera's tracker never minded the mask (it tracks in `tracking_mask`;
the linker joined as many tracks with the masks as without): what changed is who counts. Now the linker, which has
every camera's boxes of the second, says it: a box in its camera's mask, as ever; one outside it, where another
camera also tracks, is counted here when nobody counts her where she is - joined to the other camera's track there
outside its mask too, by the camera whose box of her is the bigger (the same answer on both, never two); not
joined, when the other camera has no box within `count_dist` of her in its mask (0: 2.5 x `link_dist` - her two
points lie 2-3 m apart where both cameras see far; at 1.5 x, 51 cow-moments were counted twice), and of the boxes
near outside theirs, hers the biggest. A cow so counted gets her rows and bursts there; the gallery's "counted by
two cameras at once: two cows" (`counted_apart_s`) still reads the masks alone. Floor only one camera tracks, left
out of its mask, stays uncounted. Replayed with the barn's masks: counted by exactly one camera 66 -> 78% (by none
286 -> 169, by both 2 -> 23). `trial` scores such a box on the camera that counted it, and says how many of your
cows no camera counted ("your cows counted by no camera", `counted_by_none`).

**A camera of its own tiles (`[[cameras]] tiles = true`).** The barn's cam4 of 19 Oct missed 32% of the labelled
cows; of those inside its tracking zone two thirds (131 of 197) lay in one box with a neighbour - a row of far cows
the detector saw as one (small: 0.4% of the frame against 0.9% for those found). `[detector] tiles` (the frame
whole and in square tiles, far cows ~1.8x wider) costs every camera ~3x the detector's work; a camera's own
`tiles` turns it on for that camera alone (its seconds, the frames between, its bursts; studio and the zones page
show its cows so too). Check it with `trial` on your labels.

**A camera unsure of a joined cow's name no longer undoes it.** `report.track_map` named a joined group only when
every camera's bursts had a two-thirds majority: the barn's cow 10 (cam1 4 bursts to 3, cam2 2 to 0) went unnamed
for the whole recording. Now the cameras that are sure name her, the unsure one left out (none sure: all the
group's bursts together, two thirds). trial_36: IDF1 76.1 -> 77.6%, boxes found but unnamed 3% -> 1%.

The store keeps each camera's own tracks (`seconds`, `bursts`); the joins are `track_links`, which the reports
follow - the gallery sees the joined track at once. Before 2026-11-02 a joined camera's rows were written
under the other camera's track: a join could not be undone and `trial --relink` on such a trial was wrong.

**One cow under two names, made one by where she stood (`cow_merge_llr`).** Each camera's
gallery names a cow by the side it sees, so a cow that walks from one camera's floor to the
other's is enrolled twice unless her two tracks were joined at that moment. With `llr` the
linker writes every pair of tracks' evidence to `track_evidence`; at night
(`pipeline.merge_by_place`, before the gallery's own night; `trial` after its second pass)
the evidence is summed per pair of names (`mct.cow_merges`: track -> cow from the bursts),
so many short visits to the overlap add up where no single pair of tracks was enough. Two
names are one cow at `cow_merge_llr` (200), `cow_merge_margin` (100) ahead of every rival (a
name seen at the same time as the partner), never two names seen at the same time: the gallery merges
their prototypes and fingerprints (`Gallery.merge`), the store aliases the old name
(`cow_aliases`; the reports follow, `store.unalias_cow` undoes it), the night's event says
`merged_by_place`. In `mct_sim` (30 min, 3 seeds, each camera naming its own side perfectly) it
made 32 of the 106 cows seen by both cameras one name and put 2 names into another cow (at 60 / 30:
39 cows, 3 wrong) - the hours a cow spends in the overlap are what it needs, so it grows with the days.
Identity within one camera's view is the easy part (one side, another
day: 96%); which of one camera's names is which of the other's is a slowly changing
one-to-one match, learnt from hours of place, not from one look.

**Sure, unsure, nothing: a person asked (`cow_review_llr`, `herd.py merges`).** As in a
city's camera network, the night's pairs of names fall in three zones: sure ones
(`cow_merge_llr`) are merged; unsure ones - at least `cow_review_llr` (60), `cow_review_margin`
(30) ahead of every rival - wait in the store's `merge_reviews`; the rest are nothing. A
confirmed burst's middle crop is kept as the cow's face on its camera (`gallery/faces/<cow>/`,
one each `[identity] face_every_s`, the last `face_keep`). `herd.py merges page --config
barn.toml --out merges.html` shows each unsure pair's faces side by side, camera by camera,
with their bursts per camera and the evidence: S the same cow, D two cows, then Save
decisions.json; `herd.py merges apply --decisions decisions.json` aliases a "same" pair at once
(the reports follow) and the gallery merges it the next night; a "different" pair is never
proposed again, however sure it looks later. The page also lists the nights' own merges to
look over. `trial` says how many pairs wait and the command for its store (`--store
trial/pass2/herd.sqlite`), and `trial --score-only` counts the answers.

**The camera's own tracker: Kalman and unsure boxes (`[tracker] kalman`, `low_score`).** Every
cross-camera rule joins tracks; a track broken in its own camera breaks the cow's evidence
too. Two things from ByteTrack, for both trackers (`pipeline.Tracker`, and `mct.GlobalTracker`
under `[mct]`):

- `kalman = true`: a track's box is matched where its speed puts it now (`common.BoxKalman`,
  constant velocity, its noise tuned for a frame a second, not ByteTrack's 30): a cow walking
  more than about half her box a second keeps her track;
- `low_score` (e.g. 0.2, under `[detector] threshold`): the detector keeps boxes down to it; the
  sure ones are tracked as before, then the unsure ones only continue a track no sure box took
  - one seen a moment ago where it is expected (IoU `low_iou`, 0.5), or a cow lying still at her
  place - and never start one. The detector loses lying cows for minutes; their boxes often
  stay there at a lower score. The bursts take only the sure boxes. Not with `[mct] mode =
  "fused"`. The camera's counts say `low_boxes_kept`.

`mct_sim.py --weak 0.003` lets lying cows fade for the detector (30-300 s at score 0.3 in 70% of
the seconds, gone in the rest). 30 min, 3 seeds, `link_rule = "llr"` in all:

| camera tracker | IDF1 both cameras | IDF1 within a camera | track purity |
|---|---|---|---|
| IoU (as before) | 0.462 | 0.528 | 86.2% |
| `kalman` | 0.522 | 0.586 | 89.4% |
| `low_score = 0.2` | 0.576 | 0.666 | 81.4% |
| **both** | **0.672** | **0.756** | 85.4% |

(`link_share`, the default joining, with the IoU tracker: 0.428 / 0.527.) Purity counts only the
boxes a track kept: with `low_score` it keeps the hard ones too, which IDF1 counted as missed
before. With no cow fading but every walk twice as fast (`--speed 2`, 20 min) `kalman` neither helps
nor harms (IDF1 0.797 without, 0.793 with): it matters where tracks break. Its box is matched by the
better of where her speed puts her and where she was - a cow stopping short of the guess keeps her
track. Both are off by default; try them in `trial` on your labels and keep what raises IDF1.

`inside_low` (e.g. 0.8): a box at least that much inside a bigger box of the same frame is unsure as
well - it continues a track that expects it, starts none. Where standing cows crowd (the barn's cam1, a
row at the fence: 6 cows, 5-10 boxes a second, two thirds of the seconds a different count) the detector
boxes pieces of them that come and go, and each piece started a track and took a neighbour's: of a
labelled cow's track changes 165 of 180 went to a track that already existed, 2 were a track ending. The
barn's trial replayed through the camera's tracker (`seconds`' boxes, 10 minutes, scored on the labels):
a labelled cow on her own track (best one-to-one of cows and tracks) cam1 42% -> 60%, cam2 71% -> 75%,
her track changing 174 -> 50 times on cam1; 25% of the labelled boxes without a track instead of 16%
(cows half hidden whose own track had broken). Kalman, `still_s`, `iou`, `max_age_s` moved none of it.

**One clock (`time_offset_s`, PTP / NTP).** Every rule above compares two cameras at the same
second, and a live frame is stamped when the server reads it: a camera whose stream comes 1.5 s
late (encoding, the network, HEVC buffering) puts a walking cow a metre or more behind herself. Turn
on PTP (IEEE 1588) or NTP in every camera against the server's own time source (`SETUP.md` section 3),
and give each camera its own delay: `[[cameras]] time_offset_s` (s, negative: its frames are moved
earlier) moves its frames onto the barn's clock - live, from recordings, in `trial`'s score and in
`show-ids`. The linker measures it (`TrackletLinker.clocks`): for a cow walking on two cameras (her
tracks joined, or both walking and each other's nearest within 3 x `link_dist`) the shift of one
camera's floor path, within `lag_max_s`, that lays it on the other's, using only her moments in
motion; summed over every such walk per camera pair. The run says at the end, e.g. "cam2's frames
come +1.4 s late against cam1's (37 times a cow walked on both; ...): time_offset_s = -1.4 on cam2",
and keeps it as the event `clocks`. In `mct_sim.py --lag L --rules llr+kalman` (30 min, 3 seeds; without
`kalman` walking tracks break at 1 fps and nothing is measured), 13-44 walks a run: camera b late by 0 s
was measured +0.4 / -0.6 / +0.6, by 1.5 s +1.5 / +1.5 / +2.7, by 3 s +2.8 / +2.4 / +3.0 - right to about half
a second in half an hour, so it is said only from 0.5 s, and its numbers (walks, how sharp) are worth a
look before it goes into barn.toml; hours of a barn give it many more walks. In that made-up barn the
cows lying in the overlap make nearly all the joins, so a lag barely changed IDF1 there; walking cows
crossing from one camera's floor to the other's - where one cow gets two names - are what it is for.

**Neighbours on floor plans of their own** (each calibrated alone, placed apart: the studio's planes,
autocalib's groups kept apart) never meet by place: such a pair in `neighbours` is joined by look in
the strip they share, as one without a floor mapping (`[mct]` says so at the start). Calibrate them
together (studio: Spots) to join them by place.

Each camera then tracks in its `tracking_mask` (overlapping its neighbours; default
its `mask`) but writes seconds and bursts only for boxes in its own `mask`, so a cow in
an overlap is counted once, under one track. Across cameras `cannot_link` is added only
for `disjoint` pairs (cameras with no shared floor): without a floor map, one cow in an
overlap is seen by two cameras at once. Handovers are logged in `track_handovers`.
Not yet: a Kalman filter on the floor point, a nightly merge of split profiles by look
(by place: `cow_merge_llr` above), and identity training with real cow ids across views (the
fingerprint does not tell cows apart across views today).

**Checking it — MmCows** (`mct_eval.py`, `mct_pod.sh`): four synchronised cameras over
one pen of 16 cows, a frame a second (7/25 12:00–15:00), each cow's number in every
camera every 15 s, the cameras' projection matrices and the cows' positions.
`bash herd/mct_pod.sh` (tmux `herd-mct`) needs only the detector and RUN's `model.pt`
(nothing is trained): `fetch` (`MINUTES=60`, up to 180), `embed` (GPU), `score` and
`show`:

| measure | what it says |
|---|---|
| `idf1_camera` | IDF1 within each camera (one track per cow per camera) |
| `idf1_global` | IDF1 over all cameras together — one track per cow across cameras |
| `tracks_per_cow`, `id_switches_per_cow_hour` | how often a cow's track breaks |
| `cross_cam_same_track` | a cow seen by two cameras at once: share on one track |
| `false_merges` | two different cows on one track at the same second |
| `false_cannot_link` | track pairs marked "two cows" that are one cow |
| `enroll` | new cows from the tracks (7 s pseudo-bursts of frame ids), with and without `cannot_link`: cows made of 16, ids per cow, purity |

The trackers compared: `iou` (the system without `[mct]`), `fid/cam` (GlobalTracker
per camera, as stage B), `fid/still` (+ cows lying still held), `fid/geo` (+ passed on
by the floor point), `fid/geo+apart500` (+ cows 5 m apart are two), `fid/geo@<cm>`
(other `handover_dist`); `--appearance` adds handing over by look, `--dino` DINOv2's
CLS as the vector. The 1 s frames show the neighbouring pens too; each camera is
limited to its pen (the hull of its labelled cows), as a barn camera to its mask.
MmCows is CC BY-NC-SA 4.0 — non-commercial.

**Watching it.** `mct_eval.py show --data D --variant fid/geo --minutes 10` (the pod
runs it on the best tracker) draws the four cameras and the floor, a frame a second:
every box in its track's colour with the track's number (`#12`), `= cow N` — the cow
that track mostly is — and on the labelled seconds `true: cow N`, with a red frame and
`WRONG` when the two differ; on the floor panel the tracks as dots and the true cows
as rings. Out: `show/<variant>/ids.mp4` (MPEG-4: VLC) and `index.html` with a still
every 30 s. For the barn itself: `herd.py show-ids --config barn.toml --cam cam1
--video cam1.mp4 --start <the run's --start>` draws what a run on that recorded file
wrote — each box's cow (or NaN), its track, the last burst decision, posture and
activity — in the cow's colour, the same in every camera.


### 4.9 Identity taught on cows with ids (`reid.py`, `reid_pod.sh`, `[model] identity`)

The herd model's fingerprint learnt on CBVD-5, which names no cows: it tells "the same cow within
7 s" and knows the view more than the cow. `reid.py` teaches a **copy** of its temporal transformer
on three public sets that do name their cows (the herd model itself — posture, activity,
rumination — is not touched):

| set | cows | what | licence |
|---|---|---|---|
| MultiCamCows2024 (Bristol) | 90 | 3 ceiling cameras, 7 days, 101k crops (tracklets at 5 Hz), the same folder number every day | NCGL (non-commercial) |
| Cows2021 (Bristol), identification test set | 181 | top-down crops over 4 weeks | NCGL |
| OpenCows2020, identification part | 46 | top-down crops | NCGL |

- `fetch` reads only the crops from the zips (MultiCamCows: 3.6 GB of 36.5);
- `extract` runs DINOv2 on them as the barn does (square crop, the model's margin and grid) and
  makes pseudo-bursts — 7 s of one camera's tracklet (35 crops at 5 Hz) or a handful of one cow's
  stills of a day — stretched to the barn's 175 frames, each with its cow's id; a sixth of each
  set's cows is held out (never trained on), as the barn's cows are new cows;
- `train`: supervised contrastive over cow ids — one cow on other days and from other cameras
  are positives — with a quarter of the views cut to a single frame (mct.py tracks by one frame
  a second). Scored on the held-out cows: the same cow on another day (`other_day_top1`), from
  another camera the same day (`other_camera_top1`), and from one frame (`frame_other_day_top1`),
  before and after; the NaN model is refitted on these fingerprints (`abstain.json` next to
  `identity.pt`).

`bash herd/reid_pod.sh` does all of it, then MmCows (`mct_pod.sh` with `IDENTITY=` the new model:
the trackers, and `look_cross_cam_top1` — a cow in one camera, the nearest frame id among another
camera's cows at that second is hers). In the barn: `[model] identity = ".../identity.pt"` — the
gallery and mct.py take its fingerprint, the gallery its `abstain.json`; a gallery built with the
old fingerprints must be enrolled again (its prototypes are in the old space). All three sets are
non-commercial: for a commercial product the barn's own data (`[training_cache]`) is the clean path.

**Results of the first model** (held-out cows of the three sets): another day 77.3 → 97.7%, another
camera 61 → 95.2%, one frame 59.8 → 88.7%. But on MmCows a cow seen from one high corner camera was
found among another camera's cows only 17.3% of the time (chance 9.8%): the three sets look straight
down, MmCows (and a barn) looks at an angle, from the side, at cows lying.

**Training on the barn's view** (`reid_pod.sh` trains from scratch — a copy of the herd model's
transformer — on all six sets at once; fine-tuning the first identity model on top, `INIT=`, risks
over-fitting what it has already fitted): three more sources, all with an angled or side view:

| set | cows | what | licence |
|---|---|---|---|
| MmCows, 7/25 (human labels) | 16 | the evaluation's own pen and 4 corner cameras; outside mct_eval's 12:00-15:00; cows 1-10 trained on, **11-16 held out** | CC BY-NC-SA |
| MmCows, other days (`--mm-uwb-days`, default 7/22, 7/28, 8/01, a frame every 30 s) | 10 | labelled by the cows' UWB neck tags (below) | CC BY-NC-SA |
| CoBRA youngstock (Zenodo 15018518) | 48 | heifers from a roof camera, standing / lying left / lying right (the posture is the "day") | CC BY 4.0 |
| SideViewCows2026 (Zenodo 21605650) | 110 | from the side: parlor camera, handheld barn video, snapshots (some lying in cubicles) | CC BY 4.0 |

- **Labels from the neck tags** (`reid.py label`, `tag_tracks`): MmCows' other days have no human
  labels, but cows 1-10 wear a UWB tag whose position (cm, the cameras' world) is logged every 15 s.
  The tag sits on the neck, ~1 m from the body's centre along the stall, and a box's floor point
  is ~1 m off too, so one second is not enough (74-85% right). Per camera: an IoU tracker on the
  detector's boxes (lying cows keep their box for hours); every second the tags in view go to the
  boxes by the Hungarian assignment on floor distance (the distance along the stall forgiven by
  60 cm); a track takes a tag only when that tag won it at 90% of its seconds. Checked on 7/25
  against the human labels: **95% right** (96% at a frame every 15 s), about a seventh of the
  tagged cows' boxes kept; the mistakes are mostly an untagged cow lying next to a tagged one.
  `label` repeats the check on its 7/25 frames and prints it.
- `train` (from scratch, lr 1e-4) takes the top-down and the angled sets together; the best epoch
  is chosen on the held-out cows of every set **and** MmCows' cows 11-16 from another camera, and
  training stops when that has not improved for 6 epochs. `train --init <identity.pt>` (lr 3e-5,
  `INIT=` in the pod script) fine-tunes an existing model instead.
- `mct_eval` now splits its look check: cows 1-10 (trained on, other hours of the day) and cows
  11-16 (never seen) — the second is the honest number for a new barn.

**What that run showed, and what changed.** Trained from scratch on five sets (SideViewCows not yet
in), the model knew a held-out cow on another day 96% of the time and MmCows' cows 11-16 from
another camera 57.5% by burst — but one frame against one frame at the same second (what the
tracker asks) only 15.5% (chance 9.8%), no better than the first model, and its similarities sat
high for every cow (same cow 0.96, two cows 0.9+), so the tracker's fixed thresholds let everything
through: within-camera purity 88 → 77%, IDF1 over all cameras 0.499 → 0.413. Three changes:

- **Frame against frame in training** (`--frame-w 1`, `--moments 8`): besides the bursts, each step
  takes 8 of MmCows' seconds and every cow every camera saw then, one frame each — the same cow from
  another camera at that second is the positive, the cows beside her the negatives (cows 1-10; cows
  11-16 held out). Scored as `moment_cross_cam_top1` (frame vs frame, the look check on held-out
  cows), and the best epoch counts it.
- **Thresholds per model** (`thresholds.json` next to `identity.pt`, `reid.calibrate`): on the held-out
  cows, each threshold sits above 98% of the pairs of two different cows (handover 95%, the gallery's
  merge 99.5%) — `reacquire_sim` (one frame, same camera), `handover_min_sim` (another camera, same
  second), `late_sim` (means of 3 frames), `new_cow_similarity` and `merge_similarity` (bursts); the log
  prints how many same-cow pairs still pass. `pipeline.run` and `mct_eval` take them wherever the
  config keeps the default. The NaN model of a one-day set (MmCows) is now fitted on its other-camera
  queries too.
- **Late reacquire** (`mct.py`, `[mct] late_*`): a new track, once it has 3 frame ids over 3 s, is
  compared by its own fingerprint (the mean of its frame ids) with the tracks its camera lost in the
  60 s before it began, near where it began; the clearly nearest above `late_sim` is the same cow — the
  new gid continues the old one (`track_links`, the reports follow). Off without a calibration;
  `mct_eval` scores `fid/still-nolate` and `fid/link-final-nolate` to compare.

**The result** (MmCows, 60 min, the model trained with the frame loss and its own thresholds):

| | first identity model | from scratch, no frame loss | **with frame loss + thresholds** |
|---|---|---|---|
| by look, cows 11-16 (never seen) | — | 19.6% | **51.1%** |
| by look, all cows (chance 9.8%) | 17.3% | 15.5% | **41.9%** |
| IDF1 in a camera (`fid/still`; first model `~0.9`) | 0.579 | 0.505 | **0.593** |
| track purity in a camera | 88% | 77% | **88%** |
| IDF1 over all cameras, `link-final` at link_dist 120 | 0.499 | 0.388 | 0.496 |
| ... at link_dist 160 | — | 0.411 | **0.540** |
| purity / wrong joins at 120 | 73% / 2330 | 61% / 3269 | 72% / 2095 |
| ... at 160 | — | 62% / 2919 | **77% / 1682** |

The late reacquire changed little (twice: the same IDF1, purity a point or two higher without it - and
a re-run of the same model moves IDF1 by ~0.02 anyway): it is **off by default** now, `thresholds.json`
keeps its calibrated `late_sim` and `mct_eval` scores `+late` variants with it. link_dist 160 is the
default (120: 0.502, 160 and 200: 0.535). The first calibration was too strict for the gallery (98% of
two-cow pairs: one cow's bursts grouped only a fifth of the time, most left in the pool) and for the
late check (its same-cow pairs were any two pieces of the day, not a cow lost and back): now
`new_cow_similarity` is the best split of same and two cows (at least above 90% of two cows) and the
late check's positives are a cow's consecutive pieces.

**No held-out cow in training.** `reid_pod.sh` now takes 7/25's human labels every 15 s (every label
MmCows has: ~16k frames, four times the earlier 60 s) and **no neck-tag days by default**: their
labels are ~4% wrong, mostly an untagged cow - one of the held-out 11-16 - lying next to a tagged one,
so a held-out cow would get into training under another's number (`UWB_DAYS="0722 0728 0801"` puts
them back, knowingly). `reid.py extract` stops if a cow of any set is both trained on and held out, and
`train` checks it again on the bursts. Still true: cows 1-10 are trained on (7/25 outside 11:30-15:30)
and are in mct_eval's hour - its `look` for cows 11-16 and the calibration are the clean numbers.

**2026-10-19: data.bris down.** The Bristol sets (MultiCamCows, Cows2021, OpenCows) answered 404 - their
storage, not our URLs (the dataset pages open, even readme.txt is 404). Trained without them (142 cows
instead of 312) on 7/25 every 15 s, the model learnt MmCows' ten cows and little else: cows 11-16 by
look 51% -> 32%, the NaN model answering 3% of bursts at 1% error (MmCows' thousands of other-camera
queries set it). Since then: `reid_pod.sh` stops before training when `REQUIRE` (multicam, cows2021) is
not in; the NaN model takes at most 1000 queries of each set; and every run also exports
`herd_reid_feat_<date>.tgz` - every set's frame vectors and MmCows' crop index (~1-2 GB) - which a
next pod unpacks and trains from without fetching any training set.

**The Bristol sets from WildlifeReID-10k.** data.bris stays down, but WildlifeReID-10k (Kaggle,
`wildlifedatasets/wildlifereid-10k`, public, read in place - no login) holds the Bristol cattle sets
with their cows' numbers: Cows2021 (179 cows, 8,670 crops, 27 days), MultiCamCows2024 (90 cows, every
20th crop: 5,112, 3 cameras, 7 days), OpenCows2020 (46 cows), AerialCattle2017 (23 cows) - and a
side-view one, CowDataset (13 cows, 1,485 photos on 6 days). `reid.py` takes `multicam`, `cows2021`,
`opencows`, `aerialcattle`, `cowdataset` from it (its `metadata.csv` gives cow, date, and from
MultiCamCows' file names the camera). FriesianCattle2015/2017 are left out: whole frames of several cows
with no box, so the number cannot be put on one of them. MultiCamCows' thinned crops are no longer
5 Hz tracklets: they make bursts of stills, as the other sets.

**2026-10-19, the run on the WildlifeReID mirror** (300 cows: MmCows 7/25 every 15 s, the four Bristol
sets and CowDataset from WildlifeReID-10k; CoBRA and SideViewCows missing - their zips came down
broken, `BadZipFile`). In training it looked better than ever on the held-out cows (another day 93.5%,
another camera 63.4%, MmCows' cows 11-16 frame vs frame 58.7%), but on mct_eval's hour it is worse by
look and no better as a tracker:

| | best model (60 s, 312 cows) | this run (15 s, 300 cows) |
|---|---|---|
| by look, cows 11-16 (never seen) | **51.1%** | 35.1% |
| by look, all cows / cows 1-10 | **41.9%** / - | 32.0% / 30.6% |
| IDF1 in a camera (`fid/still~0.9`) / purity | 0.593 / 88% | 0.593 / 89% |
| IDF1 over all cameras, `link-final` (160) / purity / wrong joins | 0.540 / 77% / 1682 | 0.538 / 78% / 1637 |
| ... `link-final+contra` | - | **0.547 / 82% / 1109** |

Cows 1-10, trained on (other hours of the same day), are found by look *less* often than the unseen
11-16: the model learnt MmCows' 7/25 outside 12-15 h, not the cows. Both runs with every 15 s (this one
and the one without the Bristol sets, 31.7%) are far below the run at 60 s; at 15 s MmCows gives 79% of
the training bursts (12,998 of 16,477) and four times the steps of its ten cows. So: `LABEL_EVERY=60` is
the default again, `reid.py label` takes only the seconds of the last fetch (frames of a denser one stay
on disk), and `reid_pod.sh` makes MmCows' vectors again when an archive's were made at another interval.
Zenodo's zips are now checked: a transfer cut short is resumed, a file that is not a zip fetched again.

**The check alone, on a new pod** (`bash herd/eval_pod.sh`): with `herd_models_*.tgz` and
`herd_reid_*.tgz` in `/workspace` it unpacks the identity model (`reid/id_model_all/`), recalibrates its
thresholds on MmCows 7/25 alone (outside mct_eval's hours, ~4 GB read; the old file kept as
`thresholds.old.json`; `CALIBRATE=0` skips it) and runs `mct_pod.sh` with it — nothing trained, none
of the training sets fetched. Results: `export/herd_eval_<date>.tgz`.

**The barn's own cows** (`SETUP.md` section 11). With `[training_cache]` on, the server keeps every
10th burst; `herd.py barn sheet` makes a labelling page where a person names each track's cow, and
`herd.py barn export --merges merges.csv` turns the named tracks into the set `barn`
(`herd_barn_feat_<date>.tgz`: each burst's valid frames, up to 35, as frame vectors). A sixth of the
named cows are held out whole; unnamed tracks are not exported, since one of them could be a held-out
cow. `reid_pod.sh` unpacks the newest such archive and adds `barn` to `SOURCES` (`BARN=0`: not); its
held-out cows are scored and calibrated with the other sets'. A set whose vectors were made with other
encoder settings than the pod's herd model is left out (`reid.same_features`).
---

## 5. Training on the pod (CBVD-5)

### 5.1 Everything with one command

```bash
cd /tools && git pull
RUN=run7 POS=1 bash herd/run_pod.sh     # runs in tmux session "herd"
bash herd/run_pod.sh log                 # follow the log
```

Every step resumes where it stopped; what is already computed is not recomputed.

| Step | What it does | Output |
|---|---|---|
| 1 | Python environment `/workspace/herd/.venv` | |
| 2 | CBVD-5 with its videos | `/workspace/cbvd5` |
| 3–4 | DINOv2 vectors of every burst crop and annotated keyframe crop | `/workspace/herd/features/{train,val}/<clip>.npz`, `index.jsonl`, `meta.json` |
| 5 | motion rhythm of every burst (CPU) — `MOTION=1` | `<clip>.motion.npz` |
| 6 | spoilt burst frames (GPU) — `QUALITY=1` | `<clip>.degraded.npz` |
| 7 | crops from the detector's boxes — `DET_KEYS=1`, needs a detector | `features/train/keys_aug.*` |
| 8 | training and evaluation | `/workspace/herd/<RUN>/model.pt`, `eval_val.json`, `heads.json`, `eval-val/` |
| 9 | NaN model | `<RUN>/abstain.json` |
| 10 | evaluation on the detector's boxes | `<RUN>/eval_det.json`, `<RUN>/eval-val-det/` |

Knobs (`NAME=value bash herd/run_pod.sh`):

| Knob | Default | Meaning |
|---|---|---|
| `RUN` | run1 | run name (folder) |
| `EPOCHS` | 40 | maximum epochs (early stopping applies) |
| `POS` | 0 | 1: the heads know where the cow is in the frame (1 recommended) |
| `MOTION` | 1 | motion rhythm for rumination |
| `QUALITY` | 1 | frame quality taught directly on spoilt frames |
| `DET_KEYS` | 1 | frame heads also learn on the detector's boxes |
| `CALIB` | 1 | calibrate the detector's boxes to the annotation's habit first (section 4.1) |
| `GRID` | 2 | DINOv2 patch grid (4: finer, features 3.4x larger) |
| `MARGIN` | 0.1 | context around the box in the crop (0.5 was worse: neighbouring cows) |
| `MAX_ERROR` | 0.01 | error budget for NaN |
| `DET` | auto | the detector's `best/` folder (else the newest trained one) |

### 5.2 Other pod commands

```bash
bash herd/run_pod.sh detector    # a new Full HD detector, R101 (hours), then eval-det of the newest run
DET_MODEL=PekingU/rtdetr_v2_r50vd bash herd/run_pod.sh detector   # the same with R50, to compare
DET_SIZE=960 DET_ZOOM=0 DET_TILES=0 DET_SELECT=f1 DET_TAG=r101_960 bash herd/run_pod.sh detector
                                 # R101 with the first detector's settings: only the backbone differs
bash herd/run_pod.sh stress      # 5 cameras in real time on one GPU (~7 min)
CAMERAS=20 RUN=run7 bash herd/run_pod.sh stress
bash herd/run_pod.sh stop
bash herd/run_pod.sh setup       # a new pod: the environment and CBVD-5 only
bash herd/test_pod.sh            # a new pod: upload herd_models_*.tgz to WORK, then the detectors on the
                                 # public sets' fully boxed valid frames + galleries, and the stress test
                                 # (VIDEOS=<barn videos>, else CBVD-5's val clips as cameras), a summary
bash herd/rum_pod.sh             # rumination without CBVD-5: Kaggle + CVB -> DINOv2 every frame -> transformer
bash herd/export_pod.sh          # three archives in WORK/export: models (detectors' best/, RUN's
                                 # model.pt + abstain.json, DINOv2 from the HF cache), results, galleries
```

### 5.3 Single commands (`python herd/herd.py ...`)

| Command | What |
|---|---|
| `extract --split train\|val` | DINOv2 vectors |
| `motion --split ...` | motion rhythm |
| `degrade --split ...` | spoilt frames for `--quality` |
| `keys --split train --detector D` | crops from the detector's boxes for `--det-keys` |
| `train --features F --out R [--pos 1 --motion 1 --quality 1 --det-keys 1] [--extra-train ...]` | training (runs eval at the end) |
| `eval --features F --out R [--extra-val ...]` | evaluate again |
| `abstain --features F --run R` | NaN model |
| `calibrate --detector D` | the detector's boxes reshaped to the annotation's habit (`box_calib.json`) |
| `eval-det --run R [--tiles 1] [--threshold t] [--min-box-pct p] [--min-box-side-px n]` | the whole path on the detector's boxes, threshold sweep, size sweeps for the working zone |
| `stress --model M --detector D` | load test |
| `run --config barn.toml` | run in the barn |
| `report --config barn.toml csv\|alerts\|verdict\|alert-stats\|daily` | reports |
| `gallery --config barn.toml` | the cows the system knows |
| `barn sheet\|export\|video\|build ...` | the barn's own cows named by hand, for training (section 4.9, 8.1; SETUP.md 11) |
| `boxes frames\|page\|export ...` | cow boxes on the barn's own frames, for the detector (section 8.2; SETUP.md 12) |

One table of every run: `python cowbench/summary.py /workspace/herd /workspace/lora-runs`.

---

## 6. Reading the results, and what has been achieved

### 6.1 Evaluation files

- `eval_val.json`:
  - `reid_top1_clip`, `reid_top1_all` — was the same cow found again 3.5 s later
    (among the clip's cows / among all);
  - `frame_posture_error`, `frame_activity_error` — once-a-second errors on annotated
    boxes;
  - `rumination_*` — rumination from bursts (`_f1`, `_best_f1`; `_share_true` and
    `_share_called_time` — the true share of rumination and the share reports will
    show);
  - `frame_quality_auc` — does the quality head tell spoilt frames from clean ones
    (1.0 always, 0.5 chance);
  - `reid_spoilt_weighted` and `reid_spoilt_uniform` — re-identification from spoilt
    bursts with the frame weights and with a plain average; the difference is what the
    weights win;
  - `barn_reid_cross_track_top1` — barn data only: identification across tracks and
    days.
- `eval-val/report.md` — the full cowbench report (the same 2532 cows as the LoRA
  runs).
- `eval_det.json` and `eval-val-det/` — the same with the detector's boxes, a missed cow
  counted wrong; plus the detector's recall and precision, recall by cow size, the
  threshold sweep.
- `abstain.json` — how often it answers at which error budget (dev, val, val_spoilt).
- `stress_herd_5cam.md` — whether the GPU keeps up.

### 6.2 Results on CBVD-5 (before `QUALITY` / `DET_KEYS` / the new detector)

| | value |
|---|---|
| Error "posture and activity both right", annotated boxes | 19.7% (run4), 21.4% (run5) |
| Posture / activity | 2.4–2.6% / 17–19% |
| The same on the detector's boxes (misses are errors) | 45.4%; on the cows it found 26.6% |
| Detector recall / precision (IoU 0.5) | 74.4% / 76.0% (at IoU 0.3: 83.7% / 85.6%) |
| Recall by cow size: smallest → largest | 50.7% → 95.6% |
| Same cow found again 3.5 s later (all val cows) | 97.5–98.4% |
| Rumination F1 | ≈0.39 (the motion rhythm did not help) |
| NaN: cut-off for 0.5% wrong on dev → on val wrong / answered | 0.3% / 86% (run2), 1.0% / 91% (run4) |
| 5 cameras, one RTX PRO 6000: keeps up / GPU busy / cameras estimate | yes / 18% / ~22 (1280 px frames, 960 detector without tiles — recheck with Full HD and tiles) |

High re-identification "3.5 s later" does not mean "recognised tomorrow": CBVD-5 has
no cow ids and every cow is in a single 10 s clip. Identification across days can only
be checked on the barn's data.

---

## 7. Running in the barn

Step by step, from an empty server (environment, models, masks, systemd, cron, backups):
`SETUP.md`. In short:

1. `cp herd/config.example.toml barn.toml` and fill in:
   - `[farm]` — time zone, the change-over day and hour;
   - `[[cameras]]` — `id`, `url` (RTSP), `mask` — the polygon of floor that belongs to
     this camera alone (0–1 coordinates). Every patch of floor must be in exactly one
     mask;
   - `[model] checkpoint`, `[detector] weights` (and `threshold` from `eval-det`);
   - the working zone: `[zone] min_box_pct` and/or `min_box_side_px` (from `eval-det`'s
     size sweeps), section 4.0;
   - `[store] path` — where the SQLite file, the gallery and the cache go;
   - `[identity] max_cows` — the herd's size (no new ids beyond it);
   - several cameras over one herd: `[mct]` (section 4.8) — `enabled = true`,
     `neighbours`, a `tracking_mask` per camera reaching into the neighbour's floor,
     `portals` for blind passages.
2. Run: `python herd/herd.py run --config barn.toml`. For recorded files instead of
   RTSP: `--start 2026-10-07T06:00` and `url` = the file's path.
3. In the first days the gallery enrols the herd by itself (`new-<date>-<n>`). For ear
   tags in the reports, create `names.json` next to the store:
   `{"new-2026-10-07-3": "UA1234"}`.
4. Reports:
   ```bash
   python herd/herd.py report --config barn.toml csv                 # the last 3 days
   python herd/herd.py report --config barn.toml alerts --day 2026-10-07
   python herd/herd.py report --config barn.toml verdict --alert 12 --confirmed yes --diagnosis "..."
   python herd/herd.py report --config barn.toml alert-stats         # how many alerts were confirmed
   ```
   CSV columns: `period_start, period_end, cow_id, label, observed_min, lying_min,
   standing_min, feeding_min, drinking_min, ruminating_min, idle_min, lying_share,
   rumination_share, lameness_score, lameness_bursts, bursts`. The `NaN` row is the time
   on tracks no cow could be given.
5. To train on your own cows, set `[training_cache] enabled = true` (section 8.1).

Load: up to ~20 cameras on one RTX PRO 6000 by the GPU estimate; about 1.5 GB of RAM
per camera at Full HD. With `tiles` the detector takes about 3x longer — rerun
`stress`.

---

## 8. What is unfinished and how to finish it

### 8.1 Identification across days, and gait — needs barn footage

**Why it is not done:** CBVD-5 has no cow ids, so the model only learns "the same cow a
few seconds later". That task can be solved by appearance alone, so the model is never
pushed to learn gait.

**What is ready:** the cache in the pipeline, the dataset builder, identity-aware
training, evaluation across tracks and days.

**How to finish:**

1. In `barn.toml`: `[training_cache] enabled = true` (by default every 10th burst,
   ~250 MB an hour, capped at 200 GB). Run for 1–2 weeks.
2. `python herd/herd.py barn sheet --cache <store_dir>/training_cache --out tracks.html` —
   the labelling page: a row per track (thumbnails over the track, camera, time, the gallery's
   guess) and a field for the cow's name. Step by step: `SETUP.md` section 11.
3. On the page, name the cows (her ear tag): one name on many tracks makes them one cow, `x`
   leaves a track out. **Save merges.csv** writes `identity,track` per line. A few dozen cows over
   a few days are enough. Without `merges.csv` a track counts as a cow by itself (already minutes
   to hours, in different postures).
4. Build the dataset, the last days held out for evaluation:
   ```bash
   python herd/herd.py barn build --cache <...>/training_cache --out /workspace/herd/features_barn \
       --merges merges.csv --val-from 2026-11-01
   ```
5. Train together with CBVD-5 and evaluate:
   ```bash
   python herd/herd.py train --features /workspace/herd/features --out /workspace/herd/run_barn1 \
       --pos 1 --motion 1 --quality 1 --extra-train /workspace/herd/features_barn/train
   python herd/herd.py eval --features /workspace/herd/features --out /workspace/herd/run_barn1 \
       --extra-val /workspace/herd/features_barn/val
   python herd/herd.py abstain --features /workspace/herd/features --run /workspace/herd/run_barn1
   ```
   Watch `barn_reid_cross_track_top1` in `eval_val.json`: the share of bursts whose
   nearest burst from another track (and day) is the same cow.
6. Put the new model in `[model] checkpoint`. Start the gallery afresh by deleting the
   `gallery/` folder next to the store: old fingerprints come from another model and do
   not compare with new ones.

`--gallery-labels 1` also joins tracks the gallery confidently named as one cow. More
data, but the model also learns the gallery's mistakes. Use it only once the NaN
cut-off is strict.

### 8.2 A detector for cameras looking down

**Why:** the detector is trained on CBVD-5 (side view). From above, cows look
different, though they overlap less.

A first step needs no labelling: `EXTRA=...` (section 4.1) adds public sets taken
from above or at a steep angle (MmCows, OpenCows2020). Labelled barn frames are still
the only fair test of the barn's own cameras.

**How to finish:**

1. `herd.py boxes frames` cuts frames from the barn's recordings (a frame every 30 s, at most 300 a
   camera, greyed and sized as the detector sees them) with the current detector's boxes as a first
   guess, and writes a labelling page; a person corrects the boxes in the browser and saves
   `labels.json`; `herd.py boxes export` makes `herd_det_barn_<date>.tgz` (COCO train / valid, the
   valid frames whole hours of a camera). Step by step: `SETUP.md` section 12. A few hundred frames
   from different cameras and times of day are enough. The same page takes each cow's posture and activity:
   select a box, `1` standing / `2` lying, `3` feeding / `4` drinking / `5` neither / `6` ruminating (`0`
   clears; `P` takes them from the frame before for boxes in the same place; `C` - or "... on all frames" - from
   the same cow id's box on the other cameras' frames of the same moment, within 2 s, only what a box lacks). They are the box's 7th field in
   `labels.json` (`[x1, y1, x2, y2, id or "", 0, {"posture": ..., "activity": ...}]` - older files read as
   before), the COCO annotations' `attributes`, and `trial` scores them against what the cameras wrote at that
   second ("posture ... right N of M", per camera, what was taken for what). Rumination is a head of its own,
   decided once a burst: to the activity head (feeding / drinking / neither) your "ruminating" is neither, and
   rumination is scored apart - ruminating or not against her track's burst nearest the moment (within 45 s; a
   moment with none near is counted apart). (`cowbench/label/` - prelabel, CVAT,
   `cvat2ava.py` - is the way for posture and activity labels of whole clips, for training the heads.)
2. Train on the pod: `DET_ARCH=rfdetr DET_INIT=<the current best/> EXTRA=zenodo,mmcows bash
   herd/run_pod.sh detector` - with the archive in `/workspace`, its training frames join CBVD-5 and
   the public sets three times each (`BARN_REPEAT`), and every detector is scored on its held-out
   frames (`extra_det/eval_extra.json`, row `barn`).
3. The barn's best-F1 threshold into `[detector] threshold`. Then `stress`.

### 8.3 Lameness — needs labels

The `lameness` head exists in the model but is switched off
(`[lameness] enabled = false`): there are no lameness labels in CBVD-5 or anywhere
else yet.

**How to finish:**

1. Collect labels: which cow was lame and when. The vet's locomotion scores (1–5) will
   do; they can be tied to bursts through the verdicts.
2. Add a `lameness` field (a number) to the burst rows, and in `train.py`, next to
   `l_post`, add a loss on `o["lameness"]` (regression; skip rows without a label, as
   `masked_ce` does). Right now this head takes no part in training at all.
3. Set `[lameness] enabled = true` and choose `alert_score`.

### 8.4 Which lying deviation is "worse"

It is not known whether to alert when a cow lies more than usual, less, or both. Right
now alerts are raised both ways: `[alerts] lying_directions = ["low", "high"]`. After a
few weeks of verdicts, check `report alert-stats` and keep the direction that the vet
confirms.

### 8.5 Rumination

On CBVD-5, F1 ≈ 0.39 is this dataset's ceiling: few ruminating bursts in val (~67),
side view from afar. Rumination minutes in reports are currently overstated (≈25–30%
against 15%). Since alerts compare a cow with her own week, a constant overstatement
hurts them less.

**How to finish:** label rumination on the barn's footage (7 s pieces: ruminating /
not; CVAT can do it as an activity) and fine-tune. If the jaw is not visible from
above, feed a larger crop of the head and neck instead of the whole cow.

**A rumination model without CBVD-5 (`herd/rumination.py`, `bash herd/rum_pod.sh`).**
DINOv2-S embeds every frame of a cow's crop (the barn's own encoder settings: CLS +
2 x 2 patch pool, 224 px, margin 0.1); a temporal transformer (`model.TemporalModel`,
real times, so the chewing rhythm is never stretched) reads 7 s of them and says
ruminating or not, the behaviour (rumination, feeding, drinking, resting, moving,
other) and the posture. It learns on two sets at once:

| set | where | what | labels |
|---|---|---|---|
| Kaggle "Beef Cattle Behavior" | barn, 1 camera, 6 cows, day + night | 4,337 clips of one cow, 10 s, 25 fps, 224 px | ruminate 1,544, lie 1,362, stand 638, eat 546, drink 247 |
| CSIRO CVB (CC BY-NC-SA 4.0) | pasture | 502 clips, 15 s, 30 fps, 1080p, every cow boxed and tracked | 11 behaviours per frame, ruminating standing / lying among them |

Validation never shares a recording with training (Kaggle: recording
00000000514000000 and every 5th short sequence; CVB: its authors' lists). Two
variants are trained, frames only and frames + the motion rhythm (motion.py), and
compared per set (`WORK/rum/model*/eval.json`). CVB's cows are small (boxes ~70 px
in 1080p), so its crops are upscaled; its 225k single frames are the slow download
(`CVB_STEP=2` takes 15 fps).

### 8.6 Coat colour and NaN

Solid-coloured cows (no pattern) are harder to identify. The system should say NaN for
them more often by itself: their margin to the second cow and their frame quality are
lower. This can only be checked in the barn: look at `abstain.json` on barn data and at
how often such cows get NaN. If needed, give them a separate error budget.

### 8.7 Feed and water zones

Feeding / drinking depends strongly on where the cow is. With `POS=1` the model learns
this from the box position, but only for the CBVD-5 cameras. For the barn, either label
activities on its own frames (as in 8.5) or add explicit feed-barrier and trough zones
to the camera config (not done).

### 8.8 Stage B — fine-tuning the encoder itself

DINOv2 is frozen for now. If Stage A plateaus on barn data, the next step is LoRA on
the encoder and training end to end from images. Slower (images in the loop), but the
model sees fine detail: coat pattern, the jaw.

---

## 9. Files

| File | What is in it |
|---|---|
| `herd.py` | the one entry point (every command) |
| `common.py` | default config, geometry (masks, IoU, crop, interpolation) |
| `model.py` | DINOv2 encoder, FrameHeads, TemporalModel, losses |
| `cbvd_bursts.py` | CBVD-5 → bursts and keyframes → vectors; commands `extract`, `motion`, `degrade`, `keys` |
| `motion.py` | the burst's motion rhythm (rumination) |
| `degrade.py` | spoiling frames (occlusion, mud, blur, dark) |
| `train.py` | training and evaluation (re-ID, quality, rumination, barn data) |
| `abstain.py` | NaN model |
| `gallery.py` | the cows: k-means centres, matching, enrolment, Tuesday, night |
| `pipeline.py` | real time: cameras, detector, tracker, bursts, cache |
| `mct.py` | one track per cow across cameras (GlobalTracker) |
| `mct_eval.py`, `mct_pod.sh` | that tracker scored on MmCows' four cameras |
| `mct_sim.py` | the cross-camera joining rules on a made-up barn where the truth is known |
| `merges.py` | `herd.py merges`: unsure pairs of cow names put to a person (section 4.8) |
| `show_ids.py` | `herd.py show-ids`: who is who drawn on a recorded file (from the store) |
| `reid.py`, `reid_pod.sh` | identity taught on sets with cow ids; MmCows labelled by its neck tags (section 4.9) |
| `store.py` | SQLite: seconds, bursts, events, alerts, verdicts |
| `report.py` | days per cow, CSV, alerts, verdicts |
| `eval_det.py` | the whole path on the detector's boxes, threshold sweep |
| `stress.py` | load test |
| `barn_dataset.py` | the barn cache (live, or from recordings), the track labelling page, the identity training sets |
| `box_dataset.py` | frames of the barn's recordings, the box correcting page, the detector's COCO set |
| `show_crops.py` | a picture of what the model sees (boxes, crops, a burst) |
| `show_zone.py` | a picture of the working zone: which cows are kept, which are not tried |
| `run_pod.sh` | everything on a GPU pod with one command |
| `config.example.toml` | example barn config |
| `tests/` | `python herd/tests/run_all.py` |
| `../cowbench/` | CBVD-5 loading, the detector, cowbench-format reports, `summary.py` |

Store tables (`store.py`):

- `seconds` — track and second: box, posture, activity;
- `bursts` — track and burst: the gallery's decision (`state`, `cow`, `sim`, `margin`,
  `p`), `rumination_p`, `ruminating`, burst posture and activity, lameness, frame
  quality;
- `events` — enrolments, retirements, change-overs, nightly rebuilds, `claim-kept`;
- `cannot_link` — track pairs seen at the same time (two cows); `cow_aliases` — one
  cow's split profile merged into another; `track_handovers` — a track passed between
  cameras (`overlap` / `portal`, with the frame id similarity);
- `alerts`, `verdicts` — alerts and the vet's answers.

---

## 10. Common problems

- **`no trained detector`** — set `DET=/path/to/best` or copy the `detector/best`
  folder (it holds `det_train_meta.json`) under `/workspace`.
- **`--quality 1 needs the spoilt frames`** — step 6 (`herd.py degrade`) has not run.
- **`--motion 1 needs the motion features`** — step 5 has not run.
- **`bursts differ from the extracted ones`** — the features were made from different
  annotations; rerun `extract`.
- **The log shows an old run** — `bash herd/run_pod.sh log` follows the newest log; for
  a given one: `RUN=run7 bash herd/run_pod.sh log`.
- **The cowbench report is stale** — after `eval`, rerun `cowbench.py ... score` and
  `report`.
- **GPU out of memory next to other jobs** — the detector falls back to the CPU (`stress`
  shows it), but is then slow.

## 11. Glossary

| Term | Meaning |
|---|---|
| burst | 7 s of video at 25 fps, once a minute per camera |
| crop | a cow's box cut out and resized to 224x224 |
| fingerprint | 512 numbers describing a cow from a burst; compared by cosine |
| track | the same cow on one camera until the tracker loses her |
| gallery | the known cows and their k-means centres |
| confirmed / tentative / unknown | surely this cow / looks like her but not sure (NaN) / none of the known cows |
| NaN | the system honestly does not know who it is |
| re-ID top-1 | the share of cases where the nearest fingerprint is the same cow |
| AUC | 1.0 separates perfectly, 0.5 is chance |
| IoU | overlap of two boxes (0–1) |
| detector recall / precision | share of cows found / share of boxes that are really cows |
