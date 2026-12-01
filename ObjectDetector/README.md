# Click-to-Track

Object detection and tracking for images and videos using **classical computer
vision only** — no trained models, no GPU.

- **Click → box**: a click is turned into a bounding box with seeded
  segmentation (GrabCut around the click, flood-fill fallback).
- **Tracking**: OpenCV's online correlation-filter trackers (CSRT by default,
  KCF selectable) follow the box through video in real time. They learn the
  object's appearance on the fly from the first frame — nothing is pretrained.

## Setup (once)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Launch

Double-click **Click-to-Track** on the Desktop (or find it in the app menu).

From a terminal:

```bash
./run.sh                 # empty window
./run.sh path/to/file    # open a file straight away
```

Requires the system package `libxcb-cursor0` (Qt ≥ 6.5 needs it on X11):
`sudo apt install libxcb-cursor0`.

## Use

1. **Open** an image or video via the toolbar (or drag & drop it onto the
   window).
2. **Click** on any object — a bounding box appears around it. Click more
   objects to track several at once (each gets its own color and ID).
3. For videos, press **Play** (or Space). Boxes follow their objects as they
   move. A box is removed when its tracker loses the target or it moves fully
   out of frame. A short appearance-and-motion confidence check also removes a
   track that drifts to a different object after an occlusion; click the object
   again if it returns.
4. Use the **slider** to seek; trackers re-seed at the new position.
5. **Tracker** dropdown: CSRT (most accurate) or KCF (faster). Only
   algorithms that work in your OpenCV build are listed.

Shortcuts: `Space` play/pause · `O` open · `C` clear boxes.

## Layout

```
app.py                 entry point
core/segmenter.py      click point → bounding box (GrabCut / flood-fill / fallback)
core/tracker.py        multi-object wrapper over cv2 trackers
core/video_source.py   threaded video reader (play/pause/seek)
ui/main_window.py      toolbar, playback wiring, status bar
ui/video_view.py       frame display, click mapping, box overlays
ui/style.qss           dark theme
```

## Notes & limits

- Segmentation quality depends on contrast between the object and its
  background; on a busy background the box may need a re-click to land well.
- Correlation trackers handle movement, moderate scale change and partial
  occlusion, but not objects that leave the frame or change appearance
  drastically — re-click to reacquire.
- `opencv-contrib-python` 5.0.0 ships a broken legacy MOSSE tracker
  (`update()` always fails); the app probes each algorithm at startup and
  hides broken ones, so you may see only CSRT and KCF.
