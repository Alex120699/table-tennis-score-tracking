# Table Tennis Match Analysis

Turns an ordinary video of a table tennis match (one fixed camera) into its score history, match statistics and a **3D reconstruction of every rally**: ball trajectory, bounces, strokes and both players' bodies.

![A rally reconstructed in 3D from a single video](docs/rally-3d.gif)

*A real rally from one of my league matches, reconstructed from a single camera.*

## What it does

### 1. Score tracking (OCR)

Reads the physical scoreboard next to the table with PaddleOCR, follows it if the camera moves, discards unstable or impossible readings and rebuilds the match point by point.

![Score history of a match](docs/scoreboard.png)

### 2. 3D reconstruction (neural networks + physics)

| Step | How |
|---|---|
| Camera calibration | 6 clicks on the table and net |
| Ball detection | Custom U-Net (0.9M parameters) over 3 consecutive frames |
| 2D → 3D and events | Custom transformer (2.9M parameters) trained on 100,000 simulated rallies; outputs the 3D position plus stroke / bounce / net events |
| Physics fit | Flight with gravity, drag and spin, anchored on the detected events |
| Players | RTMW3D pose estimation placed in metric 3D, with player identity by shirt colour |

### 3. Match analysis

Serve and rally bounce maps, stroke speed, height over the net and how each point ended. Every point carries a reliability label, and the maps only use what was reconstructed well.

![Bounce maps and statistics per player](docs/match-analysis.png)

## Results

| Metric | Value |
|---|---|
| Ball detection (300 hand-labelled frames, 10 px) | 84 % recall, 85 % precision |
| Ball detection speed (RTX 3090) | 184 fps |
| Stroke / bounce / net events (80 hand-labelled, ±2 frames) | F1 0.90 |
| Median reprojection error, two full matches (4K) | 2.4 px and 1.3 px |

**Known limits:** it needs a fixed camera. Some points are still flagged as partial or doubtful, and player identity can be swapped for a whole game when it is misdetected.

## Getting started

The app interface and the detailed docs are in Spanish.

### Score tracking

Needs Python 3.12 (tested on Windows 11); runs on CPU. Downloading from YouTube may also need [ffmpeg](https://ffmpeg.org/) on the `PATH`.

```bash
git clone https://github.com/Alex120699/table-tennis-score-tracking.git
cd table-tennis-score-tracking
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>, paste a YouTube link or a local path, mark the scoreboard on a frame and start the analysis. Results can be corrected by hand and exported to CSV. There is also a command line version: `python score_tracker.py --help`.

### 3D reconstruction (optional)

Needs its own Python 3.11 environment in `tt3d/.venv` and an NVIDIA GPU. Setup and usage are in [tt3d/README.md](tt3d/README.md). Once installed, it is launched from the match page of the app.

The ball detector weights are **not included**: the repository has the code to train them, but the 3D analysis does not run until you do.

## Project layout

| Path | Contents |
|---|---|
| `app.py`, `static/` | Flask server and web interface |
| `score_tracker.py`, `roi_tracker.py` | Scoreboard tracking, OCR and match reconstruction |
| `stats.py`, `db.py` | Statistics and match history (SQLite) |
| `analysis3d.py` | Launches and monitors the 3D analysis from the app |
| `tt3d/` | 3D reconstruction: detection, calibration, networks, physics, pose and three.js viewer |

## Tech

Python · PyTorch · PaddleOCR · OpenCV · ONNX Runtime · SciPy · Numba · Flask · SQLite · three.js

## License

[MIT](LICENSE)
