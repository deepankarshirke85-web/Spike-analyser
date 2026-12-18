

## Spike Lab (web UI)

```
pip install -r requirements.txt
python app.py        # then open http://localhost:8765
```

Upload a volleyball clip, run the analysis, and review each spike with skeleton/ball overlays and a
0-100 score built from elbow extension, contact height, shoulder elevation, jump height, arm speed
and trunk lean (thresholds live in `analyzer.py`). `spike.py` is the original desktop-window version.
Model files download automatically on first run.
