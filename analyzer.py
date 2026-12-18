"""Headless version of spike.py: runs pose + ball detection and returns
per-frame data as JSON so the web UI can draw the overlay itself."""
import json
import math
import os

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

HIT_SIDE = "right"
VISIBILITY_THRESHOLD = 0.5
CONTACT_MARGIN = 35
GOOD_SPIKE_ANGLE = 140
CONTACT_COOLDOWN = 8

# ------------------------------------------------------------------
# SPIKE QUALITY CRITERIA
# Each criterion is measured at the contact frame, turned into a 0..1
# credit (linear ramp from `floor` to `target`), and combined into a
# weighted 0-100 score. A spike is "good" when score >= GOOD_SCORE.
# Criteria that cannot be measured (landmark hidden, not enough history)
# are left out and the remaining weights are re-normalised.
# NOTE: thresholds are sensible starting points, not calibrated to your
# camera. Tweak them against clips you know are good / bad.
# ------------------------------------------------------------------
GOOD_SCORE = 70

CRITERIA = {
    # key: label, unit, weight, floor, target, higher_is_better, coaching tip
    "elbow": dict(
        label="Elbow extension", unit="deg", weight=30, floor=100, target=GOOD_SPIKE_ANGLE, higher=True,
        tip="Reach up and fully extend the hitting arm at contact; a bent elbow loses power and reach."),
    "reach": dict(
        label="Contact height", unit="x torso", weight=20, floor=-0.2, target=0.15, higher=True,
        tip="Contact the ball higher: hit at the top of your reach, with the wrist above your head."),
    "shoulder": dict(
        label="Shoulder elevation", unit="deg", weight=15, floor=60, target=110, higher=True,
        tip="Raise the hitting arm higher (elbow up, arm overhead) so the shoulder drives through the ball."),
    "jump": dict(
        label="Jump height", unit="x torso", weight=15, floor=0.05, target=0.25, higher=True,
        tip="Get more lift on the approach jump: drive the arms and knees up and jump vertically."),
    "arm_speed": dict(
        label="Arm swing speed", unit="torso/s", weight=10, floor=3.0, target=8.0, higher=True,
        tip="Accelerate the arm through the ball: a fast, whip-like swing from a loaded elbow."),
    "trunk": dict(
        label="Trunk lean", unit="deg", weight=10, floor=45, target=25, higher=False,
        tip="Stay more upright through contact; leaning far over the ball costs balance and control."),
}
JUMP_BASELINE_FRAMES = (45, 10)   # baseline hip height taken from this many frames before contact .. to this many
SPEED_WINDOW = (3, 1)             # frames before / after contact searched for peak wrist speed

BODY_IDS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
JOINTS = {
    "RIGHT ELBOW": (12, 14, 16),
    "LEFT ELBOW": (11, 13, 15),
    "RIGHT SHOULDER": (14, 12, 24),
    "LEFT SHOULDER": (13, 11, 23),
    "RIGHT KNEE": (24, 26, 28),
    "LEFT KNEE": (23, 25, 27),
    "RIGHT HIP": (12, 24, 26),
    "LEFT HIP": (11, 23, 25),
}

_models = {}


def _load_models():
    if not _models:
        pose_path = os.path.join(BASE_DIR, "pose_landmarker_full.task")
        if not os.path.isfile(pose_path):
            import urllib.request
            urllib.request.urlretrieve(
                "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                "pose_landmarker_full/float16/latest/pose_landmarker_full.task", pose_path)
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=pose_path),
            running_mode=vision.RunningMode.VIDEO,
            min_pose_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        _models["opts"] = opts
        yolo_path = os.path.join(BASE_DIR, "yolov8n.pt")
        _models["ball"] = YOLO(yolo_path if os.path.isfile(yolo_path) else "yolov8n.pt")  # auto-downloads
    return _models


def _angle(a, b, c):
    a, b, c = (np.array(p, dtype=float) for p in (a, b, c))
    ba, bc = a - b, c - b
    den = np.linalg.norm(ba) * np.linalg.norm(bc)
    if den < 1e-8:
        return None
    return math.degrees(math.acos(np.clip(np.dot(ba, bc) / den, -1.0, 1.0)))


def _mid(a, b):
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _body_points(lm, vw, vh):
    """Pixel coords of the landmarks we need, only if visible; plus torso length."""
    ids = (0, 11, 12, 13, 14, 15, 16, 23, 24)
    pts = {i: (lm[i].x * vw, lm[i].y * vh) for i in ids if lm[i].visibility >= VISIBILITY_THRESHOLD}
    if all(k in pts for k in (11, 12, 23, 24)):
        pts["torso"] = math.dist(_mid(pts[11], pts[12]), _mid(pts[23], pts[24]))
    return pts


def _ramp(value, floor, target, higher):
    span = (target - floor) if higher else (floor - target)
    v = (value - floor) if higher else (floor - value)
    return float(min(1.0, max(0.0, v / span))) if span else 0.0


def evaluate_spike(idx, hist, fps, elbow):
    """Score the contact at 0-based frame index `idx` using the per-frame
    landmark history. Returns (score 0-100, metrics dict, tips list)."""
    if HIT_SIDE == "right":
        sh_i, el_i, wr_i, hip_i = 12, 14, 16, 24
    else:
        sh_i, el_i, wr_i, hip_i = 11, 13, 15, 23
    p = hist[idx]
    torso = p.get("torso") or next((hist[k]["torso"] for k in range(idx, max(-1, idx - 30), -1) if "torso" in hist[k]), None)
    values = {"elbow": elbow}

    if torso:
        # contact height: how far the wrist is above the head (nose), in torso lengths
        if 0 in p and wr_i in p:
            values["reach"] = (p[0][1] - p[wr_i][1]) / torso
        # shoulder elevation: angle hip - shoulder - elbow
        if sh_i in p and el_i in p and hip_i in p:
            values["shoulder"] = _angle(p[el_i], p[sh_i], p[hip_i])
        # trunk lean from vertical
        if all(k in p for k in (11, 12, 23, 24)):
            ms, mh = _mid(p[11], p[12]), _mid(p[23], p[24])
            values["trunk"] = math.degrees(math.atan2(abs(ms[0] - mh[0]), max(1e-6, mh[1] - ms[1])))
        # jump height: hip rise versus the player's earlier standing hip height
        far, near = JUMP_BASELINE_FRAMES
        base = [_mid(hist[k][23], hist[k][24])[1] for k in range(max(0, idx - far), max(0, idx - near))
                if 23 in hist[k] and 24 in hist[k]]
        now = [_mid(hist[k][23], hist[k][24])[1] for k in range(max(0, idx - 1), idx + 1)
               if 23 in hist[k] and 24 in hist[k]]
        if len(base) >= 5 and now:
            values["jump"] = (float(np.median(base)) - float(np.mean(now))) / torso
        # arm swing speed: peak wrist speed around contact, in torso lengths per second
        pre, post = SPEED_WINDOW
        best = None
        for k in range(max(1, idx - pre), min(len(hist) - 1, idx + post) + 1):
            if wr_i in hist[k] and wr_i in hist[k - 1]:
                s = math.dist(hist[k][wr_i], hist[k - 1][wr_i]) / torso * fps
                best = s if best is None else max(best, s)
        if best is not None:
            values["arm_speed"] = best

    metrics, tips, earned, possible = {}, [], 0.0, 0.0
    for key, c in CRITERIA.items():
        v = values.get(key)
        if v is None:
            continue
        credit = _ramp(v, c["floor"], c["target"], c["higher"])
        ok = v >= c["target"] if c["higher"] else v <= c["target"]
        metrics[key] = {
            "label": c["label"], "value": round(float(v), 2), "unit": c["unit"],
            "target": c["target"], "higher": c["higher"], "weight": c["weight"],
            "credit": round(credit, 2), "ok": bool(ok),
        }
        earned += c["weight"] * credit
        possible += c["weight"]
        if not ok:
            tips.append({"key": key, "label": c["label"], "tip": c["tip"], "lost": round(c["weight"] * (1 - credit), 1)})
    score = round(earned / possible * 100, 1) if possible else 0.0
    tips.sort(key=lambda t: -t["lost"])
    return score, metrics, tips


def analyze(video_path, progress=lambda done, total: None, should_stop=lambda: False):
    models = _load_models()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video (file may be corrupt or incomplete).")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    frames = []
    events = []
    hist = []      # per-frame landmark pixels, used for jump / speed / lean metrics
    pending = []   # contacts to score once the whole clip is processed
    contact_frames = 0
    good = improve = 0
    last_contact = -100
    frame_number = 0

    with vision.PoseLandmarker.create_from_options(models["opts"]) as pose:
        while not should_stop():
            ok, original = cap.read()
            if not ok:
                break
            frame_number += 1

            h, w = original.shape[:2]
            scale = min(800 / w, 700 / h)
            vw, vh = int(w * scale), int(h * scale)
            frame = cv2.resize(original, (vw, vh))

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = pose.detect_for_video(img, int(frame_number * 1000 / fps))

            rec = {"f": frame_number, "t": round((frame_number - 1) / fps, 4)}
            elbow = None
            wrist = None
            lm = None
            hist.append({})

            if res.pose_landmarks:
                lm = res.pose_landmarks[0]
                hist[-1] = _body_points(lm, vw, vh)
                rec["lm"] = {
                    str(i): [round(lm[i].x, 4), round(lm[i].y, 4), round(lm[i].visibility, 2)]
                    for i in BODY_IDS
                }
                pt = lambda i: (int(lm[i].x * vw), int(lm[i].y * vh))
                angles = {}
                for name, (a, b, c) in JOINTS.items():
                    if min(lm[a].visibility, lm[b].visibility, lm[c].visibility) < VISIBILITY_THRESHOLD:
                        continue
                    v = _angle(pt(a), pt(b), pt(c))
                    if v is None:
                        continue
                    angles[name] = round(v, 1)
                    if name == "RIGHT ELBOW":
                        elbow = v
                rec["angles"] = angles
                wi = 16 if HIT_SIDE == "right" else 15
                if lm[wi].visibility >= VISIBILITY_THRESHOLD:
                    wrist = pt(wi)

            best = None
            for r in models["ball"].predict(frame, classes=[32], conf=0.15, imgsz=640, verbose=False):
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    conf = float(box.conf[0])
                    if best is None or conf > best[4]:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        best = (x1, y1, x2, y2, conf)

            status = "BALL NOT DETECTED"
            if best is not None:
                x1, y1, x2, y2, conf = best
                rec["ball"] = [round(x1 / vw, 4), round(y1 / vh, 4), round(x2 / vw, 4), round(y2 / vh, 4), round(conf, 2)]
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                radius = max((x2 - x1) / 2, (y2 - y1) / 2)
                if wrist is None:
                    status = "WRIST NOT VISIBLE"
                else:
                    dist = math.hypot(cx - wrist[0], cy - wrist[1])
                    rec["dist"] = round(dist, 1)
                    if dist <= radius + CONTACT_MARGIN:
                        contact_frames += 1
                        rec["contact"] = True
                        status = "CONTACT"
                        if frame_number - last_contact > CONTACT_COOLDOWN:
                            last_contact = frame_number
                            if elbow is None:
                                status = "ELBOW ANGLE NOT VISIBLE"
                            else:
                                status = "SPIKE DETECTED"
                                pending.append((frame_number, rec, elbow))
                    else:
                        status = "CONTACT NOT FOUND"
            rec["status"] = status
            frames.append(rec)

            if frame_number % 3 == 0:
                progress(frame_number, total)

    cap.release()
    progress(total, total)

    # Score every contact now that the full landmark history is available.
    scores = []
    for fno, rec, elbow in pending:
        score, metrics, tips = evaluate_spike(fno - 1, hist, fps, elbow)
        verdict = "good" if score >= GOOD_SCORE else "improve"
        good += verdict == "good"
        improve += verdict == "improve"
        scores.append(score)
        rec["status"] = "GOOD SPIKE" if verdict == "good" else "IMPROVE SPIKE"
        events.append({
            "frame": fno,
            "t": rec["t"],
            "verdict": verdict,
            "elbow": round(elbow, 1),
            "score": score,
            "metrics": metrics,
            "tips": tips,
        })

    return {
        "video": os.path.basename(video_path),
        "fps": fps,
        "width": w if frames else 0,
        "height": h if frames else 0,
        "frames_total": frame_number,
        "good_angle": GOOD_SPIKE_ANGLE,
        "hit_side": HIT_SIDE,
        "good_score": GOOD_SCORE,
        "criteria": {k: {kk: vv for kk, vv in c.items() if kk != "tip"} for k, c in CRITERIA.items()},
        "summary": {
            "avg_score": round(sum(scores) / len(scores), 1) if scores else None,
            "frames": frame_number,
            "contact_frames": contact_frames,
            "good": good,
            "improve": improve,
        },
        "events": events,
        "frames": frames,
    }
