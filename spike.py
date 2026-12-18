import sys
import os
import math
import urllib.request

import cv2
import numpy as np
import mediapipe as mp  # type: ignore
from mediapipe.tasks import python as mp_python  # type: ignore
from mediapipe.tasks.python import vision  # type: ignore
from ultralytics import YOLO  # type: ignore

import tkinter as tk
from tkinter import filedialog, messagebox

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

HIT_SIDE = "right"
VISIBILITY_THRESHOLD = 0.5
CONTACT_MARGIN = 35

# Spike evaluation threshold
GOOD_SPIKE_ANGLE = 140

VIDEO_TYPES = [
    ("Video files", "*.mp4 *.mov *.avi *.mkv *.wmv *.m4v *.webm"),
    ("All files", "*.*"),
]

# ==========================================
# VIDEO SELECTION (UPLOAD)
# ==========================================


def select_video():
    """
    Let the user choose a video.
    1) If a path is passed on the command line, use it:
         python spike.py my_video.mp4
    2) Otherwise open a file picker window.
    """
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        return sys.argv[1]

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)  # bring dialog to front

    path = filedialog.askopenfilename(
        title="Select your volleyball video",
        initialdir=BASE_DIR,
        filetypes=VIDEO_TYPES,
    )

    root.destroy()
    return path


VIDEO_PATH = select_video()

if not VIDEO_PATH:
    raise SystemExit("No video selected. Exiting.")

if not os.path.isfile(VIDEO_PATH):
    raise SystemExit("File not found: " + VIDEO_PATH)

print("Selected video:", VIDEO_PATH)

# ==========================================
# LOAD MODELS
# ==========================================

MODEL_PATH = os.path.join(BASE_DIR, "pose_landmarker_full.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)

if not os.path.isfile(MODEL_PATH):
    print("Downloading pose model (one time)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

pose_options = vision.PoseLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    min_pose_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

print("Loading volleyball detection model...")
ball_model = YOLO("yolov8n.pt")
print("Models loaded!")

# ==========================================
# BODY CONNECTIONS
# ==========================================

BODY_CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28)
]

BODY_IDS = [
    11, 12, 13, 14, 15, 16,
    23, 24, 25, 26, 27, 28
]

# ==========================================
# JOINT ANGLES
# ==========================================

JOINTS = {
    "RIGHT ELBOW": (12, 14, 16),
    "LEFT ELBOW": (11, 13, 15),
    "RIGHT SHOULDER": (14, 12, 24),
    "LEFT SHOULDER": (13, 11, 23),
    "RIGHT KNEE": (24, 26, 28),
    "LEFT KNEE": (23, 25, 27),
    "RIGHT HIP": (12, 24, 26),
    "LEFT HIP": (11, 23, 25)
}


def calculate_angle(a, b, c):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    ba = a - b
    bc = c - b

    denominator = (
        np.linalg.norm(ba) *
        np.linalg.norm(bc)
    )

    if denominator < 1e-8:
        return None

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return math.degrees(math.acos(cosine))


# ==========================================
# VIDEO
# ==========================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise SystemExit("Cannot open video: " + VIDEO_PATH)

fps = cap.get(cv2.CAP_PROP_FPS) or 30

window_name = "VOLLEYBALL SPIKE ANALYZER"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 1200, 720)

# ==========================================
# TRACKING VARIABLES
# ==========================================

contact_candidates = 0
good_spikes = 0
improve_spikes = 0
frame_number = 0

# Avoid counting the same contact in consecutive frames
last_contact_frame = -100
CONTACT_COOLDOWN = 8

# ==========================================
# MEDIAPIPE POSE (Tasks API)
# ==========================================

with vision.PoseLandmarker.create_from_options(pose_options) as pose:

    while True:

        success, original_frame = cap.read()

        if not success:
            break

        frame_number += 1

        # Resize frame
        h, w = original_frame.shape[:2]

        scale = min(800 / w, 700 / h)

        frame = cv2.resize(
            original_frame,
            (int(w * scale), int(h * scale))
        )

        video_h, video_w = frame.shape[:2]

        canvas = np.zeros((720, 1200, 3), dtype=np.uint8)

        canvas[0:video_h, 0:video_w] = frame
        canvas[:, 820:1200] = (25, 25, 25)

        cv2.putText(
            canvas,
            "JOINT ANGLES",
            (845, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2
        )

        # ==================================
        # POSE DETECTION
        # ==================================

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(frame_number * 1000 / fps)
        results = pose.detect_for_video(mp_image, timestamp_ms)

        landmarks = None
        right_elbow_angle = None
        right_wrist = None

        if results.pose_landmarks:

            landmarks = results.pose_landmarks[0]

            def get_point(index):
                return (
                    int(landmarks[index].x * video_w),
                    int(landmarks[index].y * video_h)
                )

            # Draw skeleton
            for start, end in BODY_CONNECTIONS:

                if min(
                    landmarks[start].visibility,
                    landmarks[end].visibility
                ) < VISIBILITY_THRESHOLD:
                    continue

                cv2.line(
                    canvas,
                    get_point(start),
                    get_point(end),
                    (0, 255, 255),
                    3
                )

            # Draw body joints
            for idx in BODY_IDS:

                if landmarks[idx].visibility < VISIBILITY_THRESHOLD:
                    continue

                cv2.circle(
                    canvas,
                    get_point(idx),
                    6,
                    (0, 0, 255),
                    -1
                )

            # Calculate joint angles
            y = 90

            for name, (a, b, c) in JOINTS.items():

                visibility = min(
                    landmarks[a].visibility,
                    landmarks[b].visibility,
                    landmarks[c].visibility
                )

                if visibility < VISIBILITY_THRESHOLD:
                    continue

                value = calculate_angle(
                    get_point(a),
                    get_point(b),
                    get_point(c)
                )

                if value is None:
                    continue

                if name == "RIGHT ELBOW":
                    right_elbow_angle = value

                cv2.circle(
                    canvas,
                    get_point(b),
                    11,
                    (0, 255, 0),
                    3
                )

                cv2.putText(
                    canvas,
                    name,
                    (845, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (200, 200, 200),
                    1
                )

                cv2.putText(
                    canvas,
                    f"{value:.1f} deg",
                    (845, y + 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.95,
                    (0, 255, 0),
                    2
                )

                y += 68

            # Get hitting wrist
            wrist_index = 16 if HIT_SIDE == "right" else 15

            if landmarks[wrist_index].visibility >= VISIBILITY_THRESHOLD:
                right_wrist = get_point(wrist_index)

        # ==================================
        # YOLO BALL DETECTION
        # ==================================

        ball_results = ball_model.predict(
            frame,
            classes=[32],
            conf=0.15,
            imgsz=640,
            verbose=False
        )

        best_ball = None

        for result in ball_results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                confidence = float(box.conf[0])

                if (
                    best_ball is None
                    or confidence > best_ball["confidence"]
                ):
                    best_ball = {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "confidence": confidence
                    }

        # ==================================
        # CONTACT + SPIKE EVALUATION
        # ==================================

        message = "CONTACT NOT FOUND"
        message_color = (0, 165, 255)

        if best_ball is not None:

            x1 = best_ball["x1"]
            y1 = best_ball["y1"]
            x2 = best_ball["x2"]
            y2 = best_ball["y2"]

            confidence = best_ball["confidence"]

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            ball_radius = max(
                (x2 - x1) / 2,
                (y2 - y1) / 2
            )

            cv2.rectangle(
                canvas,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            cv2.circle(
                canvas,
                (center_x, center_y),
                6,
                (255, 0, 255),
                -1
            )

            cv2.putText(
                canvas,
                f"BALL {confidence * 100:.0f}%",
                (x1, max(25, y1 - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            if landmarks is not None and right_wrist is not None:

                wrist_x, wrist_y = right_wrist

                distance = math.sqrt(
                    (center_x - wrist_x) ** 2 +
                    (center_y - wrist_y) ** 2
                )

                threshold = ball_radius + CONTACT_MARGIN

                cv2.line(
                    canvas,
                    (wrist_x, wrist_y),
                    (center_x, center_y),
                    (255, 0, 255),
                    2
                )

                cv2.putText(
                    canvas,
                    f"DIST: {distance:.1f}px",
                    (845, 650),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 0),
                    2
                )

                if distance <= threshold:

                    contact_candidates += 1

                    cv2.circle(
                        canvas,
                        (center_x, center_y),
                        18,
                        (0, 0, 255),
                        3
                    )

                    cv2.circle(
                        canvas,
                        (wrist_x, wrist_y),
                        15,
                        (0, 0, 255),
                        3
                    )

                    if frame_number - last_contact_frame > CONTACT_COOLDOWN:

                        last_contact_frame = frame_number

                        if right_elbow_angle is not None:

                            if right_elbow_angle > GOOD_SPIKE_ANGLE:

                                message = "GOOD SPIKE!"
                                message_color = (0, 255, 0)
                                good_spikes += 1

                            else:

                                message = "IMPROVE SPIKE"
                                message_color = (0, 0, 255)
                                improve_spikes += 1

                        else:
                            message = "ELBOW ANGLE NOT VISIBLE"
                            message_color = (0, 165, 255)

                else:
                    message = "CONTACT NOT FOUND"

            else:
                message = "WRIST NOT VISIBLE"

        else:
            message = "BALL NOT DETECTED"

        # ==================================
        # SPIKE RESULT PANEL
        # ==================================

        cv2.putText(
            canvas,
            "SPIKE RESULT",
            (845, 610),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            canvas,
            message,
            (845, 690),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            message_color,
            2
        )

        # ==================================
        # DISPLAY COUNTERS
        # ==================================

        cv2.putText(
            canvas,
            f"GOOD: {good_spikes}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            canvas,
            f"IMPROVE: {improve_spikes}",
            (30, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        cv2.imshow(window_name, canvas)

        # ESC or Q to quit
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

# ==========================================
# CLEANUP
# ==========================================

cap.release()

cv2.destroyAllWindows()

print("\nAnalysis completed!")
print("Frames processed:", frame_number)
print("Contact candidate frames:", contact_candidates)
print("Good spikes:", good_spikes)
print("Spikes to improve:", improve_spikes)