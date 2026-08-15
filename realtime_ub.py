"""
realtime_ub.py — Real-time ASL with Upper Body 2D model
Uses only hands + upper body pose (no face, no legs, no Z)

Usage:
    python realtime_ub.py --model models/asl_model_ub.pt --camera 0

Controls:
    Q / ESC  — quit
    C        — clear buffer
    S        — save current sign
"""

import os
import argparse
import collections
import time

import cv2
import numpy as np
import mediapipe as mp
import torch
import torch.nn.functional as F

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

SEQUENCE_LEN      = 64
CONFIDENCE_THRESH = 0.45
SMOOTHING_WINDOW  = 15
FONT              = cv2.FONT_HERSHEY_SIMPLEX

mp_holistic = mp.solutions.holistic
mp_drawing  = mp.solutions.drawing_utils

NUM_HAND         = 21
NUM_POSE         = 33
UPPER_BODY_IDX   = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
NUM_UPPER_POSE   = len(UPPER_BODY_IDX)   # 15
FEATURE_DIM      = (NUM_HAND + NUM_HAND + NUM_UPPER_POSE) * 2   # 114


# ─── Feature extraction ───────────────────────────────────────────────────────

def extract_keypoints_ub(results) -> np.ndarray:
    """Extract upper body 2D landmarks — 114 features."""
    # Left hand x,y
    lh = (np.array([[lm.x, lm.y] for lm in results.left_hand_landmarks.landmark])
          if results.left_hand_landmarks else np.zeros((NUM_HAND, 2)))

    # Right hand x,y
    rh = (np.array([[lm.x, lm.y] for lm in results.right_hand_landmarks.landmark])
          if results.right_hand_landmarks else np.zeros((NUM_HAND, 2)))

    # Upper body pose x,y only — drop legs and face
    if results.pose_landmarks:
        all_pose = np.array([[lm.x, lm.y] for lm in results.pose_landmarks.landmark])
        pose_ub  = all_pose[UPPER_BODY_IDX]   # (15, 2)
    else:
        pose_ub = np.zeros((NUM_UPPER_POSE, 2))

    return np.concatenate([lh.flatten(), rh.flatten(), pose_ub.flatten()])  # (114,)


def normalize_ub(kp: np.ndarray) -> np.ndarray:
    """Normalize relative to nose. Nose is at index 84,85."""
    nose_x = kp[84]
    nose_y = kp[85]
    out    = kp.copy()
    for i in range(0, FEATURE_DIM, 2):
        out[i]   -= nose_x
        out[i+1] -= nose_y
    return out


# ─── Drawing ──────────────────────────────────────────────────────────────────

def draw_landmarks(frame, results):
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(80, 22, 10),  thickness=1, circle_radius=1),
            mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=1),
        )
    for lm in [results.left_hand_landmarks, results.right_hand_landmarks]:
        if lm:
            mp_drawing.draw_landmarks(
                frame, lm, mp_holistic.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(121, 22, 76),  thickness=1, circle_radius=3),
                mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=1),
            )


def draw_ui(frame, sign, confidence, history, buf_fill):
    h, w   = frame.shape[:2]
    conf_p = int(confidence * 100)
    color  = (0, 210, 90) if confidence >= CONFIDENCE_THRESH else (80, 80, 200)

    # Top bar
    cv2.rectangle(frame, (0, 0), (w, 70), (25, 25, 25), -1)
    cv2.putText(frame, sign.upper(), (10, 45), FONT, 1.2, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"{conf_p}%", (w - 80, 45), FONT, 1.0, color, 2)

    # Buffer fill bar
    bar_w = int(w * buf_fill / SEQUENCE_LEN)
    cv2.rectangle(frame, (0, 68), (bar_w, 74), (80, 200, 120), -1)
    cv2.rectangle(frame, (0, 68), (w, 74),     (50, 50, 50),  1)

    # Bottom history bar
    cv2.rectangle(frame, (0, h - 60), (w, h), (20, 20, 20), -1)
    hist_text = "  |  ".join(list(history)[-5:])
    cv2.putText(frame, hist_text,              (10, h-30), FONT, 0.55, (200,200,200), 1)
    cv2.putText(frame, "Q=quit  C=clear  S=save", (10, h-10), FONT, 0.4,  (100,100,100), 1)

    # Mode label
    cv2.putText(frame, "UB-2D Mode", (w - 120, 20), FONT, 0.45, (150, 150, 150), 1)
    return frame


# ─── Smoother ─────────────────────────────────────────────────────────────────

class Smoother:
    def __init__(self, window=SMOOTHING_WINDOW):
        self.buf = collections.deque(maxlen=window)

    def update(self, sign, conf):
        if conf >= CONFIDENCE_THRESH:
            self.buf.append(sign)

    def get(self):
        if not self.buf:
            return ""
        return collections.Counter(self.buf).most_common(1)[0][0]


# ─── Main ─────────────────────────────────────────────────────────────────────

def run(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from model import ASLTransformer, ASLRecognizer
    ckpt            = torch.load(args.model, map_location=device)
    num_classes     = ckpt["num_classes"]
    label_map       = ckpt["label_map"]
    idx_to_sign     = {v: k for k, v in label_map.items()}
    use_transformer = ckpt.get("use_transformer", True)
    input_dim       = ckpt.get("input_dim", FEATURE_DIM)

    if use_transformer:
        model = ASLTransformer(
            input_dim=input_dim, d_model=256, nhead=8,
            num_layers=4, num_classes=num_classes, dropout=0.0,
        )
    else:
        model = ASLRecognizer(
            input_dim=input_dim, hidden_dim=256,
            num_layers=2, num_classes=num_classes, dropout=0.0,
        )

    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    print(f"Upper Body 2D Model loaded")
    print(f"  Signs     : {num_classes}")
    print(f"  Input dim : {input_dim} features")
    print(f"  Val acc   : {ckpt.get('val_accuracy', '?'):.1%}")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Cannot open camera {args.camera}")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    frame_buffer = collections.deque(maxlen=SEQUENCE_LEN)
    smoother     = Smoother()
    history      = collections.deque(maxlen=10)
    current_sign = "Waiting..."
    current_conf = 0.0
    fps, fps_t   = 0.0, time.time()
    frame_count  = 0

    print("\nCamera running!")
    print("Stand so your hands and upper body are visible.")
    print("Controls: Q=quit  C=clear  S=save sign")

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame  = cv2.flip(frame, 1)
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)
            rgb.flags.writeable = True

            # Extract upper body 2D features
            kp = extract_keypoints_ub(results)
            kp = normalize_ub(kp)
            frame_buffer.append(kp)

            # Run inference when buffer is full
            if len(frame_buffer) == SEQUENCE_LEN:
                seq = np.array(frame_buffer, dtype=np.float32)   # (64, 114)
                x   = torch.tensor(seq).unsqueeze(0).to(device)  # (1, 64, 114)

                with torch.no_grad():
                    logits = model(x)
                    probs  = F.softmax(logits, dim=-1)[0]
                    conf, idx = probs.max(0)
                    conf = conf.item()
                    sign = idx_to_sign.get(idx.item(), "?")

                smoother.update(sign, conf)
                smoothed = smoother.get()
                if smoothed:
                    current_sign = smoothed
                current_conf = conf

            # Draw skeleton + UI
            draw_landmarks(frame, results)
            frame = draw_ui(frame, current_sign, current_conf,
                            history, len(frame_buffer))

            # FPS counter
            frame_count += 1
            if frame_count % 30 == 0:
                fps   = 30 / (time.time() - fps_t)
                fps_t = time.time()
            cv2.putText(frame, f"FPS:{fps:.0f}",
                        (frame.shape[1] - 80, 52), FONT, 0.5, (120, 120, 120), 1)

            cv2.imshow("ASL Upper Body 2D Recognition", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                current_sign = "Waiting..."
                current_conf = 0.0
                smoother.buf.clear()
                frame_buffer.clear()
            elif key == ord("s"):
                if current_sign not in ("Waiting...", "?"):
                    history.append(current_sign)
                    print(f"Saved: {current_sign}")

    cap.release()
    cv2.destroyAllWindows()

    if history:
        print(f"\nSaved signs: {list(history)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time ASL with upper body 2D model")
    parser.add_argument("--model",  default="models/asl_model_ub.pt")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    run(args)
