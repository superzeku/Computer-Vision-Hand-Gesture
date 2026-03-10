import cv2
import numpy as np
import joblib
import pyautogui
import time
from collections import deque, Counter

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# =============================
# LOAD MODEL
# =============================
model = joblib.load("hand_model.pkl")
le = joblib.load("label_encoder.pkl")

# =============================
# CONTROL CONFIG
# =============================
CONF_THRESHOLD = 0.85
WINDOW_SIZE = 8

# timers
repeat_delay = 0.8           # left/right seek
volume_repeat_delay = 0.12   # spam volume
cooldown_single = 1.5        # single trigger gestures

history = deque(maxlen=WINDOW_SIZE)

last_action_time = 0
last_triggered_action = None

# =============================
# MEDIAPIPE TASKS
# =============================
base_options = python.BaseOptions(
    model_asset_path="hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)

landmarker = vision.HandLandmarker.create_from_options(options)

# =============================
# CAMERA
# =============================
cap = cv2.VideoCapture(0)

print("Bạn có 3 giây để click vào Youtube...")
time.sleep(3)

# =============================
# FEATURE EXTRACTION (GIỐNG TRAIN)
# =============================
def extract_features(hand_landmarks):

    wrist_x = hand_landmarks[0].x
    wrist_y = hand_landmarks[0].y

    coords = []
    for lm in hand_landmarks:
        coords.append(lm.x - wrist_x)
        coords.append(lm.y - wrist_y)

    coords = np.array(coords)

    middle_tip = hand_landmarks[12]
    scale = np.sqrt(
        (middle_tip.x - wrist_x)**2 +
        (middle_tip.y - wrist_y)**2
    )

    if scale != 0:
        coords = coords / scale

    fingertip_ids = [4, 8, 12, 16, 20]
    distances = []

    for tip_id in fingertip_ids:
        tip = hand_landmarks[tip_id]
        dist = np.sqrt(
            (tip.x - wrist_x)**2 +
            (tip.y - wrist_y)**2
        )
        distances.append(dist / scale if scale != 0 else 0)

    final = list(coords) + distances
    return np.array(final).reshape(1, -1)

# =============================
# ACTION HANDLER
# =============================
def send_action(gesture):
    global last_action_time, last_triggered_action

    current_time = time.time()

    # ===== CONTINUOUS VOLUME =====
    if gesture == "up":
        if current_time - last_action_time > volume_repeat_delay:
            pyautogui.press("volumeup")
            last_action_time = current_time
        return

    if gesture == "down":
        if current_time - last_action_time > volume_repeat_delay:
            pyautogui.press("volumedown")
            last_action_time = current_time
        return

    # ===== SEEK (REPEAT) =====
    if gesture in ["right", "left"]:
        if current_time - last_action_time > repeat_delay:
            if gesture == "right":
                pyautogui.press("l")
                print("FORWARD 10s")
            else:
                pyautogui.press("j")
                print("BACK 10s")
            last_action_time = current_time
        return

    # ===== SINGLE TRIGGER =====
    if (
        gesture != last_triggered_action
        and current_time - last_action_time > cooldown_single
    ):

        if gesture == "like":
            pyautogui.press("k")
            print("PLAY/PAUSE")

        elif gesture == "open":
            pyautogui.press("f")
            print("FULLSCREEN")

        last_action_time = current_time
        last_triggered_action = gesture
# =============================
# DISPLAY MAP
# =============================
gesture_display_map = {
    "like": "like -> play/pause",
    "open": "open -> fullscreen",
    "right": "right -> forward 10s",
    "left": "left -> back 10s",
    "up": "up -> volume up",
    "down": "down -> volume down"
}

# =============================
# MAIN LOOP
# =============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = landmarker.detect(mp_image)

    gesture_text = "No Hand"

    if result.hand_landmarks:

        hand_landmarks = result.hand_landmarks[0]
        features = extract_features(hand_landmarks)

        probs = model.predict_proba(features)[0]
        max_prob = np.max(probs)
        pred_class = np.argmax(probs)

        if max_prob > CONF_THRESHOLD:

            gesture = le.inverse_transform([pred_class])[0]
            history.append(gesture)

            if len(history) == WINDOW_SIZE:
                stable_gesture = Counter(history).most_common(1)[0][0]
                display_text = gesture_display_map.get(stable_gesture, stable_gesture)
                gesture_text = f"{display_text} ({max_prob:.2f})"
                send_action(stable_gesture)

        else:
            history.clear()
            last_triggered_action = None

    else:
        history.clear()
        last_triggered_action = None
        last_action_time = 0

    cv2.putText(frame, gesture_text, (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)

    cv2.imshow("Hand Control", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    if cv2.getWindowProperty("Hand Control", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()