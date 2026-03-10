import cv2
import mediapipe as mp
import csv
import os

label = input("Nhập nhãn (like/open/right/left/up/down): ")
target_samples = int(input("Số mẫu muốn thu: "))

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.1,
    min_tracking_confidence=0.1
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

file_name = "raw_hand_data.csv"
file_exists = os.path.isfile(file_name)

f = open(file_name, "a", newline="")
writer = csv.writer(f)

# HEADER
if not file_exists:
    header = []
    for i in range(21):
        header.append(f"x{i}")
        header.append(f"y{i}")
    header.append("label")
    writer.writerow(header)

sample_count = 0
frame_count = 0
save_every = 10

print("Bắt đầu thu dữ liệu RAW...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:

            frame_count += 1

            if frame_count % save_every == 0:

                coords = []

                for lm in handLms.landmark:
                    coords.append(lm.x)
                    coords.append(lm.y)

                coords.append(label)

                writer.writerow(coords)
                sample_count += 1

            mp_draw.draw_landmarks(
                frame, handLms, mp_hands.HAND_CONNECTIONS
            )

    cv2.putText(frame, f"Label: {label}", (10,40),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    cv2.putText(frame, f"Samples: {sample_count}/{target_samples}", (10,80),
                cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,255),2)

    cv2.imshow("Collect RAW Data", frame)

    if sample_count >= target_samples:
        print("Đã đủ mẫu")
        break

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
f.close()
cv2.destroyAllWindows()

print("Hoàn tất thu dữ liệu RAW")