import cv2
import time
import random
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ---------- 손가락 판별 ----------
def calculate_angle(p1, p2, p3):
    v1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    v2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])
    m1, m2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if m1 == 0 or m2 == 0:
        return 0.0
    cosine = np.clip(np.dot(v1, v2) / (m1 * m2), -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def distance(p1, p2):
    return np.linalg.norm([p1.x - p2.x, p1.y - p2.y])


def count_fingers(hand):
    count = 0
    wrist = hand[0]
    if distance(hand[4], hand[17]) > distance(hand[3], hand[17]) and \
       calculate_angle(hand[2], hand[3], hand[4]) > 150:
        count += 1
    for mcp, pip, tip in [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]:
        if distance(hand[tip], wrist) > distance(hand[pip], wrist) * 1.2 and \
           calculate_angle(hand[mcp], hand[pip], hand[tip]) > 160:
            count += 1
    return count


def get_gesture(count):
    if count == 0:
        return "Rock"
    elif count == 2:
        return "Scissors"
    elif count == 5:
        return "Paper"
    return "?"


def judge(user, com):
    if user == "?":
        return "Try again"
    if user == com:
        return "Draw"
    wins = {("Rock", "Scissors"), ("Scissors", "Paper"), ("Paper", "Rock")}
    return "You Win!" if (user, com) in wins else "You Lose"


# ---------- 모델 ----------
base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/hand_landmarker.task")
options = vision.HandLandmarkerOptions(base_options=base_option, num_hands=1)
hand_detector = vision.HandLandmarker.create_from_options(options)
connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

# ---------- 게임 상태 ----------
cap = cv2.VideoCapture(0)
start_time = None          # 카운트다운 시작 시각
user_move, com_move, result = "", "", ""
win, lose = 0, 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result_hand = hand_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    h, w, _ = frame.shape
    gesture = "?"

    if result_hand.hand_landmarks:
        hand = result_hand.hand_landmarks[0]
        gesture = get_gesture(count_fingers(hand))

        points = [(int(p.x * w), int(p.y * h)) for p in hand]
        for c in connections:
            cv2.line(frame, points[c.start], points[c.end], (0, 255, 0), 2)

    # 카운트다운
    if start_time is not None:
        remain = 3 - int(time.time() - start_time)
        if remain > 0:
            cv2.putText(frame, str(remain), (w // 2 - 40, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 0, 255), 10)
        else:
            user_move = gesture
            com_move = random.choice(["Rock", "Scissors", "Paper"])
            result = judge(user_move, com_move)
            if result == "You Win!":
                win += 1
            elif result == "You Lose":
                lose += 1
            start_time = None

    # 화면 표시
    cv2.putText(frame, f"Now: {gesture}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, f"You: {user_move}  COM: {com_move}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    cv2.putText(frame, result, (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    cv2.putText(frame, f"Win {win} : Lose {lose}", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, "SPACE: play  Q: quit", (w - 330, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    cv2.imshow("Rock Paper Scissors", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord(' ') and start_time is None:
        start_time = time.time()
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
