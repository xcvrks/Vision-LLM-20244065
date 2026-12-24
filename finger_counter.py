import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# 중간 점 기준으로 각도 계산하는 함수
def calculate_angle(p1, p2, p3):
    vector1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    vector2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])

    magnitude1 = np.linalg.norm(vector1)
    magnitude2 = np.linalg.norm(vector2)

    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0

    cosine = np.dot(vector1, vector2) / (magnitude1 * magnitude2)
    cosine = np.clip(cosine, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


# 손가락별 (관절1, 꺾이는 관절, 끝) 번호
FINGERS = [
    (2, 3, 4),     # 엄지
    (5, 6, 8),     # 검지
    (9, 10, 12),   # 중지
    (13, 14, 16),  # 약지
    (17, 18, 20),  # 새끼
]


# 한 손에서 펴진 손가락 개수 세기
def count_fingers(hand):
    count = 0
    for a, b, c in FINGERS:
        angle = calculate_angle(hand[a], hand[b], hand[c])
        if angle > 160:
            count += 1
    return count


# 모델 준비
base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/hand_landmarker.task")
options = vision.HandLandmarkerOptions(base_options=base_option, num_hands=2)
hand_detector = vision.HandLandmarker.create_from_options(options)
connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # 거울 모드
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = hand_detector.detect(mp_image)

    h, w, _ = frame.shape
    total = 0

    for hand in result.hand_landmarks:
        total += count_fingers(hand)

        # 손 그리기
        points = [(int(p.x * w), int(p.y * h)) for p in hand]
        for c in connections:
            cv2.line(frame, points[c.start], points[c.end], (0, 255, 0), 2)
        for pt in points:
            cv2.circle(frame, pt, 4, (0, 0, 255), -1)

    cv2.putText(frame, f"Fingers: {total}", (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 4)

    cv2.imshow("Finger Counter", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
