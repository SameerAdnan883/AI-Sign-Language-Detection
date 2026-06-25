import cv2
import mediapipe as mp
from mediapipe.tasks import python #imports task api base classes
from mediapipe.tasks.python import vision


#MODEL_PATH = "hand_landmarker.task"
MODEL_PATH="hand_landmarker.task"

# MediaPipe Hand Landmarker

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
) #load the model

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
) # pass the parameters to the model

detector = vision.HandLandmarker.create_from_options(options)


# Gesture Recognition

def recognize_gesture(hand_landmarks):

    tips = [4, 8, 12, 16, 20]

    thumb_tip = hand_landmarks[4]
    thumb_ip = hand_landmarks[3]

    index_tip = hand_landmarks[8]
    index_pip = hand_landmarks[6]

    middle_tip = hand_landmarks[12]
    middle_pip = hand_landmarks[10]

    ring_tip = hand_landmarks[16]
    ring_pip = hand_landmarks[14]

    pinky_tip = hand_landmarks[20]
    pinky_pip = hand_landmarks[18]

    fingers = []

    # Thumb
    if thumb_tip.x < thumb_ip.x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    fingers.append(1 if index_tip.y < index_pip.y else 0)
    fingers.append(1 if middle_tip.y < middle_pip.y else 0)
    fingers.append(1 if ring_tip.y < ring_pip.y else 0)
    fingers.append(1 if pinky_tip.y < pinky_pip.y else 0)

    # ------------------
    # Gesture Rules
    # ------------------

    if fingers == [0, 0, 0, 0, 0]:
        return "0"

    if fingers == [0, 1, 0, 0, 0]:
        return "1"

    if fingers == [0, 1, 1, 0, 0]:
        return "2"

    if fingers == [0, 1, 1, 1, 0]:
        return "3"

    if fingers == [0, 1, 1, 1, 1]:
        return "4"
    
    if fingers == [1, 1, 1, 1, 1]:
        return "5"
    if fingers == [1, 0, 0, 0, 0]:
        return "6"
    if fingers == [1, 1,0 ,0 ,0 ]:
        return "7"
    if fingers == [1, 1,1 ,0 ,0 ]:
        return "8"
    if fingers == [1, 1, 1 ,1 ,0 ]:
        return "9"
    if fingers == [1, 0,0 ,0 ,1 ]:
        return "10"

    return "UNKNOWN"


# ----------------------------
# Webcam
# ----------------------------

cap = cv2.VideoCapture(0)

timestamp = 0

gesture = "NO HAND DETECTED"

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )#mediapipe image

    result = detector.detect_for_video(
        mp_image,
        timestamp
    )

    h, w, _ = frame.shape

    # If hand is detected
    if result.hand_landmarks:

        for hand in result.hand_landmarks:

            # ----------------------------
            # Create landmark points
            # ----------------------------

            points = []

            for lm in hand:

                x = int(lm.x * w)
                y = int(lm.y * h)

                points.append((x, y))

            # ----------------------------
            # Hand Connections
            # ----------------------------

            HAND_CONNECTIONS = [

                (0,1),(1,2),(2,3),(3,4),

                (0,5),(5,6),(6,7),(7,8),

                (5,9),(9,10),(10,11),(11,12),

                (9,13),(13,14),(14,15),(15,16),

                (13,17),(17,18),(18,19),(19,20),

                (0,17)
            ]

            # ----------------------------
            # Draw Skeleton
            # ----------------------------

            for start, end in HAND_CONNECTIONS:

                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (255,255,255),
                    3,
                    cv2.LINE_AA
                )

            # ----------------------------
            # Draw Colorful Joints
            # ----------------------------

            joint_colors = [

                (0,255,255),     # Wrist

                (0,0,255),(0,0,255),(0,0,255),(0,0,255),          # Thumb

                (0,255,0),(0,255,0),(0,255,0),(0,255,0),          # Index

                (255,0,0),(255,0,0),(255,0,0),(255,0,0),          # Middle

                (0,255,255),(0,255,255),(0,255,255),(0,255,255), # Ring

                (255,0,255),(255,0,255),(255,0,255),(255,0,255)  # Pinky

            ]

            for i, point in enumerate(points):

                cv2.circle(
                    frame,
                    point,
                    8,
                    joint_colors[i],
                    -1,
                    cv2.LINE_AA
                )

            # ----------------------------
            # Detect Gesture
            # ----------------------------

            gesture = recognize_gesture(hand)

    # Resize frame
    frame = cv2.resize(frame, (1280, 720))

    # -------------------------
    # TOP TITLE BAR
    # -------------------------
    cv2.rectangle(frame, (0, 0), (1280, 60), (40, 40, 40), -1)

    cv2.putText(
        frame,
        "AI SIGN LANGUAGE NUMBER RECOGNITION",
        (180, 40),
        cv2.FONT_HERSHEY_DUPLEX,
        1.2,
        (0, 255, 255),
        2
    )

    # -------------------------
    # BOTTOM RESULT BAR
    # -------------------------
    cv2.rectangle(frame, (20, 620), (1260, 710), (0, 0, 0), -1)

    cv2.putText(
        frame,
        "NUMBER : " + gesture,
        (40, 680),
        cv2.FONT_HERSHEY_TRIPLEX,
        1.3,
        (255, 255, 255),
        2
    )

    # Display Window
    cv2.imshow("AI Sign Language Number Recognition", frame)

    timestamp += 33

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()