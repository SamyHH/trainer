import numpy as np
import pandas as pd
import copy

import streamlit as st

from tensorflow.keras.models import load_model

import cv2
import mediapipe as mp
from mediapipe.framework.formats import landmark_pb2

WHITE_COLOR = (224, 224, 224)
BLACK_COLOR = (0, 0, 0)
RED_COLOR = (0, 0, 255)
GREEN_COLOR = (0, 128, 0)
BLUE_COLOR = (255, 0, 0)


def calculate_3d_angle(point1, point2, point3=None):
    """
    Calculate the angle between two 3D vectors.

    Parameters:
    - point1, point2, point3: numpy arrays representing points in 3D space.
      If point3 is provided, the vectors will be calculated as:
      vec1 = point2 - point1
      vec2 = point3 - point1
      Otherwise, it calculates the angle between the origin and point1 and point2.

    Returns:
    - angle: the angle in degrees between the two vectors.
    """
    if point3 is not None:
        # Compute vectors
        vec1 = point2 - point1
        vec2 = point3 - point1
    else:
        # Default to vectors originating from the origin
        vec1 = point1
        vec2 = point2

    # Compute dot product and magnitudes
    dot_product = np.dot(vec1, vec2)
    mag1 = np.linalg.norm(vec1)
    mag2 = np.linalg.norm(vec2)

    # Calculate cosine of the angle
    cos_theta = dot_product / (mag1 * mag2)

    # Ensure the value is clamped between -1 and 1 to avoid numerical issues
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    # Compute the angle in radians and then convert to degrees
    angle = np.arccos(cos_theta)
    return np.degrees(angle)


mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Set up the Streamlit app interface
# st.title('Tr_AI_ner')
# st.header("Start to check your training!")

# video_input = st.checkbox("Start online assistance", value=True)

# if video_input:
#     stframe = st.empty()

    # Load Model
model = load_model('/Users/adrianfiszbejn/code/Afisz/trainer/notebooks/Adrian/model_landmarks_bi_lstm_world.keras')

cap = cv2.VideoCapture(0)
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1080)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

## Setup mediapipe instance
with mp_pose.Pose(static_image_mode=False,            # False for video streaming
                    model_complexity=2,                 # Model complexity (higher means more accurate but slower)
                    smooth_landmarks=True,              # Smooth landmarks for video
                    enable_segmentation=False,          # Optional: Enable segmentation if needed
                    min_detection_confidence=0.5,       # Minimum confidence for detection
                    min_tracking_confidence=0.5) as pose:

    SEQUENCE_LENGTH = 30
    current_sequence = []
    landmarks = None

    while cap.isOpened():
        ret, frame = cap.read()

        # Recolor image to RGB
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False

        # Make detection
        results = pose.process(image)

        # Recolor back to BGR
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Extract landmarks
        try:
            if not results.pose_world_landmarks or not results.pose_landmarks:
                continue

            world_landmarks = results.pose_world_landmarks.landmark
            landmarks = copy.deepcopy(results.pose_landmarks)

            # Get coordinates
            world_left_index = np.array([world_landmarks[mp_pose.PoseLandmark.LEFT_INDEX.value].x, world_landmarks[mp_pose.PoseLandmark.LEFT_INDEX.value].y, world_landmarks[mp_pose.PoseLandmark.LEFT_INDEX.value].z])
            world_left_shoulder = np.array([world_landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, world_landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y, world_landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].z])
            world_left_elbow = np.array([world_landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, world_landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y, world_landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].z])
            world_left_wrist = np.array([world_landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x, world_landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y, world_landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].z])
            world_left_hip = np.array([world_landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, world_landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y, world_landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].z])
            world_left_knee = np.array([world_landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x, world_landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y, world_landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].z])
            world_right_shoulder = np.array([world_landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, world_landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y, world_landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].z])
            world_right_elbow = np.array([world_landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x, world_landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y, world_landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].z])
            world_right_wrist = np.array([world_landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x, world_landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y, world_landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].z])
            world_right_hip = np.array([world_landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x, world_landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y, world_landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].z])
            world_right_knee = np.array([world_landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x, world_landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y, world_landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].z])
            world_right_index = np.array([world_landmarks[mp_pose.PoseLandmark.RIGHT_INDEX.value].x, world_landmarks[mp_pose.PoseLandmark.RIGHT_INDEX.value].y, world_landmarks[mp_pose.PoseLandmark.RIGHT_INDEX.value].z])

            # left_hip_joint_angle = calculate_3d_angle(world_left_hip, world_left_knee, world_left_shoulder) / 180
            # left_shoulder_joint_angle = calculate_3d_angle(world_left_shoulder, world_left_hip, world_left_elbow) / 180
            # left_elbow_joint_angle = calculate_3d_angle(world_left_elbow, world_left_shoulder, world_left_wrist) / 180
            # left_wrist_joint_angle = calculate_3d_angle(world_left_wrist, world_left_index, world_left_elbow) / 180
            # right_hip_joint_angle = calculate_3d_angle(world_right_hip, world_right_knee, world_right_shoulder) / 180
            # right_shoulder_joint_angle = calculate_3d_angle(world_right_shoulder, world_right_hip, world_right_elbow) / 180
            # right_elbow_joint_angle = calculate_3d_angle(world_right_elbow, world_right_shoulder, world_right_wrist) / 180
            # right_wrist_joint_angle = calculate_3d_angle(world_right_wrist, world_right_index, world_right_elbow) / 180

            frame_data = [world_left_shoulder[0], world_left_shoulder[1], world_left_shoulder[2],
                          world_right_shoulder[0], world_right_shoulder[1], world_right_shoulder[2],
                          world_left_elbow[0], world_left_elbow[1], world_left_elbow[2],
                          world_right_elbow[0], world_right_elbow[1], world_right_elbow[2],
                          world_left_wrist[0], world_left_wrist[1], world_left_wrist[2],
                          world_right_wrist[0], world_right_wrist[1], world_right_wrist[2],
                          world_left_hip[0], world_left_hip[1], world_left_hip[2],
                          world_right_hip[0], world_right_hip[1], world_right_hip[2],
                        #   left_hip_joint_angle, left_shoulder_joint_angle,
                        #   left_elbow_joint_angle, left_wrist_joint_angle,
                        #   right_hip_joint_angle, right_shoulder_joint_angle,
                        #   right_elbow_joint_angle, right_wrist_joint_angle]
                        ]


            left_shoulder_angle_dif = None

            if len(current_sequence) < SEQUENCE_LENGTH:
                current_sequence.append(frame_data)
            else:
                current_sequence.append(frame_data)
                current_sequence.pop(0)

                X = np.expand_dims(np.array(current_sequence), axis=0)
                y_predict = model.predict(X, verbose=0)[0][0]

                landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x *= y_predict[0] / world_landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x
                landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y *= y_predict[1] / world_landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y
                landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER.value].z *= y_predict[2] / world_landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].z

                landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x *= y_predict[3] / world_landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x
                landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y *= y_predict[4] / world_landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y
                landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].z *= y_predict[5] / world_landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].z

                landmarks.landmark[mp_pose.PoseLandmark.LEFT_ELBOW.value].x *= y_predict[6] / world_landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x
                landmarks.landmark[mp_pose.PoseLandmark.LEFT_ELBOW.value].y *= y_predict[7] / world_landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y
                landmarks.landmark[mp_pose.PoseLandmark.LEFT_ELBOW.value].z *= y_predict[8] / world_landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].z

                landmarks.landmark[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x *= y_predict[9] / world_landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x
                landmarks.landmark[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y *= y_predict[10] / world_landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y
                landmarks.landmark[mp_pose.PoseLandmark.RIGHT_ELBOW.value].z *= y_predict[11] / world_landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].z

                landmarks.landmark[mp_pose.PoseLandmark.LEFT_WRIST.value].x *= y_predict[12] / world_landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x
                landmarks.landmark[mp_pose.PoseLandmark.LEFT_WRIST.value].y *= y_predict[13] / world_landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y
                landmarks.landmark[mp_pose.PoseLandmark.LEFT_WRIST.value].z *= y_predict[14] / world_landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].z

                landmarks.landmark[mp_pose.PoseLandmark.RIGHT_WRIST.value].x *= y_predict[15] / world_landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x
                landmarks.landmark[mp_pose.PoseLandmark.RIGHT_WRIST.value].y *= y_predict[16] / world_landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y
                landmarks.landmark[mp_pose.PoseLandmark.RIGHT_WRIST.value].z *= y_predict[17] / world_landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].z

                landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP.value].x *= y_predict[18] / world_landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x
                landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP.value].y *= y_predict[19] / world_landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y
                landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP.value].z *= y_predict[20] / world_landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].z

                landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP.value].x *= y_predict[21] / world_landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x
                landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP.value].y *= y_predict[22] / world_landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y
                landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP.value].z *= y_predict[23] / world_landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].z

                # left_shoulder_angle_dif = (left_shoulder_joint_angle - y_predict[24]) * 180

                cv2.putText(image, 'LEFT_SHOULDER',
                            tuple(np.multiply([landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y], [1920, 1080]).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3, cv2.LINE_AA
                            )
                cv2.putText(image, 'RIGHT_SHOULDER',
                            tuple(np.multiply([landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y], [1920, 1080]).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3, cv2.LINE_AA
                            )
                cv2.putText(image, 'LEFT_ELBOW',
                            tuple(np.multiply([landmarks.landmark[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, landmarks.landmark[mp_pose.PoseLandmark.LEFT_ELBOW.value].y], [1920, 1080]).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3, cv2.LINE_AA
                            )
                cv2.putText(image, 'RIGHT_ELBOW',
                            tuple(np.multiply([landmarks.landmark[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x, landmarks.landmark[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y], [1920, 1080]).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3, cv2.LINE_AA
                            )
                cv2.putText(image, 'LEFT_HIP',
                            tuple(np.multiply([landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP.value].x, landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP.value].y], [1920, 1080]).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3, cv2.LINE_AA
                            )
                cv2.putText(image, 'RIGHT_HIP',
                            tuple(np.multiply([landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP.value].x, landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP.value].y], [1920, 1080]).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3, cv2.LINE_AA
                            )
                cv2.putText(image, 'LEFT_WRIST',
                            tuple(np.multiply([landmarks.landmark[mp_pose.PoseLandmark.LEFT_WRIST.value].x, landmarks.landmark[mp_pose.PoseLandmark.LEFT_WRIST.value].y], [1920, 1080]).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3, cv2.LINE_AA
                            )
                cv2.putText(image, 'RIGHT_WRIST',
                            tuple(np.multiply([landmarks.landmark[mp_pose.PoseLandmark.RIGHT_WRIST.value].x, landmarks.landmark[mp_pose.PoseLandmark.RIGHT_WRIST.value].y], [1920, 1080]).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3, cv2.LINE_AA
                )

                mp_drawing.draw_landmarks(image, landmarks, mp_pose.POSE_CONNECTIONS,
                                mp_drawing.DrawingSpec(color=RED_COLOR, thickness=2, circle_radius=10),
                                mp_drawing.DrawingSpec(color=GREEN_COLOR, thickness=2, circle_radius=2)
                                )

            # Visualize angle
            # if left_shoulder_angle_dif:
            #     cv2.putText(image, f'Left shoulder angle dif: {left_shoulder_angle_dif}, {"close it." if left_shoulder_angle_dif < 0 else "open it."}',
            #                 tuple(np.multiply([0.1, 1.3], [1920, 1080]).astype(int)),
            #                 cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3, cv2.LINE_AA
            #                 )

        except Exception as error:
            print(error)


        # Render detections
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
                                mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
                                )

        cv2.imshow('Mediapipe Feed', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)
# else:
#     st.write("Enable webcam to start analyzing your video")
