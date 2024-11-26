import cv2
import mediapipe as mp
import streamlit as st
import numpy as np
from mediapipe.framework.formats.landmark_pb2 import Landmark, LandmarkList
from tensorflow.keras.models import load_model
import math

def calculate_distance(point1, point2):
    # Calculate Euclidean distance between two points
    return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2 + (point1[2] - point2[2])**2)

# Initialize MediaPipe hands module
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

# Set up the Streamlit app interface
st.title('Tr_AI_ner')
st.header("Start to check your training!")

video_input = st.checkbox("Start online assistance", value=True)

if video_input:
    stframe = st.empty()

    # Load Model
    model = load_model("raw_data/model/model_world.keras")

    SEQUENCE_LENGTH = 10
    current_sequence = []
    error_threshold = 0.10

    # Initialize MediaPipe Pose solution
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False,            # False for video streaming
                        model_complexity=1,                 # Model complexity (higher means more accurate but slower)
                        smooth_landmarks=True,              # Smooth landmarks for video
                        enable_segmentation=False,          # Optional: Enable segmentation if needed
                        min_detection_confidence=0.5,       # Minimum confidence for detection
                        min_tracking_confidence=0.5)        # Minimum confidence for tracking keypoints

    # Initialize Mediapipe drawing utilities
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    # Continue capturing frames as in the previous examples
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        error_indices = []  # Initialize error_indices here to avoid KeyError

        if results.pose_world_landmarks:
            # Use world landmarks for distance calculations
            world_landmarks = results.pose_world_landmarks.landmark
            frame_data = []

            # Only include specified landmarks: 11, 12, 13, 14, 15, 16
            for idx in [11, 12, 13, 14, 15, 16]:
                landmark = world_landmarks[idx]
                frame_data.extend([landmark.x, landmark.y, landmark.z])

            current_sequence.append(frame_data)

            if len(current_sequence) == SEQUENCE_LENGTH:
                # Convert current_sequence to a NumPy array and add a batch dimension
                sequence_array = np.expand_dims(np.array(current_sequence), axis=0)

                # Predict the next frame using the model
                predicted_frame = model.predict(sequence_array, verbose=0)[0]

                # Remove the oldest frame from the sequence to maintain the sequence length
                current_sequence.pop(0)

                # Initialize errors list to store distances for each keypoint
                errors = []

                # Calculate errors for specified landmarks only
                for i, idx in enumerate([11, 12, 13, 14, 15, 16]):
                    actual_coords = [world_landmarks[idx].x, world_landmarks[idx].y, world_landmarks[idx].z]
                    predicted_coords = predicted_frame[i*3:(i+1)*3]

                    # Ensure that predicted_coords is not empty or invalid
                    if len(predicted_coords) == 3:
                        distance = calculate_distance(actual_coords, predicted_coords)
                        errors.append(distance)

                        # Mark landmarks with significant error
                        if distance > error_threshold:
                            error_indices.append(idx)

                # Text feedback
                feedback_text = "Correct Form" if all(err <= error_threshold for err in errors) else "Incorrect Form"
                cv2.putText(frame, feedback_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Render detections with image-relative pose landmarks
        if results.pose_landmarks:

            # Prepare a list for the landmarks
            filtered_landmarks = []

            # Only include specified landmarks: 11, 12, 13, 14, 15, 16
            for idx in [11, 12, 13, 14, 15, 16]:
                landmark = results.pose_landmarks.landmark[idx]

                # Create a Landmark object and append it to the list
                landmark_object = Landmark(
                    x=landmark.x,
                    y=landmark.y,
                    z=landmark.z
                )
                filtered_landmarks.append(landmark_object)

            # Create Landmark List
            landmark_list = LandmarkList(landmark=filtered_landmarks)

            # Define drawing specs for correct and incorrect landmarks
            correct_landmark_spec = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
            incorrect_landmark_spec = mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)

            # Draw only selected landmarks with appropriate colors
            mp_drawing.draw_landmarks(
                frame,
                landmark_list,
                connections=[(0, 2), (2, 4), (1, 3), (3, 5)],  # Draw only connections for the upper body
                landmark_drawing_spec=correct_landmark_spec,  # Default color, customized below per landmark
                connection_drawing_spec=mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
            )

        # Convert frame to RGB for displaying with Streamlit
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Display the frame in the Streamlit app
        stframe.image(frame, channels='RGB', use_container_width=True)

    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)

else:
    st.write("Enable webcam to start analyzing your video")
