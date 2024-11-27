import math
import cv2
import mediapipe as mp
import streamlit as st
import numpy as np
from mediapipe.framework.formats.landmark_pb2 import Landmark, LandmarkList
from tensorflow.keras.models import load_model

# Function to calculate the distances
def calculate_distance(point1, point2):
    """
    Calculate the Euclidean distance between two 3D points.

    Args:
        point1 (list or tuple): Coordinates of the first point (x, y, z).
        point2 (list or tuple): Coordinates of the second point (x, y, z).

    Returns:
        float: The Euclidean distance between point1 and point2.
    """
    return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2 + (point1[2] - point2[2])**2)

# Function to check if all landmarks are visible
def are_all_landmarks_visible(world_landmarks, landmark_idx, visibility_threshold):
    """
    Check if all specified landmarks are visible above a given visibility threshold.

    Args:
        world_landmarks (list): List of landmarks from the pose estimation.
        landmark_idx (list): Indices of landmarks to check.
        visibility_threshold (float): The threshold for visibility (0 to 1).

    Returns:
        bool: True if all specified landmarks are visible, False otherwise.
    """
    for idx in landmark_idx:
        if world_landmarks[idx].visibility < visibility_threshold:
            return False
    return True

# Function to get frame data for the given landmarks
def get_frame_data(world_landmarks, landmark_idx):
    """
    Extract the 3D coordinates (x, y, z) of the specified landmarks.

    Args:
        world_landmarks (list): List of landmarks from the pose estimation.
        landmark_idx (list): Indices of landmarks to extract.

    Returns:
        list: A list of 3D coordinates for the specified landmarks.
    """
    frame_data = []
    for idx in landmark_idx:
        landmark = world_landmarks[idx]
        frame_data.extend([landmark.x, landmark.y, landmark.z])
    return frame_data

# Function to calculate the prediction error
def calculate_errors(world_landmarks, predicted_frame, landmark_idx):
    """
    Calculate the error between the actual and predicted coordinates for specified landmarks.

    Args:
        world_landmarks (list): List of actual landmarks from the pose estimation.
        predicted_frame (list): Predicted coordinates for the landmarks.
        landmark_idx (list): Indices of landmarks to calculate errors for.

    Returns:
        tuple: A tuple containing a list of errors and a list of indices with significant errors.
    """
    errors = []
    error_indices = []
    for i, idx in enumerate(landmark_idx):
        actual_coords = [world_landmarks[idx].x, world_landmarks[idx].y, world_landmarks[idx].z]
        predicted_coords = predicted_frame[i*3:(i+1)*3]

        if len(predicted_coords) == 3:
            distance = calculate_distance(actual_coords, predicted_coords)
            errors.append(distance)

            if distance > error_threshold:
                error_indices.append(idx)
    return errors, error_indices

# Function to display performance and error feedback on the frame
def display_feedback(frame, errors):
    """
    Display feedback on the frame based on the calculated errors.

    Args:
        frame (ndarray): The current video frame.
        errors (list): List of errors calculated for the landmarks.
    """
    mae = np.mean(errors) if errors else 0
    k = 5
    performance_score = 100 * math.exp(-k * mae)

    if all(err <= error_threshold for err in errors):
        feedback_text = "Correct Form"
    else:
        feedback_text = "Incorrect Form"
    performance_text = f"Performance Score: {int(performance_score)}%"

    cv2.putText(frame, feedback_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, performance_text, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

# Function to draw landmarks on the frame
def draw_landmarks(frame, results, error_indices=[]):
    """
    Draw landmarks and connections on the video frame with appropriate styles for correct and incorrect landmarks.

    Args:
        frame (ndarray): The current video frame.
        results (object): The pose estimation results containing landmarks.
        error_indices (list, optional): List of landmark indices with significant errors. Defaults to an empty list.
    """
    # Prepare a list for the landmarks
    filtered_landmarks = []

    # Only include specified landmarks
    for idx in landmark_idx:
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
    default_landmark_spec = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=1)
    correct_landmark_spec = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=1)
    incorrect_landmark_spec = mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=1)

    # Create a custom dictionary for connection styles
    connection_styles = {}
    for connection in connections_idx:
        connection_styles[connection] = correct_landmark_spec
        for idx in error_indices:
            if index_mapping[idx] in connection:
                connection_styles[connection] = incorrect_landmark_spec

    # Draw only selected landmarks with appropriate colors
    mp_drawing.draw_landmarks(
        frame,
        landmark_list,  # the standard unfiltered list is -> results.pose_landmarks,
        connections=connections_idx,  # Draw only connections specific to the landmarks
        landmark_drawing_spec=default_landmark_spec,  # Default color, customized below per landmark
        connection_drawing_spec=connection_styles
    )

# Set up the Streamlit app interface
st.title('Tr_AI_ner')
st.header("Start to check your training!")

video_input = st.checkbox("Start online assistance", value=True)

if video_input:
    stframe = st.empty()

    # Load Model
    model = load_model("raw_data/model/model_world_barbel_bicps_curls.keras")

    SEQUENCE_LENGTH = 10
    current_sequence = []
    error_indices = []
    error_threshold = 0.10
    visibility_threshold = 0.5  # Set visibility threshold for landmarks
    landmark_idx = [11, 12, 13, 14, 15, 16]
    connections_idx = [(0, 2), (2, 4), (1, 3), (3, 5)]

    # Create a dictionary to map from landmark index to new index
    new_index_list = list(range(len(landmark_idx)))
    index_mapping = {landmark_idx[i]: new_index_list[i] for i in range(len(landmark_idx))}

    # Initialize MediaPipe Pose solution
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False,
                        model_complexity=1,
                        smooth_landmarks=True,
                        enable_segmentation=False,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5)

    # Initialize Mediapipe drawing utilities
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        if results.pose_world_landmarks:
            world_landmarks = results.pose_world_landmarks.landmark

            if are_all_landmarks_visible(world_landmarks, landmark_idx, visibility_threshold):
                frame_data = get_frame_data(world_landmarks, landmark_idx)
                current_sequence.append(frame_data)

                if len(current_sequence) == SEQUENCE_LENGTH:
                    sequence_array = np.expand_dims(np.array(current_sequence), axis=0)
                    model_prediction = model.predict(sequence_array, verbose=0)
                    predicted_frame = model_prediction[0]
                    current_sequence.pop(0)

                    errors, error_indices = calculate_errors(world_landmarks, predicted_frame, landmark_idx)
                    display_feedback(frame, errors)
            else:
                cv2.putText(frame, "Adjust Position, joints not visible", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        if results.pose_landmarks:
            draw_landmarks(frame, results, error_indices)

        # Convert frame to RGB for displaying with Streamlit
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Display the frame in the Streamlit app
        stframe.image(frame, channels='RGB', use_container_width=True)

    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)

else:
    st.write("Enable webcam to start analyzing your video")
