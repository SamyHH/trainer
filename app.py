import math
import cv2
import mediapipe as mp
import streamlit as st
import numpy as np
from mediapipe.framework.formats.landmark_pb2 import Landmark, LandmarkList
from tensorflow.keras.models import load_model

class RepetitionCounter:
    def __init__(self, landmark_idx, direction_axis='y', threshold=0.1, min_threshold=None, max_threshold=None):
        """
        A class to count repetitions based on movement along a specific axis.

        Args:
            landmark_idx (int): The index of the landmark to track.
            direction_axis (str): The axis along which to track movement ('x', 'y', 'z').
            threshold (float): The threshold value to determine significant movement.
            min_threshold (float): The lower threshold for determining the movement bottom.
            max_threshold (float): The upper threshold for determining the movement top.
        """
        self.landmark_idx = landmark_idx
        if min_threshold == None and max_threshold == None:
            self.min_threshold = threshold
            self.max_threshold = threshold
        else:
            self.min_threshold = min_threshold
            self.max_threshold = max_threshold
        self.direction_axis = direction_axis
        self.previous_state = None
        self.counter = 0

    def update(self, landmarks):
        """
        Update counter based on the movement of the given landmark.

        Args:
            landmarks (list): A list of landmark coordinates from the pose.
        """
        if not landmarks or self.landmark_idx >= len(landmarks):
            return

        # Get the coordinate value along the specified axis
        if self.direction_axis == 'y':
            current_value = landmarks[self.landmark_idx].y
        elif self.direction_axis == 'x':
            current_value = landmarks[self.landmark_idx].x
        elif self.direction_axis == 'z':
            current_value = landmarks[self.landmark_idx].z
        else:
            return

        # Track state (e.g., 'up' or 'down') based on y-movement and threshold
        if current_value < self.max_threshold:  # Going down
            if self.previous_state != 'down':
                self.previous_state = 'down'
        elif current_value > self.min_threshold:  # Going up
            if self.previous_state == 'down':
                self.previous_state = 'up'
                self.counter += 1  # Increment repetition count when standing back up

    def get_count(self):
        """
        Get the current count of repetitions.

        Returns:
            int: The number of complete repetitions detected.
        """
        return self.counter


def calculate_distance(point1, point2):
    """
    Calculate the Euclidean distance between two 3D points.

    Args:
        point1 (list or tuple): Coordinates of the first point (x, y, z).
        point2 (list or tuple): Coordinates of the second point (x, y, z).

    Returns:
        float: The Euclidean distance between point1 and point2, computed as the square root of the sum of squared differences along each dimension.
    """
    return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2 + (point1[2] - point2[2])**2)


def are_all_landmarks_visible(world_landmarks, landmark_idx, visibility_threshold):
    """
    Determine if all specified landmarks are visible above a given visibility threshold.

    Args:
        world_landmarks (list): List of landmarks from the pose estimation, each containing visibility data.
        landmark_idx (list): Indices of landmarks to check for visibility.
        visibility_threshold (float): The minimum visibility value for a landmark to be considered visible (0 to 1).

    Returns:
        bool: True if all specified landmarks meet or exceed the visibility threshold, False otherwise.
    """
    for idx in landmark_idx:
        if world_landmarks[idx].visibility < visibility_threshold:
            return False
    return True


def get_frame_data(world_landmarks, landmark_idx):
    """
    Extract the 3D coordinates (x, y, z) of the specified landmarks into a flat list.

    Args:
        world_landmarks (list): List of landmarks from the pose estimation.
        landmark_idx (list): Indices of landmarks to extract coordinates from.

    Returns:
        list: A flat list of 3D coordinates for the specified landmarks in the order provided.
    """
    frame_data = []
    for idx in landmark_idx:
        landmark = world_landmarks[idx]
        frame_data.extend([landmark.x, landmark.y, landmark.z])
    return frame_data


def calculate_errors(world_landmarks, predicted_frame, landmark_idx, error_threshold):
    """
    Compute the errors between actual and predicted coordinates for specified landmarks and identify significant errors.

    Args:
        world_landmarks (list): List of actual landmarks from the pose estimation, containing 3D coordinates.
        predicted_frame (list): Predicted 3D coordinates for the landmarks, organized sequentially.
        landmark_idx (list): Indices of landmarks to compare.
        error_threshold (float): The threshold for significant errors. Errors above this value are flagged.

    Returns:
        tuple: A tuple containing:
            - list: Errors for each landmark as Euclidean distances.
            - list: Indices of landmarks where errors exceed the threshold.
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


def display_feedback(frame, errors, error_threshold, counter):
    """
    Render feedback on a video frame based on the calculated errors and performance metrics.

    Args:
        frame (ndarray): The current video frame.
        errors (list): List of error values for the landmarks.
        error_threshold (float): The maximum permissible error for landmarks to be considered correct.
        counter: Repitition Counter

    Feedback displayed includes:
        - "Correct Form" if all errors are below the threshold, otherwise "Incorrect Form".
        - A performance score based on the mean absolute error (MAE).
    """
    mae = np.mean(errors) if errors else 0
    k = 5
    performance_score = 100 * math.exp(-k * mae)

    if all(err <= error_threshold for err in errors):
        feedback_text = "Correct Form"
    else:
        feedback_text = "Incorrect Form"
    performance_text = f"Score: {int(performance_score)}%"

    #cv2.putText(frame, feedback_text, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, performance_text, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Counter
    height, width, _ = frame.shape  # Get dimensions of the image

    # Define the rectangle's top-right position
    top_right_x = width - 150  # Adjust width to place the rectangle in the top-right corner
    top_right_y = 0  # Y-coordinate remains at the top

    # Draw the rectangle in the top-right corner
    cv2.rectangle(frame, (top_right_x, top_right_y), (width, 73), (245, 117, 16), -1)

    # Rep data
    cv2.putText(frame, 'REPS', (top_right_x,top_right_y+20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
    cv2.putText(frame, str(counter),
                (top_right_x,top_right_y + 70),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 2, cv2.LINE_AA)

def draw_landmarks(frame, results, landmark_idx, connections_idx, index_mapping, error_indices=[]):
    """
    Draw selected landmarks and their connections on the video frame with error-specific styles.

    Args:
        frame (ndarray): The video frame to annotate.
        results (object): Pose estimation results containing landmarks.
        landmark_idx (list): Indices of landmarks to be displayed.
        connections_idx (list of tuple): Connections between the specified landmarks.
        index_mapping (dict): Mapping from original indices to re-indexed indices.
        error_indices (list, optional): Indices of landmarks with significant errors. Defaults to an empty list.

    Styles for landmarks and connections vary based on whether the landmarks have significant errors.
    """
    # Initialize Mediapipe drawing utilities
    mp_drawing = mp.solutions.drawing_utils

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
        landmark_drawing_spec=default_landmark_spec,  # Default color, customized per landmark
        connection_drawing_spec=connection_styles
    )


def get_reindexed_connections(landmark_idx):
    """
    Generate a list of re-indexed connections for a subset of landmarks based on MediaPipe's POSE_CONNECTIONS.

    Args:
        landmark_idx (list): Indices of landmarks to filter and re-index connections.

    Returns:
        list: Re-indexed connections as tuples (start, end) where indices match the input subset.
    """
    mp_pose = mp.solutions.pose
    POSE_CONNECTIONS = list(mp_pose.POSE_CONNECTIONS)

    # Create a mapping from the original indices to new indices (re-indexing)
    new_index_mapping = {landmark_idx[i]: i for i in range(len(landmark_idx))}

    # Filter connections that only involve landmarks in the given indices
    filtered_connections = [
        (new_index_mapping[start], new_index_mapping[end])
        for (start, end) in POSE_CONNECTIONS
        if start in landmark_idx and end in landmark_idx
    ]

    return filtered_connections

def get_exercise_data(exercise_id):
    """
    Retrieve exercise-specific configuration, including landmarks, connections, and associated ML models.

    Args:
        exercise_id (int): Identifier for the exercise to retrieve data for.

    Returns:
        dict: A dictionary containing:
            - 'Name': The exercise name.
            - 'Landmarks': Landmark indices required for the exercise.
            - 'Connections': Re-indexed connections between landmarks.
            - 'Model': Loaded Keras model for the exercise, or None if loading fails.
            - 'ModelID': Unique identifier for the model.
            - 'IndexMapping': Mapping of original landmark indices to new indices.

    Notes:
        - The function attempts to load the Keras model associated with the exercise. If the model file is not found
          or there is an error in loading, the 'Model' key in the returned dictionary will be set to None.
        - The 'Connections' key contains a list of tuples representing the reindexed connections between landmarks,
          where the reindexing starts from 0 based on the given landmark indices.

    Raises:
        This function does not explicitly raise exceptions but will print error messages if the model cannot be loaded.
    """
    exercise_list = {
        1: {
            'Name': 'Barbell Biceps Curl',
            'Landmarks': [11, 12, 13, 14, 15, 16, 23, 24],
            'ModelID': "barbell_biceps_curl",
            'Min_Threshold': -0.15,
            'Max_Threshold': -0.3
        },
        2: {
            'Name': 'Squats',
            'Landmarks': [11, 12, 23, 24, 25, 26, 27, 28],
            'ModelID': "squats",
            'Min_Threshold': 0.6,
            'Max_Threshold': 0.6
        },
        3: {
            'Name': 'Deadlift',
            'Landmarks': [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28],
            'ModelID': "deadlift",
            'Min_Threshold': 0.6,
            'Max_Threshold': 0.6
        }
    }

    exercise_data = exercise_list.get(exercise_id)

    if exercise_data:
        # Get Connections
        exercise_data['Connections'] = get_reindexed_connections(exercise_data['Landmarks'])

         # Create a dictionary to map from landmark index to new index
        new_index_list = list(range(len(exercise_data['Landmarks'])))
        exercise_data['IndexMapping'] = {exercise_data['Landmarks'][i]: new_index_list[i] for i in range(len(exercise_data['Landmarks']))}

        # Load the model only when this function is called
        model_path = f"notebooks/notebooks_Salim/model/model_world_{exercise_data['ModelID']}.keras"
        try:
            model = load_model(model_path)
            exercise_data['Model'] = model
        except Exception as e:
            print(f"Error loading model from {model_path}: {e}")
            exercise_data['Model'] = None

    return exercise_data

def create_predicted_landmarks(landmarks, world_landmarks, y_predict, landmark_indices):
    """
    Create a new set of landmarks using the predicted coordinates.

    Args:
        landmarks (LandmarkList): the original landmarks.
        world_landmarks (LandmarkList): The original world landmarks.
        y_predict (array): The predicted coordinates from the model.
        landmark_indices (list): A list of the landmark indices to update.

    Returns:
        LandmarkList: A new set of landmarks with the predicted positions.
    """
    # Create a new LandmarkList object for the predicted landmarks
    predicted_landmarks = LandmarkList()

    # Loop through the given landmark indices and create new landmarks
    for i, idx in enumerate(landmark_indices):
        # Extract corresponding predicted coordinates
        predicted_coords = y_predict[i * 3: (i + 1) * 3]
        actual_coords = [landmarks[idx].x, landmarks[idx].y, landmarks[idx].z]
        world_coords = [world_landmarks[idx].x, world_landmarks[idx].y, world_landmarks[idx].z]

        # Create a new Landmark object for the predicted pose
        predicted_landmark = Landmark()

        # Calculate the direction vector from world to predicted coordinates
        direction_vector = predicted_coords - world_coords

        # Scale this vector to be added to actual_coords, optionally apply a scaling factor
        predicted_landmark_coords = actual_coords + direction_vector

        # Set the predicted values for each coordinate
        predicted_landmark.x = predicted_landmark_coords[0]
        predicted_landmark.y = predicted_landmark_coords[1]
        predicted_landmark.z = predicted_landmark_coords[2]

        # # Set the predicted values for each coordinate (handle division by zero)
        # predicted_landmark.x = actual_coords[0] * (predicted_coords[0] / world_coords[0]) if world_coords[0] != 0 else 0
        # predicted_landmark.y = actual_coords[1] * (predicted_coords[1] / world_coords[1]) if world_coords[1] != 0 else 0
        # predicted_landmark.z = actual_coords[2] * (predicted_coords[2] / world_coords[2]) if world_coords[2] != 0 else 0

        # Append the new predicted landmark to the predicted_landmarks list
        predicted_landmarks.landmark.append(predicted_landmark)

    return predicted_landmarks


def draw_predicted_landmarks(frame, results, y_predict, landmark_indices, connections_idx):
    """
    Generate and draw predicted landmarks on the video frame.

    Args:
        frame (ndarray): The video frame to annotate.
        results (object): Pose estimation results containing landmarks.
        y_predict (array): The predicted coordinates from the model.
        landmark_indices (list): Indices of landmarks to update.
        connections_idx (list): Connections between the specified landmarks.

    The function first creates a new set of predicted landmarks using the predicted model outputs,
    and then draws them on the given frame using MediaPipe utilities.
    """

    # Get Landmarks and World Landmarks
    landmarks = results.pose_landmarks.landmark
    world_landmarks = results.pose_world_landmarks.landmark

    # Initialize Mediapipe drawing utilities
    mp_drawing = mp.solutions.drawing_utils

    # Create the predicted landmarks using the provided function
    predicted_landmarks = create_predicted_landmarks(landmarks, world_landmarks, y_predict, landmark_indices)

    # Define drawing specs for predicted landmarks
    predicted_landmark_spec = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=1, circle_radius=2)
    predicted_connection_spec = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=1)

    # Draw the predicted landmarks on the frame
    mp_drawing.draw_landmarks(
        frame,
        predicted_landmarks,  # The newly created predicted landmarks list
        connections_idx,      # Draw only connections specific to the landmarks
        landmark_drawing_spec=predicted_landmark_spec,  # Drawing specs for landmarks
        connection_drawing_spec=predicted_connection_spec  # Drawing specs for connections
    )


def start_exercise(idx=1):
    """
    Starts an interactive exercise session using a webcam and provides real-time feedback on pose accuracy.

    Parameters:
    -----------
    idx : int, optional
        Identifier for the exercise to be performed. The ID is used to fetch
        exercise-specific data including landmarks, connections, a predictive model,
        and index mappings. Defaults to 1.

    Description:
    ------------
    This function utilizes the MediaPipe Pose library to analyze body pose landmarks
    in real-time through a webcam feed. The user's movements are compared against
    a pre-trained predictive model, and feedback is provided for improvement. The
    process involves the following steps:

    1. Fetch exercise-specific data using the given `idx`.
    2. Initialize the MediaPipe Pose model for pose estimation.
    3. Capture video frames from the webcam.
    4. For each frame:
       - Process the frame to detect pose landmarks.
       - Check if all required landmarks are sufficiently visible.
       - Track the sequence of poses and predict the expected frame using the model.
       - Compare detected landmarks with predicted landmarks to calculate errors.
       - Display visual feedback for pose adjustments or errors on the video feed.
    5. Draw pose landmarks and connections on the video frame for visualization.
    6. Exit the loop and release resources when the user presses 'q'.

    Constants:
    ----------
    SEQUENCE_LENGTH : int
        Number of consecutive frames to analyze for predicting the user's movement.
    ERROR_THRESHOLD : float
        Threshold value for acceptable errors in landmark positions.
    VISIBILITY_THRESHOLD : float
        Minimum visibility score for a landmark to be considered visible.

    Dependencies:
    -------------
    - OpenCV (`cv2`) for video capture and visualization.
    - MediaPipe (`mp.solutions.pose`) for pose landmark detection.
    - Numpy (`np`) for handling sequences of landmarks.
    - A pre-trained predictive model for evaluating pose sequences.

    Notes:
    ------
    - Ensure a functioning webcam is connected to the system.
    - The predictive model and exercise data must be pre-loaded and configured.

    To Exit:
    -------
    Press 'q' during the session to terminate the video capture and close the application.

    """
    # Constants
    SEQUENCE_LENGTH = 10
    ERROR_THRESHOLD = 0.10
    VISIBILITY_THRESHOLD = 0.5
    DRAW_PREDICTED_LM = True

    # Variables
    current_sequence = []
    error_indices = []

    # Get Exercise Data for given ID
    exercise_data = get_exercise_data(idx)
    landmark_idx = exercise_data['Landmarks']
    connections_idx = exercise_data['Connections']
    model = exercise_data['Model']
    index_mapping = exercise_data['IndexMapping']

    # Create Repition Counter
    rep_counter = RepetitionCounter(
        landmark_idx=15,
        min_threshold=exercise_data['Min_Threshold'],
        max_threshold=exercise_data['Max_Threshold'],
        direction_axis='y')

    # Initialize MediaPipe Pose solution
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False,
                        model_complexity=1,
                        smooth_landmarks=True,
                        enable_segmentation=False,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(0)

    while cap.isOpened():

        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # Flip around the vertical axis
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        # Display Exercise Name
        cv2.putText(frame, f"{exercise_data['Name']}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        if results.pose_world_landmarks:
            world_landmarks = results.pose_world_landmarks.landmark

            if are_all_landmarks_visible(world_landmarks, landmark_idx, VISIBILITY_THRESHOLD):
                frame_data = get_frame_data(world_landmarks, landmark_idx)
                current_sequence.append(frame_data)

                if len(current_sequence) == SEQUENCE_LENGTH:
                    sequence_array = np.expand_dims(np.array(current_sequence), axis=0)
                    predicted_frame = model.predict(sequence_array, verbose=0)[0]
                    current_sequence.pop(0)
                    # Update Counter
                    rep_counter.update(world_landmarks)
                    # Calculate Error
                    errors, error_indices = calculate_errors(world_landmarks, predicted_frame, landmark_idx, ERROR_THRESHOLD)
                    # Show Feedback to the User
                    display_feedback(frame, errors, error_threshold=ERROR_THRESHOLD, counter=rep_counter.get_count())
                    # Draw predicted Landmarks
                    if DRAW_PREDICTED_LM:
                        draw_predicted_landmarks(frame, results, predicted_frame, landmark_idx, connections_idx)
            else:
                cv2.putText(frame, "Adjust Position, joints not visible", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        if results.pose_landmarks:
            draw_landmarks(frame, results, landmark_idx, connections_idx, index_mapping, error_indices)

        # Convert frame to RGB for displaying with Streamlit
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Display the frame in the Streamlit app
        stframe.image(frame, channels='RGB', use_container_width=True)


# Streamlit App Implementation
st.title("Tr_AI_ner")
st.header("Start to check your training!")

# Radio buttons for exercise selection
exercise_options = [
    "Barbell Biceps Curls",
    "Squats",
    "Deadlift"
    ]
exercise_selection = st.radio("Choose your exercise", exercise_options)

# Map exercise names to their respective IDs
exercise_mapping = {
    "Barbell Biceps Curls": 1,
    "Squats": 2,
    "Deadlift": 3
}

# Add a button to start or stop the exercise
if 'exercise_started' not in st.session_state:
    st.session_state.exercise_started = False

start_button = st.button('Start/Stop Exercise')

if start_button:
    st.session_state.exercise_started = not st.session_state.exercise_started

if st.session_state.exercise_started:
    # Get the selected exercise ID
    selected_exercise_id = exercise_mapping[exercise_selection]

    # Create an empty space in Streamlit to display the video frames
    stframe = st.empty()

    # Start the selected exercise
    start_exercise(selected_exercise_id)
else:
    st.write("Press the button to start or stop the exercise.")
