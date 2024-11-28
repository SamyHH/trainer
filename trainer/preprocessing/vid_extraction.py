import mediapipe as mp
import os
import csv
import cv2
import re
import numpy as np
import pandas as pd

landmark_names = {0: "nose",
1: "left_eye_inner",
2: "left_eye",
3: "left_eye_outer",
4: "right_eye_inner",
5: "right_eye",
6: "right_eye_outer",
7: "left_ear",
8: "right_ear",
9: "mouth_left",
10: "mouth_right",
11: "left_shoulder",
12: "right_shoulder",
13: "left_elbow",
14: "right_elbow",
15: "left_wrist",
16: "right_wrist",
17: "left_pinky",
18: "right_pinky",
19: "left_index",
20: "right_index",
21: "left_thumb",
22: "right_thumb",
23: "left_hip",
24: "right_hip",
25: "left_knee",
26: "right_knee",
27: "left_ankle",
28: "right_ankle",
29: "left_heel",
30: "right_heel",
31: "left_foot_index",
32: "right_foot_index"}

def fetch_landmarks_csv(video_base_path: str, world_landmarks=False):

    ''' Goes through a folder of prescaled videos and fetches all the landmarks
    frame by frame. Returns a CSV of the information.
    Please note that existing landmarks files will be overwritten.
    Currently accepted formats: '.mp4', '.avi', '.mov', '.mkv' '''
    # Initialize MediaPipe Pose solution
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False,
                        model_complexity=1,
                        smooth_landmarks=True,
                        enable_segmentation=False,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5)

    # List of paths containing video files
    list_of_paths = os.listdir(video_base_path)

    # Output CSV file
    output_csv = "world_landmarks_data.csv" if world_landmarks else "landmarks_data.csv"

    # Open the CSV file for writing
    with open(output_csv, mode='w', newline='') as csv_file:
        # Create a CSV writer object
        csv_writer = csv.writer(csv_file)

        # Write the header row
        headers = ["exercise", "video_name", "frame_number"]
        for i in range(33):  # Assuming 33 landmarks from MediaPipe Pose
            headers.extend([f"landmark_{i}_x", f"landmark_{i}_y", f"landmark_{i}_z"])
        csv_writer.writerow(headers)
        print(f"Heade made")

        # Iterate through all paths
        for path in list_of_paths:
            exercise_name = os.path.basename(path)  # Get the folder name as the exercise name
            print(f"Starting folder {exercise_name}")
            # Iterate through all files in the current path
            path = os.path.join(video_base_path,path)
            for video_name in os.listdir(path):
                print(f"Extracting Landmarks for video {video_name}")
                video_path = os.path.join(path, video_name)

                # Ensure the file is a video by checking the extension
                if not video_name.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    continue

                # Open the video file using OpenCV
                cap = cv2.VideoCapture(video_path)
                frame_number = 0

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break

                    # Convert the frame to RGB for MediaPipe processing
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = pose.process(frame_rgb)

                    # If landmarks are detected, save them to the CSV
                    # Extract x, y, z for each landmark and add to the row
                    # Write the row to the CSV file
                    if world_landmarks and results.pose_world_landmarks:
                        landmarks = results.pose_world_landmarks.landmark
                        row = [exercise_name, video_name, frame_number]
                        for landmark in landmarks:
                            row.extend([landmark.x, landmark.y, landmark.z])
                        csv_writer.writerow(row)

                    elif results.pose_landmarks:
                        landmarks = results.pose_landmarks.landmark
                        row = [exercise_name, video_name, frame_number]
                        for landmark in landmarks:
                            row.extend([landmark.x, landmark.y, landmark.z])
                        csv_writer.writerow(row)

                    frame_number += 1

                # Release the video capture object for the current video
                cap.release()

    # Close the CSV file
    print(f"Landmark data extraction completed. Data saved in {output_csv}")

def fetch_landmarks_df(video_base_path: str, world_landmarks=False):
    pass

def rename_columns(col_name):
    '''for internal use only'''
    match = re.match(r"landmark_(\d+)", col_name)
    if match:
        key = int(match.group(1))  # Extract the landmark number
        if key in landmark_names:
            return col_name.replace(f"landmark_{key}", landmark_names[key])
    return col_name  # Return unchanged if no match

def rename_df(df):
    '''Changes the column names from indexes to the actual feature names'''
    df.columns = [rename_columns(col) for col in df.columns]
    return df

def add_3d_columns(df):
    '''internal use'''
    # Get a list of all column names
    cols = list(df.columns)

    # Iterate over unique prefixes for _x, _y, _z groups
    for prefix in set(col.rsplit('_', 1)[0] for col in cols if col.endswith('_x')):
        # Check if _x, _y, _z columns exist
        x_col = f"{prefix}_x"
        y_col = f"{prefix}_y"
        z_col = f"{prefix}_z"

        if x_col in df.columns and y_col in df.columns and z_col in df.columns:
            # Create a new 3D column
            df.loc[:, f"{prefix}_3D"] = df.apply(lambda row: np.array([row[x_col], row[y_col], row[z_col]]), axis=1)

    return df

def calculate_3d_angle(point1, point2, point3=None):
    """Internal use dont use"""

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

def create_3d_angles_df(df, joints):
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
    # Identify columns ending with "_3D"
    #features_3d = [col for col in df.columns if col.endswith('_3D')]
    df = add_3d_columns(df)

    # Ask the user for pairs of features
    triplets = []
    for joint in joints:
        feature1 = joint[0]
        feature2 = joint[1]
        feature3 = joint[2]
        # Map the integer inputs to landmark names and add "_3D"
        feature1 = f"{landmark_names[int(feature1)]}_3D"
        feature2 = f"{landmark_names[int(feature2)]}_3D"
        feature3 = f"{landmark_names[int(feature3)]}_3D"

        triplets.append((feature1, feature2, feature3))

    # Create a new DataFrame for the vector data
    angle_data = {}
    for feature1, feature2, feature3 in triplets:
        col_name = f"{feature1.replace('_3D', '')}_joint_angle"
        angle_data[col_name] = df.apply( lambda row:calculate_3d_angle(row[feature1], row[feature2], row[feature3]), axis=1)

    # Combine the vector data into a new DataFrame
    angle_df = pd.DataFrame(angle_data)

    # Drop columns ending with '_3D'
    df = df.loc[:, ~df.columns.str.endswith('_3D')]

    return pd.concat((df, angle_df), axis = 1)
