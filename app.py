from trainer.app.exercise_analysis import ExerciseAnalyzer
from trainer.app.utils import process_uploaded_video, process_webcam_video
import streamlit as st
import tempfile
import os
import uuid

def streamlit_display_callback(frame, placeholder):
    """
    A Streamlit-specific callback to display video frames.
    """
    placeholder.image(frame, channels="RGB")

# Streamlit App Implementation
st.title("Tr-AI-ner")
st.header("Start to check your training!")

# Radio buttons for input selection
input_options = [
    "Webcam",
    "Video Upload"
]

input_selection = st.radio("Choose your inout", input_options)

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

# Get the selected exercise ID
selected_exercise_id = exercise_mapping[exercise_selection]

# Sidebar for exercise input options
with st.sidebar:
    # User-configurable options
    st.subheader("Configure Exercise Parameters")

    draw_predicted_lm = st.checkbox(
        "Draw Predicted Landmarks",
        value=True
    )

    error_threshold = st.slider(
        "Error Threshold (tolerance for significant errors)",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.1
    )

    visibility_threshold = st.slider(
        "Visibility Threshold (minimum visibility score for a landmark)",
        min_value=-10.0,
        max_value=10.0,
        value=0.5,
        step=0.1
    )

    sequence_length = st.slider(
        "Sequence Length (number of frames to analyze)",
        min_value=1,
        max_value=30,
        value=10,
        step=1
    )

if input_selection == "Webcam":
    # Add a button to start or stop the exercise
    if 'exercise_started' not in st.session_state:
        st.session_state.exercise_started = False

    start_button = st.button('Start/Stop Exercise')

    if start_button:
        st.session_state.exercise_started = not st.session_state.exercise_started

    if st.session_state.exercise_started:
        # Create an empty space in Streamlit to display the video frames
        stframe = st.empty()
        # Start the selected exercise
        exercise = ExerciseAnalyzer(exercise_id=selected_exercise_id,
                                    visibility_threshold=visibility_threshold,
                                    draw_predicted_lm=draw_predicted_lm,
                                    error_threshold=error_threshold,
                                    sequence_length=sequence_length)
        process_webcam_video(exercise, streamlit_display_callback, stframe)
    else:
        st.write("Press the button to start or stop the exercise.")

elif input_selection == "Video Upload":
    uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "mov", "avi"])

    if uploaded_file is not None:
        st.video(uploaded_file)

        if st.button("Process Video"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as input_tempfile:
                input_tempfile.write(uploaded_file.read())
                input_path = input_tempfile.name

            # Unique output file
            output_path = f"/tmp/processed_video_{uuid.uuid4().hex}.mp4"

            exercise = ExerciseAnalyzer(exercise_id=selected_exercise_id,
                                        visibility_threshold=visibility_threshold,
                                        draw_predicted_lm=draw_predicted_lm,
                                        error_threshold=error_threshold,
                                        sequence_length=sequence_length)
            # Process the video
            try:
                with st.spinner("Processing video..."):
                    process_uploaded_video(input_path, output_path, exercise)

                # Display Processed Video
                if os.path.exists(output_path):
                    st.success("Processing complete!")
                    st.video(output_path)
                else:
                    st.error("Failed to process video.")
            finally:
                # Clean up temporary input file
                if os.path.exists(input_path):
                    os.remove(input_path)
                if os.path.exists(output_path):
                    os.remove(output_path)
