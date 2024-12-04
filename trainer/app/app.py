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


# Initialize session state flags
if "selected_exercise_id" not in st.session_state:
    st.session_state.selected_exercise_id = None
if "current_page" not in st.session_state:
    st.session_state.current_page = "main"

# Exercise mapping
exercise_mapping = {
    "Dumbbell Biceps Curl": 1,
    "Squat": 2,
    "Deadlift": 3,
    "Jumping Jack": 4,
    "Plank": 5,
    "Push up": 6
}

# Control which page is visible
def render_page():
    # Main Page
    if st.session_state.current_page == "main":
        render_main_page()

    # Exercise Selection Page
    elif st.session_state.current_page == "exercise_selection":
        render_exercise_selection_page()

    # Exercise Start Page
    elif st.session_state.current_page == "exercise_start":
        render_exercise_start_page()

# Main Page
def render_main_page():
    _, col2, _ = st.columns([0.5, 1, 0.3])  # Adjust column ratios as needed
    with col2:
        st.image("images/image1_logo.png", width=300)

    #st.markdown("<h1 style='font-size: 70px;text-align: center'>Tr_AI_Ner</h1>", unsafe_allow_html=True)
    st.markdown("<h2 style='color: #ff4b4b;font-size: 50px;text-align: center;'>AI Fitness Coach</h2>", unsafe_allow_html=True)

    st.markdown("""
        <p style="font-size: 24px;">
            Transform your workouts with Tr-AI-ner AI Fitness Coach, the ultimate web application for personalized fitness guidance.
        </p>
        <ul style="font-size: 24px;">
            <li>Recognizes Exercises</li>
            <li>Counts Repetitions</li>
            <li>Offers Real-Time Feedback</li>
        </ul>
    """, unsafe_allow_html=True)

    if st.button("Get started"):
        st.session_state.current_page = "exercise_selection"
        st.experimental_rerun()  # Ensures the app immediately navigates

# Exercise Selection Page
def render_exercise_selection_page():
    st.markdown("""
        <style>
            body {
                background-color: grey;
            }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("<h1 style='text-align: center;font-size: 60px;'>Select your exercise</h1>", unsafe_allow_html=True)
    images = [
        "images/image2_curl.png",
        "images/image3_squat.png",
        "images/image7_dead.png",
        "images/image4_jump.png",
        "images/image5_plank.png",
        "images/image6_push.png"
        ]

    button_names = [
        "Dumbbell Biceps Curl",
        "Squat",
        "Deadlift",
        "Jumping Jack",
        "Plank",
        "Push up"
        ]  # Define different names for each button

    cols = st.columns(3)
    for i, img in enumerate(images):
        with cols[i % 3]:
            st.image(img)
            if st.button(button_names[i], key=f"exercise_{i}"):
                st.session_state.selected_exercise_id = exercise_mapping[button_names[i]]
                st.session_state.current_page = "exercise_start"
                st.experimental_rerun()

    with st.sidebar:
        st.button("Home", on_click=lambda: setattr(st.session_state, "current_page", "main"))


# Exercise Start Page
def render_exercise_start_page():
    exercise_implemented = True
    # Display the exercise-specific details
    _, col2, _ = st.columns([0.5, 2, 0.3])  # Adjust column ratios as needed
    selected_exercise = st.session_state.selected_exercise_id
    if selected_exercise == 1:
        with col2:
            st.title("Dumbbell Biceps Curl")
            st.image("https://hips.hearstapps.com/hmg-prod/images/workouts/2016/03/dumbbellcurl-1457043876.gif?resize=1200:*", width=400)
    elif selected_exercise == 2:
        with col2:
            st.title("Squat")
            st.image("https://i.pinimg.com/originals/63/be/5f/63be5f70cad75c78074a6201a854030c.gif", width=400)
    elif selected_exercise == 3:
        with col2:
            st.title("Deadlift")
            st.image("https://hips.hearstapps.com/hmg-prod/images/workouts/2016/03/barbelldeadlift-1457038089.gif?resize=1200:*", width=400)
    else:
        with col2:
            st.title("ERROR 404")
            st.subheader("Not yet implemented")
            if selected_exercise == 4:
                st.image("https://media1.giphy.com/media/v1.Y2lkPTc5MGI3NjExb2ZqaG95ZDF6MTBwMGViODB3Z3RxZmJoZWpwMDUxOG9zN2dqM3FqMCZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/5xtDarDazM7NnYvWIyQ/giphy.webp", width=400)
            elif selected_exercise == 5:
                st.image("https://static.wikia.nocookie.net/edwikia/images/0/0d/Plank.png", width=400)
            elif selected_exercise == 6:
                st.video("https://www.youtube.com/watch?v=vCadcBR95oU")
            exercise_implemented = False

    if exercise_implemented:
        st.info("Please stay in front of the camera and follow your Tr_AI_ner's advice.")


        # Sidebar for exercise input options
        with st.sidebar:
            st.button("Exercise Selection", on_click=lambda: setattr(st.session_state, "current_page", "exercise_selection"))

            st.header("Input Options")
            exercise_id = st.session_state.selected_exercise_id

            input_options = ["Webcam", "Video Upload"]
            input_selection = st.radio("Choose your input", input_options)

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
                exercise = ExerciseAnalyzer(exercise_id=exercise_id,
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

                    exercise = ExerciseAnalyzer(exercise_id=exercise_id,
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


# Render the appropriate page
render_page()
