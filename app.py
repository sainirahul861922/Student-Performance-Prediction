import streamlit as st
import pandas as pd
import joblib

# Page settings
st.set_page_config(
    page_title="AI Student Marks Predictor",
    page_icon="🎓",
    layout="centered"
)

# Heading
st.title("🎓 AI Student Marks Predictor")
st.write(
    "Predict a student's final marks using "
    "Machine Learning."
)

st.divider()

# Input section
st.subheader("Enter Student Details")

study_hours = st.number_input(
    "Daily Study Hours",
    min_value=0.0,
    max_value=24.0,
    value=5.0,
    step=0.5
)

attendance = st.number_input(
    "Attendance (%)",
    min_value=0.0,
    max_value=100.0,
    value=75.0,
    step=1.0
)

previous_marks = st.number_input(
    "Previous Marks",
    min_value=0.0,
    max_value=100.0,
    value=60.0,
    step=1.0
)

# Prediction button
if st.button("Predict Final Marks"):
    try:
        model = joblib.load("model.pkl")

        student_data = pd.DataFrame(
            [[study_hours, attendance, previous_marks]],
            columns=[
                "Study Hours",
                "Attendance",
                "Previous Marks"
            ]
        )

        prediction = model.predict(student_data)[0]

        st.success(
            f"Predicted Final Marks: {prediction:.2f}"
        )

        if prediction >= 75:
            st.write("Performance: Very Good 🌟")
        elif prediction >= 60:
            st.write("Performance: Good 👍")
        elif prediction >= 40:
            st.write("Performance: Average 📚")
        else:
            st.write("Performance: Needs Improvement 💪")

        st.info(
            "Note: This is an educational prediction, "
            "not a guaranteed exam result."
        )

    except FileNotFoundError:
        st.error(
            "model.pkl not found. Please run train.py first."
        )