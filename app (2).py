
import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Student Pass or Fail Prediction",
    page_icon="🎓",
    layout="centered"
)

# Load saved model
@st.cache_resource
def load_model():
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "student_knn_model.joblib"
    )
    package = joblib.load(path)
    return package

package = load_model()

model = package["model"]
scaler = package["scaler"]
features = package["features"]

# Application title
st.title("🎓 Student Pass or Fail Prediction")

st.write(
    "Enter student details to predict "
    "whether the student will Pass or Fail."
)

st.divider()

# Student inputs
st.subheader("Student Information")

study_hours = st.slider(
    "Daily Study Hours",
    min_value=1,
    max_value=8,
    value=5
)

attendance = st.slider(
    "Attendance Percentage",
    min_value=35,
    max_value=100,
    value=75
)

previous_marks = st.slider(
    "Previous Exam Marks",
    min_value=15,
    max_value=100,
    value=60
)

# Prediction
if st.button("Predict Result", type="primary"):

    input_data = pd.DataFrame(
        [[study_hours, attendance, previous_marks]],
        columns=features
    )

    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data)[0]

    st.subheader("Prediction Result")

    if prediction == "Pass":
        st.success("🎉 Student is predicted to PASS!")
    else:
        st.error("Student is predicted to FAIL!")

    # Prediction probability
    probabilities = model.predict_proba(scaled_data)[0]

    st.write("Prediction Probability")

    for label, probability in zip(
        model.classes_,
        probabilities
    ):
        st.write(f"{label}: {probability * 100:.2f}%")

    st.caption(
        "This is an educational prediction using a small "
        "sample dataset. It is not a guaranteed result."
    )
