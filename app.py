import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

MODEL_FILE = "placement_model.pkl"

st.set_page_config(
    page_title="Student Placement Prediction",
    page_icon="🎓",
    layout="wide",
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)

st.title("🎓 Student Placement Prediction System")
st.write(
    "An educational machine-learning demo that estimates placement "
    "outcomes from student academic and skill-related inputs."
)

try:
    model = load_model()
except FileNotFoundError:
    st.error(
        "Trained model not found. First run: "
        "`python generate_dataset.py` and `python train_model.py`."
    )
    st.stop()

st.subheader("Enter student details")

left, right = st.columns(2)
with left:
    cgpa = st.number_input(
        "CGPA (0–10)", min_value=0.0, max_value=10.0,
        value=8.0, step=0.1
    )
    aptitude = st.slider("Aptitude score", 0, 100, 75)
    technical = st.slider("Technical score", 0, 100, 80)
    communication = st.slider("Communication score", 0, 100, 75)

with right:
    internship = st.selectbox("Internship experience", ["Yes", "No"])
    projects = st.number_input(
        "Number of projects", min_value=0, max_value=20, value=2
    )
    backlogs = st.number_input(
        "Number of backlogs", min_value=0, max_value=20, value=0
    )

if st.button("Predict placement", type="primary"):
    input_data = pd.DataFrame([{
        "cgpa": cgpa,
        "aptitude_score": aptitude,
        "technical_score": technical,
        "communication_score": communication,
        "internship": 1 if internship == "Yes" else 0,
        "projects": projects,
        "backlogs": backlogs,
    }])

    prediction = int(model.predict(input_data)[0])
    probabilities = model.predict_proba(input_data)[0]
    class_index = list(model.classes_).index(1)
    placed_probability = float(probabilities[class_index] * 100)
    not_placed_probability = 100 - placed_probability

    st.divider()
    st.subheader("Prediction result")

    metric1, metric2 = st.columns(2)
    metric1.metric("Estimated placed probability",
                   f"{placed_probability:.1f}%")
    metric2.metric("Estimated not-placed probability",
                   f"{not_placed_probability:.1f}%")

    if prediction == 1:
        st.success("Model prediction: Likely to be placed")
    else:
        st.warning("Model prediction: Not likely to be placed")

    st.caption(
        "These are model estimates, not a guarantee of employment "
        "or a validated measure of an individual's potential."
    )

    st.subheader("Probability comparison")
    chart_data = pd.DataFrame({
        "Outcome": ["Placed", "Not placed"],
        "Probability (%)": [
            placed_probability, not_placed_probability
        ],
    }).set_index("Outcome")
    st.bar_chart(chart_data)

    st.subheader("Skill improvement suggestions")
    suggestions = []
    if cgpa < 7:
        suggestions.append("Review academic subjects and strengthen fundamentals.")
    if aptitude < 60:
        suggestions.append("Practice quantitative aptitude and logical reasoning.")
    if technical < 60:
        suggestions.append("Practice programming, problem-solving and core technical topics.")
    if communication < 60:
        suggestions.append("Practice speaking, group discussions and interview communication.")
    if internship == "No":
        suggestions.append("Look for internships, practical training or relevant work experience.")
    if projects < 2:
        suggestions.append("Build and document more practical projects.")
    if backlogs > 0:
        suggestions.append("Prioritize clearing pending subjects.")

    if suggestions:
        for suggestion in suggestions:
            st.write(f"• {suggestion}")
    else:
        st.write("Continue practicing technical skills and interview preparation.")

    st.subheader("Model feature importance")
    importance = pd.DataFrame({
        "Feature": input_data.columns,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(importance["Feature"], importance["Importance"])
    ax.set_xlabel("Importance")
    ax.set_title("Random Forest feature importance")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.divider()
st.caption(
    "Academic demo only. The included dataset is synthetic and should "
    "not be used for real hiring or student-selection decisions."
)
