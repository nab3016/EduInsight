import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# =========================================================
# EDUINSIGHT
# AI & ML-Based Educational Decision Support System
# =========================================================

st.set_page_config(
    page_title="EduInsight",
    page_icon="🎓",
    layout="wide"
)

MODEL_PATH = Path("models/student_performance_model.pkl")
DATA_PATH = Path("data/student_performance.csv")


# ---------------------------------------------------------
# LOAD MODEL AND DATA
# ---------------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


model = load_model()
df = load_data()


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

st.sidebar.title("🎓 EduInsight")

st.sidebar.markdown(
    """
    **Educational Decision Support System**

    Powered by:
    - Artificial Intelligence
    - Machine Learning
    - Business Intelligence 2.0
    """
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Dashboard",
        "Student Prediction",
        "At-Risk Analysis",
        "Model Insights",
        "About System"
    ]
)


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------

st.title("🎓 EduInsight")

st.markdown(
    """
    ### AI & Machine Learning-Based Educational Decision Support System
    **Real-Time Student Performance Analysis using Business Intelligence 2.0**
    """
)

st.divider()


# =========================================================
# PAGE 1 - EXECUTIVE DASHBOARD
# =========================================================

if page == "Executive Dashboard":

    st.header("📊 Executive Analytics Dashboard")

    total_students = len(df)

    average_attendance = (
        df["attendance"].mean()
    )

    average_score = (
        df["previous_score"].mean()
    )

    at_risk_count = (
        df["performance_level"] == "At Risk"
    ).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Students",
        f"{total_students:,}"
    )

    col2.metric(
        "Average Attendance",
        f"{average_attendance:.1f}%"
    )

    col3.metric(
        "Average Previous Score",
        f"{average_score:.1f}"
    )

    col4.metric(
        "Students At Risk",
        int(at_risk_count)
    )

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:

        st.subheader(
            "Performance Level Distribution"
        )

        performance_counts = (
            df["performance_level"]
            .value_counts()
        )

        st.bar_chart(
            performance_counts
        )

    with col_right:

        st.subheader(
            "Average Attendance by Performance"
        )

        attendance_analysis = (
            df.groupby(
                "performance_level"
            )["attendance"]
            .mean()
            .sort_values()
        )

        st.bar_chart(
            attendance_analysis
        )

    st.divider()

    col_left2, col_right2 = st.columns(2)

    with col_left2:

        st.subheader(
            "Study Hours by Performance Level"
        )

        study_analysis = (
            df.groupby(
                "performance_level"
            )["study_hours"]
            .mean()
            .sort_values()
        )

        st.bar_chart(
            study_analysis
        )

    with col_right2:

        st.subheader(
            "Average Quiz Score by Performance"
        )

        quiz_analysis = (
            df.groupby(
                "performance_level"
            )["quiz_score"]
            .mean()
            .sort_values()
        )

        st.bar_chart(
            quiz_analysis
        )

    st.divider()

    st.subheader("Student Dataset Preview")

    st.dataframe(
        df.head(25),
        use_container_width=True
    )


# =========================================================
# PAGE 2 - STUDENT PREDICTION
# =========================================================

elif page == "Student Prediction":

    st.header(
        "🤖 Real-Time Student Performance Prediction"
    )

    st.info(
        "Enter current student indicators. "
        "The trained machine learning model will "
        "predict the expected performance category "
        "and generate a decision-support recommendation."
    )

    col1, col2 = st.columns(2)

    with col1:

        attendance = st.slider(
            "Attendance (%)",
            min_value=0,
            max_value=100,
            value=75
        )

        assignment_score = st.slider(
            "Assignment Score",
            min_value=0,
            max_value=100,
            value=70
        )

        quiz_score = st.slider(
            "Quiz Score",
            min_value=0,
            max_value=100,
            value=65
        )

        previous_score = st.slider(
            "Previous Academic Score",
            min_value=0,
            max_value=100,
            value=68
        )

    with col2:

        study_hours = st.slider(
            "Study Hours per Week",
            min_value=0.0,
            max_value=40.0,
            value=10.0,
            step=0.5
        )

        participation = st.slider(
            "Class Participation Score",
            min_value=0,
            max_value=10,
            value=6
        )

        internet_access = st.selectbox(
            "Reliable Internet Access",
            ["Yes", "No"]
        )

        extracurricular = st.selectbox(
            "Extracurricular Participation",
            ["Yes", "No"]
        )

    st.divider()

    predict_button = st.button(
        "🔍 Predict Student Performance",
        type="primary",
        use_container_width=True
    )

    if predict_button:

        input_data = pd.DataFrame(
            [{
                "attendance": attendance,
                "assignment_score": assignment_score,
                "quiz_score": quiz_score,
                "previous_score": previous_score,
                "study_hours": study_hours,
                "participation": participation,
                "internet_access":
                    1 if internet_access == "Yes" else 0,
                "extracurricular":
                    1 if extracurricular == "Yes" else 0
            }]
        )

        prediction = model.predict(
            input_data
        )[0]

        probabilities = model.predict_proba(
            input_data
        )[0]

        confidence = (
            float(np.max(probabilities)) * 100
        )

        st.subheader("Prediction Result")

        result_col1, result_col2 = st.columns(2)

        result_col1.metric(
            "Predicted Performance",
            prediction
        )

        result_col2.metric(
            "Model Confidence",
            f"{confidence:.1f}%"
        )

        if prediction == "At Risk":

            st.error(
                "⚠️ Student classified as AT RISK"
            )

            recommendation = (
                "Immediate academic intervention is "
                "recommended. Review attendance patterns, "
                "arrange academic mentoring, create a "
                "short-term improvement plan, and monitor "
                "progress weekly."
            )

        elif prediction == "Average":

            st.warning(
                "📌 Student classified as AVERAGE"
            )

            recommendation = (
                "Provide targeted support in weaker "
                "assessment areas. Encourage regular study, "
                "improve classroom participation, and review "
                "progress after the next assessment."
            )

        elif prediction == "Good":

            st.success(
                "✅ Student classified as GOOD"
            )

            recommendation = (
                "Maintain current academic progress. "
                "Provide enrichment activities, encourage "
                "consistent attendance, and monitor "
                "performance periodically."
            )

        else:

            st.success(
                "🌟 Student classified as EXCELLENT"
            )

            recommendation = (
                "Student demonstrates strong performance. "
                "Offer advanced learning opportunities, "
                "leadership activities, and continued "
                "academic enrichment."
            )

        st.subheader(
            "Decision Support Recommendation"
        )

        st.write(recommendation)

        st.subheader(
            "Prediction Probability Distribution"
        )

        probability_df = pd.DataFrame({
            "Performance Level":
                model.classes_,
            "Probability":
                probabilities
        })

        probability_df = (
            probability_df
            .set_index("Performance Level")
        )

        st.bar_chart(
            probability_df
        )


# =========================================================
# PAGE 3 - AT-RISK ANALYSIS
# =========================================================

elif page == "At-Risk Analysis":

    st.header(
        "⚠️ At-Risk Student Analysis"
    )

    at_risk_df = df[
        df["performance_level"] == "At Risk"
    ].copy()

    st.metric(
        "Total At-Risk Students",
        len(at_risk_df)
    )

    st.markdown(
        """
        This module identifies students whose current
        indicators suggest a need for early academic
        intervention.
        """
    )

    sorted_risk = at_risk_df.sort_values(
        by=[
            "attendance",
            "previous_score"
        ]
    )

    st.dataframe(
        sorted_risk,
        use_container_width=True
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader(
            "At-Risk Attendance Distribution"
        )

        st.bar_chart(
            at_risk_df["attendance"]
            .value_counts()
            .sort_index()
        )

    with col2:

        st.subheader(
            "At-Risk Study Hours Distribution"
        )

        st.bar_chart(
            at_risk_df["study_hours"]
            .value_counts()
            .sort_index()
        )


# =========================================================
# PAGE 4 - MODEL INSIGHTS
# =========================================================

elif page == "Model Insights":

    st.header(
        "🧠 Machine Learning Model Insights"
    )

    st.markdown(
        """
        The EduInsight prototype uses a
        **Random Forest Classifier** to estimate
        student performance categories.
        """
    )

    importance_path = Path(
        "results/feature_importance.csv"
    )

    if importance_path.exists():

        importance_df = pd.read_csv(
            importance_path
        )

        st.subheader(
            "Feature Importance"
        )

        chart_data = (
            importance_df
            .set_index("feature")
        )

        st.bar_chart(
            chart_data
        )

        st.dataframe(
            importance_df,
            use_container_width=True
        )

    evaluation_path = Path(
        "results/model_evaluation.txt"
    )

    if evaluation_path.exists():

        st.subheader(
            "Model Evaluation Report"
        )

        with open(
            evaluation_path,
            "r",
            encoding="utf-8"
        ) as file:

            evaluation_text = file.read()

        st.code(
            evaluation_text,
            language="text"
        )


# =========================================================
# PAGE 5 - ABOUT
# =========================================================

elif page == "About System":

    st.header(
        "ℹ️ About EduInsight"
    )

    st.markdown(
        """
        ## Project Purpose

        EduInsight is an academic Data Science prototype
        designed to demonstrate how Artificial Intelligence,
        Machine Learning, and Business Intelligence 2.0
        concepts can support timely educational
        decision-making.

        ## Core Capabilities

        - Student performance analytics
        - Machine learning-based prediction
        - At-risk student identification
        - Interactive BI-style dashboard
        - Real-time decision-support recommendations
        - Model evaluation and feature insights

        ## Technology Stack

        - Python
        - Streamlit
        - Pandas
        - NumPy
        - Scikit-learn
        - Joblib

        ## Dataset Transparency

        The prototype uses a **synthetically generated
        dataset** created specifically for academic
        demonstration and model evaluation.

        No real student personally identifiable information
        is used.

        ## Responsible Use

        EduInsight is an academic prototype and is not
        validated for high-stakes institutional decisions.

        Machine learning predictions should support,
        rather than replace, professional educator judgment.
        """
    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "EduInsight | MSc Data Science Major Project | "
    "AI, Machine Learning & Business Intelligence 2.0"
)