
import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
h1 {
    color: #12345a;
    text-align: center;
}
.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

# Load Saved Model
@st.cache_resource
def load_model():
    bundle = joblib.load("model.joblib")
    return bundle["model"], bundle["features"]

# Header
st.title("🚢 Titanic Survival Prediction")
st.markdown(
    '<p class="subtitle">Machine Learning Powered Passenger Survival Analysis</p>',
    unsafe_allow_html=True
)

st.divider()

st.info(
    "Enter passenger details below to estimate "
    "the probability of survival."
)

# Input Section
st.subheader("👤 Passenger Information")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox(
        "Passenger Class",
        [1, 2, 3],
        format_func=lambda x: {
            1: "1st Class",
            2: "2nd Class",
            3: "3rd Class"
        }[x]
    )

    sex = st.radio(
        "Gender",
        ["Female", "Male"],
        horizontal=True
    )

    age = st.slider(
        "Age",
        min_value=1,
        max_value=80,
        value=30
    )

    fare = st.number_input(
        "Ticket Fare",
        min_value=0.0,
        max_value=600.0,
        value=30.0,
        step=1.0
    )

with col2:
    sibsp = st.slider(
        "Number of Siblings / Spouses",
        0, 8, 0
    )

    parch = st.slider(
        "Number of Parents / Children",
        0, 6, 0
    )

    embarked = st.selectbox(
        "Port of Embarkation",
        ["Southampton", "Cherbourg", "Queenstown"]
    )

# Prediction Button
st.divider()

if st.button("🔍 Predict Survival", use_container_width=True):

    try:
        model, features = load_model()

        # Convert user inputs
        sex_value = 1 if sex == "Female" else 0

        embarked_mapping = {
            "Cherbourg": 0,
            "Queenstown": 1,
            "Southampton": 2
        }

        embarked_value = embarked_mapping[embarked]

        family_size = sibsp + parch + 1

        # Prepare input DataFrame
        input_data = pd.DataFrame([{
            "pclass": pclass,
            "sex": sex_value,
            "age": age,
            "fare": fare,
            "sibsp": sibsp,
            "parch": parch,
            "embarked": embarked_value,
            "family_size": family_size
        }])

        input_data = input_data[features]

        # Generate prediction
        probabilities = model.predict_proba(input_data)[0]

        survival_index = list(model.classes_).index(1)
        survival_probability = probabilities[survival_index]

        prediction = model.predict(input_data)[0]

        # Display Results
        st.subheader("📊 Prediction Results")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Survival Probability",
                f"{survival_probability:.2%}"
            )

        with result_col2:
            st.metric(
                "Family Size",
                family_size
            )

        st.progress(float(survival_probability))

        if prediction == 1:
            st.success("Prediction: Higher likelihood of survival")
        else:
            st.warning("Prediction: Lower likelihood of survival")

    except FileNotFoundError:
        st.error(
            "Model file is missing. Please upload model.joblib."
        )

    except Exception as e:
        st.error(f"Unable to generate prediction: {e}")

# Footer
st.divider()

st.caption(
    "Educational Machine Learning Project | "
    "Random Forest Classifier | Titanic Dataset"
)

st.caption(
    "This application is for educational purposes only "
    "and does not provide real-world predictions."
)
