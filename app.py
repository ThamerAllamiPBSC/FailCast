import streamlit as st
import json
from pathlib import Path
from predict import score_reading

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="FailCast",
    page_icon="⚙️",
    layout="centered"
)

MODELS = {
    "Logistic Regression": "logistic_regression.json",
    "Decision Tree": "decision_tree.json",
    "Random Forest": "model.json"
}


@st.cache_data
def load_model(filename):
    path = ROOT / "models" / filename

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# Page header
st.title("⚙️ FailCast")
st.caption("Machine Failure Prediction Demo")

# Model selection
st.header("Model Selection")

selected_model = st.selectbox(
    "Select a prediction model",
    list(MODELS.keys()),
    index=2
)

model = load_model(MODELS[selected_model])

# Machine parameters
st.header("Machine Parameters")

product_type = st.selectbox(
    "Product Type",
    ["L", "M", "H"],
    index=1
)

col1, col2 = st.columns(2)

with col1:
    air_temperature = st.slider(
    "Air Temperature (K)",
    min_value=295.3,
    max_value=304.5,
    value=300.0,
    step=0.1
)

    process_temperature = st.slider(
        "Process Temperature (K)",
        min_value=305.7,
        max_value=313.8,
        value=310.0,
        step=0.1
    )


    rotational_speed = st.number_input(
        "Rotational Speed (RPM)",
        value=1500,
        step=1
    )

with col2:
    torque = st.number_input(
        "Torque (Nm)",
        value=40.0,
        step=0.1
    )

    tool_wear = st.number_input(
        "Tool Wear (min)",
        value=100,
        step=1
    )

    threshold = st.slider(
        "Classification Threshold",
        min_value=0.0,
        max_value=1.0,
        value=float(model["threshold"]),
        step=0.01,
        key=f"threshold_{selected_model}"
    )

# Prepare model inputs
reading = {
    "Type": product_type,
    "Air temperature [K]": air_temperature,
    "Process temperature [K]": process_temperature,
    "Rotational speed [rpm]": rotational_speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear
}

# Prediction
st.divider()

if st.button("Run Prediction", type="primary",
             use_container_width=True):

    configured_model = {
        **model,
        "threshold": threshold
    }

    result = score_reading(reading, configured_model)

    st.header("Prediction Result")

    if not result["accepted"]:

        st.error("Invalid machine parameters.")

        for error in result["errors"]:
            st.write(error)

    else:

        score = result["score"]
        alert = result["benchmark_alert"]

        if alert:
            st.error("🔴 Machine Failure Predicted")
        else:
            st.success("🟢 No Machine Failure Predicted")

        col1, col2 = st.columns(2)

        col1.metric("Failure Score", f"{score:.2%}")
        col2.metric("Threshold", f"{threshold:.2%}")

        st.write(f"**Model:** {selected_model}")

        st.caption(result["scope"])