import pandas as pd
import streamlit as st

from dashboard.api_client import (
    assess_machine, 
    get_model_info,
    get_failure_explanation
)


st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.title("🏭 Predictive Maintenance AI")
st.subheader("Machine Failure Prediction & Anomaly Detection")

st.markdown(
    "Enter machine operating parameters to assess "
    "failure risk and detect unusual machine behavior."
)

st.divider()


st.sidebar.header("Machine Configuration")

machine_type = st.sidebar.selectbox(
    "Machine Type",
    options=["L", "M", "H"],
    help="L = Low, M = Medium, H = High product quality type.",
)


st.header("Machine Sensor Parameters")

col1, col2 = st.columns(2)

with col1:
    air_temperature = st.number_input(
        "Air Temperature (K)",
        min_value=295.0,
        max_value=305.0,
        value=298.9,
        step=0.1,
    )

    rotational_speed = st.number_input(
        "Rotational Speed (rpm)",
        min_value=1000,
        max_value=3000,
        value=2737,
        step=1,
    )

    tool_wear = st.number_input(
        "Tool Wear (min)",
        min_value=0,
        max_value=260,
        value=142,
        step=1,
    )

with col2:
    process_temperature = st.number_input(
        "Process Temperature (K)",
        min_value=305.0,
        max_value=314.0,
        value=310.2,
        step=0.1,
    )

    torque = st.number_input(
        "Torque (Nm)",
        min_value=0.0,
        max_value=80.0,
        value=8.8,
        step=0.1,
    )


st.divider()


if st.button(
    "Assess Machine",
    type="primary",
    use_container_width=True,
):
    machine_data = {
        "Type": machine_type,
        "Air temperature [K]": air_temperature,
        "Process temperature [K]": process_temperature,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
    }

    with st.spinner("Analyzing machine operating conditions..."):
        try:
            result = assess_machine(machine_data)

            st.session_state["assessment_result"] = result

            explanation = get_failure_explanation(machine_data)

            st.session_state["explanation_result"] = explanation

        except RuntimeError as error:
            st.error(str(error))


if "assessment_result" in st.session_state:
    result = st.session_state["assessment_result"]

    failure = result["failure"]
    anomaly = result["anomaly"]

    st.divider()
    st.header("Machine Assessment Results")

    # Failure prediction results
    st.subheader("Failure Prediction")

    probability = failure["failure_probability"]
    risk = failure["risk"]
    prediction = failure["prediction"]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Failure Probability",
            f"{probability:.2%}",
        )

    with col2:
        st.metric(
            "Risk Level",
            risk,
        )

    with col3:
        st.metric(
            "Failure Prediction",
            "Failure" if prediction == 1 else "No Failure",
        )

    st.progress(min(max(probability, 0.0), 1.0))

    if risk == "High":
        st.error("High failure risk detected. Inspection is recommended.")
    elif risk == "Medium":
        st.warning("Moderate failure risk detected. Monitor the machine.")
    else:
        st.success("Low predicted failure risk.")

    # Anomaly detection results
    st.divider()
    st.subheader("Anomaly Detection")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Anomaly Status",
            "Anomaly Detected" if anomaly["is_anomaly"] else "Normal",
        )

    with col2:
        st.metric(
            "Anomaly Score",
            f"{anomaly['anomaly_score']:.6f}",
        )

    if anomaly["is_anomaly"]:
        st.warning(
            "Unusual machine operating behavior detected. "
            "Investigate the sensor readings."
        )
    else:
        st.success("No anomaly detected by the Isolation Forest model.")

else:
    st.info(
        "Enter the machine sensor readings and click "
        "'Assess Machine' to generate an assessment."
    )


st.sidebar.divider()
st.sidebar.header("Model Information")

try:
    model_info = get_model_info()

    st.sidebar.caption("Model Architecture")

    st.sidebar.write(model_info["model_name"])

    st.sidebar.metric(
        "Model Version",
        model_info["model_version"],
    )

    st.sidebar.metric(
        "Failure Threshold",
        f'{model_info["failure_threshold"]:.0%}',
    )

    st.sidebar.metric(
        "Anomaly Contamination",
        f'{model_info["anomaly_contamination"]:.0%}',
    )

    with st.sidebar.expander("Input Features"):
        for feature in model_info["features"]:
            st.write(f"• {feature}")

    st.sidebar.caption(
        f'Target: {model_info["target"]}'
    )

except RuntimeError as error:
    st.sidebar.warning(str(error))


if "explanation_result" in st.session_state:
    explanation = st.session_state["explanation_result"]

    st.divider()
    st.header("SHAP Model Explainability")

    st.markdown(
        """
        Understand how individual sensor features influence
        the XGBoost model's failure prediction.
        """
    )

    st.metric(
        "SHAP Base Value (Raw Margin)",
        f'{explanation["base_value"]:.4f}',
    )

    contributions = explanation["feature_contributions"]

    feature_labels = {
        "numerical__Torque [Nm]": "Torque (Nm)",
        "numerical__Process temperature [K]": "Process Temperature (K)",
        "numerical__Rotational speed [rpm]": "Rotational Speed (RPM)",
        "numerical__Tool wear [min]": "Tool Wear (min)",
        "numerical__Air temperature [K]": "Air Temperature (K)",
        "categorical__Type_H": "Machine Type H",
        "categorical__Type_L": "Machine Type L",
        "categorical__Type_M": "Machine Type M",
    }

    shap_df = pd.DataFrame(
        {
            "Feature": [
                feature_labels.get(name, name)
                for name in contributions.keys()
            ],
            "Contribution": list(contributions.values()),
        }
    )

    shap_df = shap_df.sort_values(
        "Contribution",
        ascending=True,
    )

    st.subheader("Feature Contributions")

    st.bar_chart(
        shap_df.set_index("Feature"),
        horizontal=True,
    )

    st.caption(
        "Positive contributions increase the model's raw failure "
        "score; negative contributions decrease it. "
        "These values are not probability percentage points "
        "or causal effects."
    )

    with st.expander("View exact SHAP values"):
        st.dataframe(
            shap_df.sort_values(
                "Contribution",
                ascending=False,
            ),
            use_container_width=True,
            hide_index=True,
        )
