import streamlit as st


st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.title("🏭 Predictive Maintenance AI")

st.markdown(
    """
    ### Machine Failure Prediction & Anomaly Detection

    An intelligent machine monitoring system powered by
    XGBoost and Isolation Forest.
    """
)

st.divider()

st.info(
    "Dashboard initialized successfully. "
    "Machine assessment functionality is coming next."
)
