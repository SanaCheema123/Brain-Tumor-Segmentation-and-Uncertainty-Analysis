
import streamlit as st
import requests
import plotly.graph_objects as go

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Brain Tumor AI Dashboard",
    page_icon="🧠",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: #e5e7eb;
}
[data-testid="stSidebar"] {
    background-color: #111827;
}
.metric-card {
    background: #172338;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #26364d;
}
.small-text {
    color: #94a3b8;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

st.sidebar.title("🧠 Brain Tumor AI")
st.sidebar.caption("Segmentation & Uncertainty Analysis")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "MRI Analysis",
        "Model Information",
        "About Project"
    ]
)

st.sidebar.divider()

try:
    health = requests.get(
        f"{API_URL}/health",
        timeout=5
    ).json()

    st.sidebar.success(
        f"Backend: {health.get('status', 'Unknown')}"
    )
    st.sidebar.write(
        f"Device: {health.get('device', 'Unknown')}"
    )
except requests.RequestException:
    st.sidebar.error("Backend Offline")

# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.title("🧠 Brain Tumor Analysis Dashboard")

    st.markdown(
        "AI-powered brain MRI segmentation and uncertainty analysis"
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="metric-card">'
                    '<h4>Baseline Model</h4>'
                    '<h2>3D U-Net</h2>'
                    '<p class="small-text">Tumor segmentation</p>'
                    '</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="metric-card">'
                    '<h4>Uncertainty Model</h4>'
                    '<h2>MC Dropout</h2>'
                    '<p class="small-text">20 stochastic samples</p>'
                    '</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="metric-card">'
                    '<h4>Input Modalities</h4>'
                    '<h2>4 MRI Scans</h2>'
                    '<p class="small-text">T1n, T1c, T2w, FLAIR</p>'
                    '</div>', unsafe_allow_html=True)

    st.divider()

    st.subheader("Research Overview")

    st.write("""
    This research project focuses on:

    - Automated brain tumor segmentation using 3D U-Net.
    - Uncertainty estimation using Monte Carlo Dropout.
    - Predictive entropy and variance analysis.
    - Mutual information for model uncertainty.
    - Quantitative segmentation evaluation.
    """)

    st.info(
        "Upload four MRI modalities from the MRI Analysis page "
        "to start an analysis."
    )

# ---------------- MRI ANALYSIS ----------------

elif page == "MRI Analysis":

    st.title("MRI Segmentation & Uncertainty Analysis")

    st.warning(
        "Upload all four modalities from the same patient "
        "in NIfTI format (.nii or .nii.gz)."
    )

    with st.form("mri_upload_form"):

        t1n = st.file_uploader(
            "T1n MRI",
            type=["nii", "gz"],
            key="t1n"
        )

        t1c = st.file_uploader(
            "T1c MRI",
            type=["nii", "gz"],
            key="t1c"
        )

        t2w = st.file_uploader(
            "T2w MRI",
            type=["nii", "gz"],
            key="t2w"
        )

        t2f = st.file_uploader(
            "FLAIR MRI",
            type=["nii", "gz"],
            key="t2f"
        )

        model = st.selectbox(
            "Select AI Model",
            ["baseline", "mc_dropout"]
        )

        mc_samples = 20

        if model == "mc_dropout":
            mc_samples = st.slider(
                "MC Samples",
                min_value=2,
                max_value=20,
                value=20
            )

        submitted = st.form_submit_button(
            "Run AI Analysis",
            use_container_width=True
        )

    if submitted:

        files_uploaded = {
            "t1n": t1n,
            "t1c": t1c,
            "t2w": t2w,
            "t2f": t2f
        }

        if any(value is None for value in files_uploaded.values()):
            st.error("Please upload all four MRI modalities.")

        else:

            files = {
                key: (
                    value.name,
                    value.getvalue(),
                    "application/octet-stream"
                )
                for key, value in files_uploaded.items()
            }

            payload = {
                "model": model,
                "mc_samples": mc_samples
            }

            try:
                with st.spinner(
                    "AI model is processing MRI scans. Please wait..."
                ):

                    response = requests.post(
                        f"{API_URL}/predict",
                        files=files,
                        data=payload,
                        timeout=1800
                    )

                if response.ok:

                    result = response.json()

                    st.session_state["analysis_result"] = result

                    st.success("Analysis completed successfully!")

                else:
                    st.error(
                        f"API Error {response.status_code}: "
                        f"{response.text}"
                    )

            except requests.RequestException as error:
                st.error(f"Connection error: {error}")

    # Display results from the API response

    if "analysis_result" in st.session_state:

        result = st.session_state["analysis_result"]

        st.divider()
        st.subheader("Analysis Results")

        st.json(result)

        st.caption(
            "The API currently returns result paths. "
            "MRI overlays and downloadable results will be connected "
            "after adding secure result-serving endpoints."
        )

# ---------------- MODEL INFORMATION ----------------

elif page == "Model Information":

    st.title("AI Model Information")

    st.subheader("Baseline Model — 3D U-Net")

    st.write("""
    - Architecture: Small 3D U-Net
    - Input channels: 4
    - Output classes: 4
    - Parameters: 1,401,204
    - Purpose: Brain tumor segmentation
    """)

    st.divider()

    st.subheader("MC Dropout Model")

    st.write("""
    - Architecture: 3D U-Net with Dropout3D
    - Dropout probability: 0.2
    - Dropout layers: 7
    - MC inference samples: 20
    - Purpose: Predictive uncertainty estimation
    """)

# ---------------- ABOUT PROJECT ----------------

elif page == "About Project":

    st.title("About This Research")

    st.write("""
    **Project Title:**

    Explainable Brain Tumor Segmentation and Uncertainty Analysis

    **Dataset:** BraTS 2023 GLI

    **Technologies:**
    - Python
    - PyTorch
    - 3D U-Net
    - Monte Carlo Dropout
    - FastAPI
    - Streamlit
    - NIfTI / NiBabel

    **Research Objectives:**
    1. Segment brain tumor regions from MRI scans.
    2. Estimate uncertainty in model predictions.
    3. Analyze the relationship between uncertainty and segmentation errors.
    4. Evaluate segmentation performance using quantitative metrics.
    """)

st.sidebar.divider()
st.sidebar.caption("Brain Tumor AI Research Project")
