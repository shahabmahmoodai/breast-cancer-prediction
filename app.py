# Import Required Libraries
import streamlit as st
import pandas as pd
import joblib

# Load Trained Model
model = joblib.load("random_forest_breast_cancer.pkl")
 # Page Title
st.title("🎗️Breast Cancer Prediction System")
st.write("Enter the ptient's cell details below")

# User Input
clump_thickness = st.slider("clump thickness", 1, 10, 5)
uniformity_cell_Size = st.slider("Uniformity of Cell Size", 1, 10, 5)
uniformity_cell_shape = st.slider("uniformity of cell shape", 1, 10, 5)
marginal_adhesion = st.slider("Marginal Adhesion", 1, 10, 5)
single_epithelial_cell_size = st.slider("single epithelial cell size", 1, 10, 5)
bare_nuclei = st.slider("bare nuclei", 1, 10, 5)
bland_chromatin = st.slider("bland chromatin", 1, 10, 5)
normal_nucleoli = st.slider("normal nucleoli", 1, 10, 5)
mitoses = st.slider("mitoses", 1, 10, 5)

# Create Input DataFrame
input_data = pd.DataFrame({
    "Clump_Thickness": [clump_thickness],
    "Uniformity_of_Cell_Size": [uniformity_cell_Size],
    "Uniformity_of_Cell_Shape": [uniformity_cell_shape],
    "Marginal_Adhesion": [marginal_adhesion],
    "Single_Epithelial_Cell_Size": [single_epithelial_cell_size],
    "Bare_Nuclei": [bare_nuclei],
    "Bland_Chromatin": [bland_chromatin],
    "Normal_Nucleoli": [normal_nucleoli],
    "Mitoses": [mitoses]
    })

# Predict Breast Cancer
if st.button("🔍 Predict", use_container_width=True):

    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)
    confidence = probability.max() * 100

    # Display Prediction Result
    st.divider()
    st.subheader("📋 Prediction Result")

    if prediction[0] == 2:
        st.success("✅ Result: Benign (No Breast Cancer Detected)")
    else:
        st.error("⚠️ Result: Malignant (Breast Cancer Detected)")

    st.info(f"🎯 Prediction Confidence: {confidence:.2f}%")

# Display Input Data
st.subheader("📋 Patient Input Data")
st.dataframe(input_data)

# Sidebar
st.sidebar.title("ℹ️ About")
st.sidebar.info(
     """
    **Breast Cancer Prediction System**

    **Algorithm:** Random Forest Classifier

    **Dataset:** Breast Cancer Wisconsin Dataset

    This application predicts whether a breast tumor is **Benign** or **Malignant** based on cell features.
    """
)
# Page Configuration
st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🎗️",
    layout="centered"
)

# Feature Guide
with st.expander("📖 Feature Guide (Click to View)"):
    st.markdown("""
    - **Clump Thickness:** Thickness of the cell clusters.
    - **Uniformity of Cell Size:** Whether the cells are similar in size.
    - **Uniformity of Cell Shape:** Whether the cells have a similar shape.
    - **Marginal Adhesion:** How strongly cells stick together.
    - **Single Epithelial Cell Size:** Size of individual epithelial cells.
    - **Bare Nuclei:** Number of nuclei without surrounding cytoplasm.
    - **Bland Chromatin:** Appearance of genetic material inside the nucleus.
    - **Normal Nucleoli:** Presence of normal nucleoli inside the nucleus.
    - **Mitoses:** Number of cells actively dividing.
    """)