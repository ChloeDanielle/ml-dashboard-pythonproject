import streamlit as st
from src.utils.data_loader import DATASETS


def render_sidebar() -> dict:
    """Render sidebar controls and return all user-selected parameters."""
    st.sidebar.markdown("""
    <div style='text-align:center; padding: 1rem 0 0.5rem;'>
        <span style='font-size:1.8rem;'>⚗️</span>
        <h2 style='color:#c77dff; margin:0; font-family: "Courier New", monospace;'>Controls</h2>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.divider()

    # --- Dataset ---
    st.sidebar.markdown("### 📂 Dataset")
    dataset_label = st.sidebar.selectbox(
        "Choose a dataset",
        options=list(DATASETS.keys()),
        label_visibility="collapsed",
    )

    st.sidebar.markdown("### ✂️ Train / Test Split")
    test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2, 0.05, format="%.0f%%",
                                   help="Fraction of data used for testing")
    test_size_val = test_size

    random_state = st.sidebar.slider("Random seed", 0, 100, 42)

    st.sidebar.divider()

    # --- Hyperparameters ---
    st.sidebar.markdown("### 🎛️ Hyperparameters")

    with st.sidebar.expander("🌲 Random Forest"):
        rf_n_estimators = st.slider("n_estimators", 10, 300, 100, 10)
        rf_max_depth = st.slider("max_depth (0 = None)", 0, 20, 0)
        rf_max_depth = None if rf_max_depth == 0 else rf_max_depth

    with st.sidebar.expander("🔵 SVM"):
        svm_C = st.slider("C (regularization)", 0.01, 10.0, 1.0, 0.01)
        svm_kernel = st.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"])

    with st.sidebar.expander("📍 KNN"):
        knn_k = st.slider("n_neighbors", 1, 20, 5)

    with st.sidebar.expander("📈 Gradient Boosting"):
        gb_n_estimators = st.slider("n_estimators", 10, 300, 100, 10, key="gb_est")
        gb_learning_rate = st.slider("learning_rate", 0.01, 1.0, 0.1, 0.01)

    with st.sidebar.expander("📐 Logistic Regression"):
        lr_C = st.slider("C (inverse regularization)", 0.01, 10.0, 1.0, 0.01, key="lr_c")

    st.sidebar.divider()
    st.sidebar.caption("🟣 ML Dashboard · Portfolio Project")

    return {
        "dataset": DATASETS[dataset_label],
        "dataset_label": dataset_label,
        "test_size": test_size_val,
        "random_state": random_state,
        "rf_n_estimators": rf_n_estimators,
        "rf_max_depth": rf_max_depth,
        "svm_C": svm_C,
        "svm_kernel": svm_kernel,
        "knn_k": knn_k,
        "gb_n_estimators": gb_n_estimators,
        "gb_learning_rate": gb_learning_rate,
        "lr_C": lr_C,
    }