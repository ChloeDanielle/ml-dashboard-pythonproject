"""ML model comparison dashboard entry point."""
# pyright: reportMissingImports=false, reportMissingModuleSource=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportUntypedFunctionDecorator=false, reportArgumentType=false

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.components.confusion import render_confusion_matrix
from src.components.feature_chart import (
    render_correlation_heatmap,
    render_feature_importance,
)
from src.components.metrics_table import (
    render_accuracy_bar,
    render_metrics_table,
    render_multi_metric_bar,
)
from src.components.roc_chart import render_roc_curves
from src.components.sidebar import render_sidebar
from src.utils.data_loader import get_dataset_stats, load_dataset, split_and_scale
from src.utils.metrics import compute_metrics, get_roc_data
from src.utils.trainer import train_all

st.set_page_config(
    page_title="ML Dashboard",
    page_icon="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/icons/graph-up.svg",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<link rel="preconnect" href="https://cdn.jsdelivr.net" />
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css" />
""",
    unsafe_allow_html=True,
)

css_path = Path("assets/style.css")
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

params = render_sidebar()

st.markdown(
    """
<div class="hero-card">
    <div class="hero-glow"></div>
    <div class="hero-kicker"><i class="bi bi-cpu"></i> Model Evaluation Workspace</div>
    <h1>Machine Learning Dashboard</h1>
    <p>Train, benchmark, and inspect multiple classifiers in a single workflow.</p>
</div>
""",
    unsafe_allow_html=True,
)


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert #RRGGBB to rgba(r,g,b,a) for plotly compatibility."""
    color = hex_color.lstrip("#")
    r = int(color[0:2], 16)
    g = int(color[2:4], 16)
    b = int(color[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


@st.cache_data
def get_data(dataset_name: str):
    return load_dataset(dataset_name)


X, y, feature_names, target_names = get_data(params["dataset"])
stats = get_dataset_stats(X, y, target_names)

X_train, X_test, y_train, y_test, _X_train_raw, _X_test_raw = split_and_scale(
    X,
    y,
    test_size=params["test_size"],
    random_state=params["random_state"],
)
n_classes = len(target_names)

with st.spinner("Training models..."):
    results = train_all(X_train, X_test, y_train, y_test, params)

df_metrics = compute_metrics(y_test, results, n_classes)
roc_data = get_roc_data(y_test, results, n_classes, target_names)

best_model = df_metrics["Accuracy"].idxmax()
best_acc = df_metrics["Accuracy"].max()
best_f1 = df_metrics["F1 Score"].max()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Top Model", best_model)
c2.metric("Top Accuracy", f"{best_acc:.1%}")
c3.metric("Top F1", f"{best_f1:.1%}")
c4.metric("Training Samples", f"{len(X_train):,}")
c5.metric("Test Samples", f"{len(X_test):,}")

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Overview",
        "Model Comparison",
        "ROC Curves",
        "Confusion Matrix",
        "Feature Analysis",
    ]
)

with tab1:
    st.markdown(f"### {params['dataset_label']} Dataset")
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("**Dataset Summary**")
        summary_data = {
            "Property": [
                "Rows",
                "Features",
                "Classes",
                "Missing Values",
                "Train Samples",
                "Test Samples",
            ],
            "Value": [
                stats["rows"],
                stats["features"],
                stats["classes"],
                stats["missing_values"],
                len(X_train),
                len(X_test),
            ],
        }
        df_summary = pd.DataFrame(summary_data)
        st.dataframe(df_summary, use_container_width=True, hide_index=True, height=250)

        st.markdown("**Class Distribution**")
        class_dist = stats["class_distribution"]
        for cls, count in class_dist.items():
            pct = count / stats["rows"] * 100
            st.markdown(f"`{cls}` - **{count}** samples ({pct:.1f}%)")
            st.progress(pct / 100)

    with col2:
        fig_pie = go.Figure(
            go.Pie(
                labels=list(stats["class_distribution"].keys()),
                values=list(stats["class_distribution"].values()),
                hole=0.55,
                marker=dict(
                    colors=["#0b57d0", "#3b82f6", "#60a5fa", "#93c5fd", "#bfdbfe"],
                    line=dict(color="#ffffff", width=2),
                ),
                textfont=dict(color="#0f172a", size=12),
            )
        )
        fig_pie.update_layout(
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            font=dict(color="#0f172a", family="Manrope, Segoe UI, sans-serif"),
            title=dict(text="Class Distribution", font=dict(color="#0f172a", size=16)),
            legend=dict(font=dict(color="#0f172a"), bgcolor="#ffffff"),
            margin=dict(t=52, b=10, l=10, r=10),
            height=380,
            annotations=[
                dict(
                    text=f"{stats['classes']} classes",
                    x=0.5,
                    y=0.5,
                    font=dict(size=13, color="#334155", family="Manrope, sans-serif"),
                    showarrow=False,
                )
            ],
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("**Feature Preview (first 10 rows)**")
    st.dataframe(X.head(10), use_container_width=True, height=260)

with tab2:
    render_metrics_table(df_metrics)
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        render_accuracy_bar(df_metrics)
    with col2:
        render_multi_metric_bar(df_metrics)

    st.markdown("#### <i class='bi bi-bullseye'></i> Model Radar", unsafe_allow_html=True)
    metrics_for_radar = ["Accuracy", "Precision", "Recall", "F1 Score"]
    model_colors = ["#0b57d0", "#2563eb", "#3b82f6", "#60a5fa", "#93c5fd"]

    fig_radar = go.Figure()
    for model, color in zip(df_metrics.index, model_colors):
        values = [float(df_metrics.loc[model, metric]) for metric in metrics_for_radar]
        fig_radar.add_trace(
            go.Scatterpolar(
                r=values + [values[0]],
                theta=metrics_for_radar + [metrics_for_radar[0]],
                fill="toself",
                fillcolor=_hex_to_rgba(color, 0.14),
                line=dict(color=color, width=2),
                name=model,
            )
        )

    fig_radar.update_layout(
        polar=dict(
            bgcolor="#f8fafc",
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                gridcolor="#e2e8f0",
                tickfont=dict(color="#475569", size=10),
            ),
            angularaxis=dict(gridcolor="#e2e8f0", tickfont=dict(color="#0f172a", size=12)),
        ),
        paper_bgcolor="#ffffff",
        font=dict(color="#0f172a", family="Manrope, Segoe UI, sans-serif"),
        legend=dict(bgcolor="#ffffff", bordercolor="#e2e8f0", font=dict(color="#0f172a")),
        title=dict(text="Model Performance Radar", font=dict(color="#0f172a", size=16)),
        margin=dict(t=60, b=20, l=20, r=20),
        height=440,
    )
    st.plotly_chart(fig_radar, use_container_width=True)

with tab3:
    render_roc_curves(roc_data, n_classes)
    if n_classes > 2:
        st.info(
            "Multiclass ROC uses One-vs-Rest strategy. "
            "Each curve represents one class vs all others."
        )

with tab4:
    render_confusion_matrix(results, y_test, target_names)

with tab5:
    render_feature_importance(results, feature_names)
    st.divider()
    render_correlation_heatmap(X, feature_names)

st.divider()
st.markdown(
    """
<div class="app-footer">
    <i class="bi bi-shield-check"></i> ML Comparison Dashboard | Built with Python, scikit-learn, Streamlit, and Plotly
</div>
""",
    unsafe_allow_html=True,
)

