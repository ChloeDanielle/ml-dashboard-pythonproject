import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.utils.metrics import get_confusion_matrix


def render_confusion_matrix(results: dict, y_test, target_names: list):
    """Render confusion matrix for selected model."""
    st.markdown("#### <i class='bi bi-grid-3x3-gap'></i> Confusion Matrix", unsafe_allow_html=True)

    model_name = st.selectbox(
        "Select model",
        options=list(results.keys()),
        key="cm_model_select",
    )

    y_pred = results[model_name]["y_pred"]
    cm_df = get_confusion_matrix(y_test, y_pred, target_names)
    z = cm_df.values
    labels = target_names

    z_norm = z.astype(float) / z.sum(axis=1, keepdims=True)
    text = [[str(v) for v in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_norm,
            x=labels,
            y=labels,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=14, color="#0f172a"),
            colorscale=[
                [0.0, "#eff6ff"],
                [0.4, "#93c5fd"],
                [0.7, "#3b82f6"],
                [1.0, "#1d4ed8"],
            ],
            showscale=True,
            colorbar=dict(
                tickfont=dict(color="#334155"),
                title=dict(text="Normalized", font=dict(color="#334155")),
            ),
        )
    )

    fig.update_layout(
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#0f172a", family="Manrope, Segoe UI, sans-serif"),
        title=dict(text=f"Confusion Matrix - {model_name}", font=dict(color="#0f172a", size=16)),
        xaxis=dict(title="Predicted", titlefont=dict(color="#334155"), tickfont=dict(color="#334155")),
        yaxis=dict(
            title="Actual",
            titlefont=dict(color="#334155"),
            tickfont=dict(color="#334155"),
            autorange="reversed",
        ),
        margin=dict(t=60, b=40, l=80, r=20),
        height=420,
    )

    st.plotly_chart(fig, use_container_width=True)

    per_class = np.diag(z) / z.sum(axis=1)
    st.markdown("**Per-class accuracy**")
    cols = st.columns(len(labels))
    for i, (col, label) in enumerate(zip(cols, labels)):
        col.metric(label=label, value=f"{per_class[i]:.1%}")
