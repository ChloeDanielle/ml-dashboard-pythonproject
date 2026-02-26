import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def render_feature_importance(results: dict, feature_names: list):
    """Render feature importance bar chart for tree-based models."""
    st.markdown("#### <i class='bi bi-diagram-3'></i> Feature Importance", unsafe_allow_html=True)

    eligible = {k: v for k, v in results.items() if v["feature_importances"] is not None}

    if not eligible:
        st.info("No models with feature importance available for this run.")
        return

    model_name = st.selectbox(
        "Select model for feature importance",
        options=list(eligible.keys()),
        key="fi_model_select",
    )

    importances = eligible[model_name]["feature_importances"]
    sorted_idx = np.argsort(importances)[::-1]
    sorted_features = [feature_names[i] for i in sorted_idx]
    sorted_values = importances[sorted_idx]

    fig = go.Figure(
        go.Bar(
            x=sorted_values,
            y=sorted_features,
            orientation="h",
            marker=dict(
                color=sorted_values,
                colorscale=[[0, "#bfdbfe"], [0.5, "#60a5fa"], [1.0, "#1d4ed8"]],
                showscale=False,
            ),
            text=[f"{v:.4f}" for v in sorted_values],
            textposition="outside",
            textfont=dict(color="#0f172a", size=11),
        )
    )

    fig.update_layout(
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#0f172a", family="Manrope, Segoe UI, sans-serif"),
        title=dict(text=f"Feature Importance - {model_name}", font=dict(color="#0f172a", size=16)),
        xaxis=dict(
            gridcolor="#e2e8f0",
            tickfont=dict(color="#334155"),
            title="Importance",
            titlefont=dict(color="#334155"),
        ),
        yaxis=dict(tickfont=dict(color="#334155"), autorange="reversed"),
        margin=dict(t=60, b=20, l=180, r=80),
        height=max(350, len(feature_names) * 25 + 100),
    )

    st.plotly_chart(fig, use_container_width=True)


def render_correlation_heatmap(X_df: pd.DataFrame, feature_names: list):
    """Render correlation heatmap of features."""
    st.markdown("#### <i class='bi bi-grid'></i> Feature Correlation", unsafe_allow_html=True)

    if hasattr(X_df, "columns"):
        df = X_df
    else:
        df = pd.DataFrame(X_df, columns=feature_names)

    corr = df.corr()

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale=[
                [0.0, "#1e3a8a"],
                [0.25, "#2563eb"],
                [0.5, "#eff6ff"],
                [0.75, "#60a5fa"],
                [1.0, "#93c5fd"],
            ],
            zmin=-1,
            zmax=1,
            colorbar=dict(
                tickfont=dict(color="#334155"),
                title=dict(text="Correlation", font=dict(color="#334155")),
            ),
            text=[[f"{v:.2f}" for v in row] for row in corr.values],
            texttemplate="%{text}",
            textfont=dict(size=9, color="#0f172a"),
        )
    )

    fig.update_layout(
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#0f172a", family="Manrope, Segoe UI, sans-serif"),
        title=dict(text="Feature Correlation Matrix", font=dict(color="#0f172a", size=16)),
        xaxis=dict(tickfont=dict(color="#334155", size=9), tickangle=-45),
        yaxis=dict(tickfont=dict(color="#334155", size=9)),
        margin=dict(t=60, b=100, l=100, r=20),
        height=500,
    )

    st.plotly_chart(fig, use_container_width=True)
