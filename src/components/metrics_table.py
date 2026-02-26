import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def _shade_by_value(val: float) -> str:
    """Cell background without matplotlib dependency."""
    if val >= 0.9:
        return "background-color: #dcfce7; color: #166534; font-weight: 600;"
    if val >= 0.8:
        return "background-color: #e0f2fe; color: #075985;"
    if val >= 0.7:
        return "background-color: #fef9c3; color: #854d0e;"
    return "background-color: #fee2e2; color: #991b1b;"


def render_metrics_table(df_metrics: pd.DataFrame):
    """Render styled metrics comparison table."""
    st.markdown("#### <i class='bi bi-table'></i> Model Performance Comparison", unsafe_allow_html=True)

    metric_cols = [
        c for c in ["Accuracy", "Precision", "Recall", "F1 Score"] if c in df_metrics.columns
    ]

    styled = df_metrics.style.format("{:.4f}", subset=metric_cols)
    styled = styled.applymap(_shade_by_value, subset=metric_cols)
    st.dataframe(styled, use_container_width=True, height=230)


def render_accuracy_bar(df_metrics: pd.DataFrame):
    """Render bar chart comparing accuracy across models."""
    models = df_metrics.index.tolist()
    accuracies = df_metrics["Accuracy"].tolist()

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=models,
            y=accuracies,
            marker=dict(
                color=accuracies,
                colorscale=[[0, "#93c5fd"], [0.6, "#3b82f6"], [1.0, "#0b57d0"]],
                showscale=False,
                line=dict(color="#1d4ed8", width=1),
            ),
            text=[f"{v:.1%}" for v in accuracies],
            textposition="outside",
            textfont=dict(color="#0f172a", size=12),
        )
    )

    fig.update_layout(
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#0f172a", family="Manrope, Segoe UI, sans-serif"),
        title=dict(text="Accuracy by Model", font=dict(color="#0f172a", size=16)),
        xaxis=dict(gridcolor="#e2e8f0", tickfont=dict(color="#334155"), title=None),
        yaxis=dict(
            gridcolor="#e2e8f0",
            tickfont=dict(color="#334155"),
            range=[0, 1.1],
            tickformat=".0%",
            title="Accuracy",
            titlefont=dict(color="#334155"),
        ),
        margin=dict(t=50, b=20, l=20, r=20),
        height=360,
    )

    st.plotly_chart(fig, use_container_width=True)


def render_multi_metric_bar(df_metrics: pd.DataFrame):
    """Render grouped bar chart of all metrics per model."""
    models = df_metrics.index.tolist()
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
    colors = ["#0b57d0", "#1d4ed8", "#3b82f6", "#93c5fd"]

    fig = go.Figure()
    for metric, color in zip(metrics, colors):
        fig.add_trace(
            go.Bar(
                name=metric,
                x=models,
                y=df_metrics[metric].tolist(),
                marker_color=color,
            )
        )

    fig.update_layout(
        barmode="group",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#0f172a", family="Manrope, Segoe UI, sans-serif"),
        title=dict(text="All Metrics Comparison", font=dict(color="#0f172a", size=16)),
        legend=dict(bgcolor="#ffffff", bordercolor="#e2e8f0", font=dict(color="#334155")),
        xaxis=dict(gridcolor="#e2e8f0", tickfont=dict(color="#334155")),
        yaxis=dict(
            gridcolor="#e2e8f0",
            tickformat=".0%",
            range=[0, 1.1],
            tickfont=dict(color="#334155"),
        ),
        margin=dict(t=50, b=20, l=20, r=20),
        height=380,
    )

    st.plotly_chart(fig, use_container_width=True)
