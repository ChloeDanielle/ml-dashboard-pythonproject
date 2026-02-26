import plotly.graph_objects as go
import streamlit as st


def render_roc_curves(roc_data: dict, n_classes: int):
    """Render ROC curve chart for all models."""
    st.markdown("#### <i class='bi bi-activity'></i> ROC Curves", unsafe_allow_html=True)

    if not roc_data:
        st.warning("No ROC data available.")
        return

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(color="#94a3b8", dash="dash", width=1),
            name="Random Classifier",
            showlegend=True,
        )
    )

    color_list = ["#0b57d0", "#1d4ed8", "#3b82f6", "#60a5fa", "#93c5fd", "#2563eb"]
    color_iter = iter(color_list)

    for model_name, data in roc_data.items():
        color = next(color_iter, "#1d4ed8")

        if n_classes == 2:
            fpr = data["fpr"]
            tpr = data["tpr"]
            auc = data["auc"]
            fig.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{model_name} (AUC={auc:.3f})",
                    line=dict(color=color, width=2),
                )
            )
        else:
            class_color_iter = iter(["#1d4ed8", "#3b82f6", "#93c5fd"])
            for cls_name, cls_data in data.items():
                cls_color = next(class_color_iter, "#2563eb")
                fig.add_trace(
                    go.Scatter(
                        x=cls_data["fpr"],
                        y=cls_data["tpr"],
                        mode="lines",
                        name=f"{model_name} - {cls_name} (AUC={cls_data['auc']:.3f})",
                        line=dict(color=cls_color, width=1.5, dash="dot"),
                    )
                )

    fig.update_layout(
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#0f172a", family="Manrope, Segoe UI, sans-serif"),
        title=dict(text="ROC Curves Across Models", font=dict(color="#0f172a", size=16)),
        xaxis=dict(
            title="False Positive Rate",
            titlefont=dict(color="#334155"),
            gridcolor="#e2e8f0",
            tickfont=dict(color="#475569"),
            range=[-0.02, 1.02],
        ),
        yaxis=dict(
            title="True Positive Rate",
            titlefont=dict(color="#334155"),
            gridcolor="#e2e8f0",
            tickfont=dict(color="#475569"),
            range=[-0.02, 1.02],
        ),
        legend=dict(bgcolor="#ffffff", bordercolor="#e2e8f0", font=dict(color="#334155", size=11)),
        margin=dict(t=50, b=40, l=40, r=20),
        height=480,
    )

    st.plotly_chart(fig, use_container_width=True)
