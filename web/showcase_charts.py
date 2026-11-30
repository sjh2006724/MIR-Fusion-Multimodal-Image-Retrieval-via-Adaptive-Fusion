"""Editorial charts for the existing frozen evaluation results."""

import plotly.graph_objects as go
import streamlit as st


INK = "#222420"
ORANGE = "#FF9F1C"
TEAL = "#087970"
MINT = "#9FDAC8"
GRID = "#D4DACF"
FONT = "Segoe UI, Microsoft YaHei, sans-serif"


def research_chart(rows, labels, *, dark=False):
    """Plot the supplied recall metrics on one fixed scale, with direct labels."""
    foreground = "#F8F6EF" if dark else INK
    guide = "#526761" if dark else GRID
    palette = (ORANGE, MINT if dark else TEAL, "#77BEC6", "#9A927E")
    fig = go.Figure()
    if len(labels) == 1:
        metric_key, metric_label = next(iter(labels.items()))
        methods = list(rows)
        values = [rows[method][metric_key] for method in methods]
        colors = [palette[index % len(palette)] for index in range(len(methods))]
        fig.add_trace(go.Bar(
            x=values,
            y=methods,
            orientation="h",
            marker_color=colors,
            text=[f"{value:.2%}" for value in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y} · %{text}<extra></extra>",
        ))
        fig.update_xaxes(range=[0, 1], tickformat=".0%", dtick=.2, title=metric_label)
        fig.update_yaxes(autorange="reversed", automargin=True)
        height = max(260, len(methods) * 58 + 100)
        right_margin = 74
    else:
        for (method, values), color in zip(rows.items(), palette, strict=False):
            fig.add_trace(go.Scatter(
                x=[values[key] for key in labels], y=list(labels.values()), name=method,
                mode="markers+text", marker=dict(size=11, color=color, line=dict(width=1, color=foreground)),
                text=[f"{values[key]:.2%}" for key in labels], textposition="middle right",
                hovertemplate="%{y} · %{text}<extra>%{fullData.name}</extra>",
                cliponaxis=False,
            ))
        fig.update_xaxes(range=[0, 1], tickformat=".0%", dtick=.2)
        fig.update_yaxes(autorange="reversed", showgrid=True, gridcolor=guide, automargin=True, fixedrange=True)
        height = 148 + 43 * len(labels) * len(rows)
        right_margin = 55
    fig.update_layout(
        height=height, margin=dict(l=8, r=right_margin, t=42, b=45),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=13, color=foreground),
        bargap=.42,
        legend=dict(orientation="h", x=0, y=1.06, yanchor="bottom", font=dict(size=12)),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=GRID, font_color=INK),
    )
    fig.update_xaxes(showgrid=True, gridcolor=guide, zeroline=False, fixedrange=True)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
