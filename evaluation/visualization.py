import pandas as pd
import plotly.express as px

from evaluation.benchmark import KS

COLORS = {"Flat": "#b9b4fc", "IVF-Flat": "#54dfb9", "HNSW": "#f6ae73"}
ORDER = {"算法": list(COLORS), "K": [str(k) for k in KS]}


def parameter_label(row):
    if row["algorithm"] == "IVF-Flat":
        return f"nlist={row['build']['nlist']} · nprobe={row['query']['nprobe']}"
    if row["algorithm"] == "HNSW":
        return (
            f"M={row['build']['m']} · efConstruction={row['build']['ef_construction']}"
            f" · efSearch={row['query']['efSearch']}"
        )
    return "精确搜索"


def _style(fig, height=330):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="#121c2c",
        plot_bgcolor="#121c2c",
        font={"color": "#edf3fc", "family": "Inter, Segoe UI, sans-serif"},
        margin={"l": 32, "r": 24, "t": 35, "b": 40},
        legend={"title_text": "", "orientation": "h", "y": 1.04, "x": 0},
    )
    fig.update_xaxes(gridcolor="#273550")
    fig.update_yaxes(gridcolor="#273550")
    return fig


def recall_chart(rows, metric, name):
    data = pd.DataFrame(
        [{"算法": row["algorithm"], "K": str(k), name: row[f"{metric}_r{k}"]}
         for row in rows for k in KS]
    )
    fig = px.bar(
        data, x="K", y=name, color="算法", barmode="group",
        color_discrete_map=COLORS, category_orders=ORDER,
    )
    fig.update_traces(hovertemplate=f"Recall@%{{x}}<br>{name} %{{y:.1%}}")
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
    return _style(fig)


def latency_chart(rows):
    data = pd.DataFrame(
        [{"算法": row["algorithm"], "统计量": label, "查询延迟（ms）": row[key]}
         for row in rows for label, key in (("平均", "mean_ms"), ("P95", "p95_ms"))]
    )
    fig = px.bar(
        data, x="统计量", y="查询延迟（ms）", color="算法", barmode="group",
        color_discrete_map=COLORS, category_orders=ORDER,
    )
    fig.update_traces(hovertemplate="%{x}<br>%{y:.4f} ms")
    return _style(fig)


def build_chart(rows):
    data = pd.DataFrame([{"算法": row["algorithm"], "构建时间（秒）": row["build_s"]} for row in rows])
    fig = px.bar(data, x="算法", y="构建时间（秒）", color="算法",
                 color_discrete_map=COLORS, category_orders=ORDER)
    fig.update_layout(showlegend=False)
    fig.update_traces(hovertemplate="%{x}<br>%{y:.3f} 秒")
    return _style(fig)


def tradeoff_chart(rows, k, metric, name):
    data = pd.DataFrame(
        [{"算法": row["algorithm"], "参数": parameter_label(row), "平均查询延迟（ms）": row["mean_ms"],
          name: row[f"{metric}_r{k}"]} for row in rows]
    )
    fig = px.scatter(
        data, x="平均查询延迟（ms）", y=name, color="算法", symbol="算法",
        hover_data={"参数": True, name: ":.1%", "平均查询延迟（ms）": ":.4f"},
        color_discrete_map=COLORS, category_orders=ORDER,
    )
    fig.update_traces(marker={"size": 11})
    fig.update_yaxes(tickformat=".0%", range=[max(0, data[name].min() - .08), 1.03])
    return _style(fig, 385)


def sweep_chart(rows, algorithm, k, metric, name):
    parameter = {"IVF-Flat": "nprobe", "HNSW": "efSearch"}[algorithm]
    data = pd.DataFrame(
        [{parameter: r["query"][parameter], name: r[f"{metric}_r{k}"]}
         for r in rows if r["algorithm"] == algorithm]
    ).sort_values(parameter)
    fig = px.line(data, x=parameter, y=name, markers=True, color_discrete_sequence=[COLORS[algorithm]])
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
    return _style(fig, 265)
