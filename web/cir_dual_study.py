"""Views for the current dual-encoder study, backed by its run receipts."""

import pandas as pd
import streamlit as st

from cuelens.cir_dual.live import BASE, FASHION, QWEN
from cuelens.cir_dual.protocol import RELEASE, output
from utils.cache import read_json
from web.cir_experiments import demo_data, photo, replay as phase11_replay
from web.cir_widgets import CATEGORY, paired_table, table
from web.common import page_heading


def report(settings, name):
    path = output(settings) / f"{name}.json"
    if path.is_file():
        return read_json(path)
    if (RELEASE / "e1.json").is_file():
        packed = RELEASE / f"{name}.json"
        if packed.is_file():
            return read_json(packed)
    return None


METHODS = (BASE, FASHION, QWEN)
LATEST = "本轮 · ACM / ICR"
ARCHIVE = "Phase 11 归档"


def show_latest(settings, label, *, key):
    return bool(report(settings, "e1")) and st.radio(
        label, (LATEST, ARCHIVE), horizontal=True, key=key
    ) == LATEST


def summary(settings, e1=None):
    e1 = e1 if e1 is not None else report(settings, "e1")
    if not e1:
        return False
    stats = e1["methods"]
    st.caption(f"{e1['n']} 条 FashionIQ 独立留出查询 · 同类完整图库 · M 为 R@10 与 R@50 的宏平均")
    for column, method in zip(st.columns(3), METHODS, strict=True):
        row = stats[method]
        delta = 100 * (row["M"] - stats[BASE]["M"])
        column.metric(
            method, f"{row['M']:.2%}",
            delta=f"{delta:+.2f} 个百分点 vs CSMCIR" if method != BASE else None,
        )
    e7 = report(settings, "e7")
    if e7 and all(pair["primary"]["primary_interval_97.5_M"][0] <= 0 <= pair["primary"]["primary_interval_97.5_M"][1]
                  for pair in e7["pairs"]):
        st.caption("两条新路线相对 CSMCIR 的主指标配对区间均跨过 0。工作台继续默认使用等权 RRF。")
    e5 = report(settings, "e5")
    if e5:
        controls = e5["same_qwen_gallery"]
        lift = 100 * e5["full_vs_text"]["delta"]["M"]
        st.markdown(
            f"**参考图的作用** · 同一 Qwen 模型和图库上，"
            f"{e5['n']} 条查询的 M 从纯文字 {controls['Qwen · text']['M']:.2%} "
            f"升至图文组合 {controls['Qwen · full']['M']:.2%}，提升 {lift:.2f} 个百分点。"
        )
    return True


def overview(settings, experiments_page=None):
    e1 = report(settings, "e1")
    if not e1:
        return
    st.subheader("本轮实验 · ACM 与 ICR")
    summary(settings, e1)
    if experiments_page:
        st.page_link(experiments_page, label="查看本轮 E1–E7", icon=":material/bar_chart:")


def replay(settings, *, show_text_control=True):
    if not show_latest(settings, "回放版本", key="dual-replay-edition"):
        phase11_replay(settings, show_text_control=show_text_control)
        return
    page_heading("FashionIQ · 本轮 E7", "同一张参考图，三种排序结果",
                 "查看同一参考图和修改指令下，三个方法的前 3 张图与官方目标的完整名次。")
    e7 = report(settings, "e7")
    examples = report(settings, "examples") or report(settings, "evaluation-rows")
    if not e7 or not examples:
        st.info("本轮回放需要 E7 报告和逐查询示例。主结果可在实验页查看。")
        return
    titles = {}
    for pair in e7["pairs"]:
        for key, description in (("example_first_gain", "进入前十"), ("example_first_loss", "跌出前十")):
            if case_id := pair[key]:
                titles.setdefault(case_id, f"{pair['method']} · {description} · {case_id}")
    by_id = {row["id"]: row for row in examples}
    options = tuple(case_id for case_id in titles if case_id in by_id)
    if not options:
        st.info("本轮报告没有可回放的进出前十案例。")
        return
    case_id = st.selectbox("选择真实案例", options, format_func=titles.get, key="dual-replay-case")
    row = by_id[case_id]
    data = demo_data(settings)
    if data is None:
        st.caption("本地缺少 FashionIQ 图片，仍可查看原始指令、图片 ID 和官方目标名次。")
    with st.container(border=True):
        st.caption(CATEGORY[row["category"]])
        st.markdown(f"**修改指令**　{row['edit']}")
        st.html('<div class="replay-inputs">'
                + photo(data, row["reference"], f"参考图 · {row['reference']}")
                + photo(data, row["target"], f"官方目标 · {row['target']}") + '</div>')
    baseline_rank = row["methods"][BASE]["target_rank"]
    for column, method in zip(st.columns(3), METHODS, strict=True):
        result = row["methods"][method]
        rank = result["target_rank"]
        delta = baseline_rank - rank
        with column, st.container(border=True):
            st.markdown(f"**{method}**")
            st.metric(
                "官方目标名次", f"#{rank:,}",
                delta=f"{delta:+d} 位 vs CSMCIR" if method != BASE else None,
            )
            items = "".join(
                photo(data, image_id, f"第 {i} 名 · {image_id}" + (" · 官方目标" if image_id == row["target"] else ""))
                for i, image_id in enumerate(result["top10"][:3], 1)
            )
            st.html(f'<div class="replay-results">{items}</div>')
    st.caption("案例取自本轮配对统计中首次进出前十的查询。各组均回放冻结结果。")


def experiments(settings):
    e1 = report(settings, "e1")
    if not e1:
        st.info("本轮冻结评价结果尚未就绪。")
        return
    st.subheader("E1 · 独立留出检索质量")
    summary(settings, e1)
    stats = e1["methods"]
    chart = pd.DataFrame({method: {
        label: stats[method][key] for label, key in (("R@10", "r10"), ("R@50", "r50"), ("M", "M"))
    } for method in METHODS})
    st.bar_chart(chart, stack=False, y_label="宏平均命中率")
    with st.expander("查看宏平均与各类别完整指标"):
        category = st.selectbox("图库类别", ("宏平均", *CATEGORY), format_func=lambda key: CATEGORY.get(key, key),
                                key="dual-quality-category")
        table(stats, by_category=None if category == "宏平均" else category)
    e2 = report(settings, "e2")
    e3 = report(settings, "e3")
    e4 = report(settings, "e4")
    e5 = report(settings, "e5")
    e6 = report(settings, "e6")
    e7 = report(settings, "e7")
    with st.expander("E2 · 同模型消融"):
        if e2:
            table(e2["methods"])
            paired_table(e2["pairs"])
    with st.expander("E3 · 同预算候选覆盖"):
        if e3:
            st.dataframe(pd.DataFrame([
                {"K": int(k), "方法": name, "目标覆盖": f"{row['covered']:.2%}",
                 "来自主干窗口外的目标": row["auxiliary_only"], "R@10": f"{row['rank_metrics']['r10']:.2%}"}
                for k, methods in e3["coverage"].items() for name, row in methods.items()
            ]), hide_index=True)
    with st.expander("E4 · 不同修改类型"):
        if e4:
            st.dataframe(pd.DataFrame([
                {"修改组": group, "方法": name, "样本量": row["n"], "M": f"{row['M']:.2%}"}
                for group, methods in e4["traits"].items() for name, row in methods.items() if row["n"]
            ]), hide_index=True)
    with st.expander("E5 · 参考图和指令的作用"):
        if e5:
            st.caption("改图、改指令后按前十名的重合数衡量变化。下表的只换输入模态对照复用 Qwen 和相同图库，按原官方目标评价。")
            table(e5["same_qwen_gallery"])
            paired_table([e5["full_vs_text"]])
            st.dataframe(pd.DataFrame([
                {"方法": name, "对照": {"alternate":"换图", "reverse":"反转方向", "text":"仅文字语义对照"}[contrast],
                 "配对数": row["n"], "平均前十重合数": row["mean_top10_shared"]}
                for name, stats in e5["methods"].items() for contrast, row in stats["sensitivity"].items()
            ]), hide_index=True)
        else:
            st.caption("配对输入对照正在准备。")
    with st.expander("E6 · 在线延迟和离线成本"):
        if e6:
            st.dataframe(pd.DataFrame([
                {"方法": row["method"], "主干设备": row["base_device"], "辅助设备": row["auxiliary_device"],
                 "请求 P50 / P95 (ms)": f"{row['requests']['request_ms']['p50']:.0f} / {row['requests']['request_ms']['p95']:.0f}",
                 "冷启动 (ms)": round(row["cold_start_ms"]),
                 "峰值显存 (MiB)": round(row["peak_cuda_bytes"]/1024**2),
                 "图库向量 (MiB)": round((row["base_gallery"]["vectors_bytes"] +
                                          (row["auxiliary_gallery"] or {}).get("vectors_bytes", 0))/1024**2, 1)}
                for row in e6["profiles"].values()
            ]), hide_index=True)
        else:
            st.caption("在线计时尚未齐备。")
    with st.expander("E7 · 配对差值与成功／失败案例"):
        if e7:
            paired_table([p[key] for p in e7["pairs"] for key in ("primary", "matched")])
            query_ids = list(dict.fromkeys(p[key] for p in e7["pairs"]
                                          for key in ("example_first_gain", "example_first_loss") if p[key]))
            source = report(settings,"evaluation-rows") or report(settings,"examples")
            if source:
                for r in source:
                    if r["id"] in query_ids:
                        st.markdown(f"**{r['id']}** · {r['edit']}")
                        st.caption(" · ".join(f"{m} 第 {r['methods'][m]['target_rank']} 名" for m in (BASE,FASHION,QWEN)))
