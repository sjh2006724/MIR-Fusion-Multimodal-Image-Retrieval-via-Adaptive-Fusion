"""Render SER as a research comparison alongside the frozen dual-model studies."""

import pandas as pd
import streamlit as st

from config import ROOT
from cuelens.cir_ser.evidence import BASE, FULL
from cuelens.cir_ser.p1 import F, Q, SIMPLE
from utils.cache import read_json
from web.bpl_research import BPL_EDITION, receipt as bpl_receipt
from web.cir_dual_study import ARCHIVE, LATEST, report as dual_report
from web.cir_experiments import demo_data, photo
from web.cir_widgets import table
from web.common import page_heading

RESEARCH = "SER · P0–P1 研究"

ROLE = {"dev":"开发 · 90", "check":"历史校验 · 75", "historical":"历史回归 · 330"}
KINDS = {"gain_top10":"进入前十", "outside100_to50":"跨池进入前五十",
         "protected_vs_simple":"保住原前十", "lost_top10":"跌出前十", "gain_top1":"升到榜首",
         "lost_top1":"失去榜首", "rescue_blocked":"跨池挑战被拒绝"}


def receipt(settings):
    local = settings.results / "cuelens-cir-ser" / "research.json"
    packed = ROOT / "reports" / "cir-ser" / "research.json"
    if local.is_file():
        return read_json(local)
    if packed.is_file():
        return read_json(packed)
    return None


def edition(settings, key):
    options = [BPL_EDITION] if bpl_receipt(settings) else []
    if receipt(settings):
        options.append(RESEARCH)
    if dual_report(settings, "e1"):
        options.append(LATEST)
    options.append(ARCHIVE)
    return st.radio("实验记录", options, horizontal=True, key=key) if len(options)>1 else options[0]


def experiments(settings):
    report = receipt(settings)
    if not report:
        return
    page_heading("FashionIQ · SER 研究", "选择性候选提升", "现有图向量与查询缓存，开发和历史回归")
    frozen = report["frozen"]
    if not frozen["adoption"][Q]:
        st.info("SER-F 在 P0 停止，SER-Q 未通过开发与校验门控。在线工作台继续使用原默认方法。")
    selected = frozen["selected_research_profile"]
    profile = st.selectbox("重排方案", (selected, frozen["selected_rescue"]),
                           format_func=lambda name:"SER-Local" if name.startswith("local") else "SER-Rescue")
    scope = st.selectbox("评估范围", tuple(ROLE), format_func=ROLE.get, index=2, key="ser-role")
    current = report["p1"][scope][profile]
    stats = current["metrics"]
    for column,key,label in zip(st.columns(3),(BASE,Q,SIMPLE),("CSMCIR M","SER-Q M","同池简单融合 M"),strict=True):
        column.metric(label, f"{stats[key]['M']:.2%}")
    st.caption("历史 330 条参与过诊断，指标仅用于回归。SER-F 的行是 CSMCIR 回退，表示 P0 停止。")
    table({BASE:stats[BASE], F:stats[F], Q:stats[Q], SIMPLE:stats[SIMPLE]})
    with st.expander("P0 · 独立分支与等预算互补", expanded=True):
        role = "test" if scope=="historical" else scope
        rows = []
        for method, roles in report["p0"].items():
            row = roles[role]
            rows.append({"辅助证据":method, "可用查询":row["metrics"]["eligible_queries"],
                         "分支 R@10":f"{row['metrics']['r10']:.2%}", "仅辅助命中前十":row["hits10"]["aux_only"],
                         "Oracle M 增量（百分点）":round(100*row["oracle_delta_M"],2),
                         "主干前 100 覆盖":f"{row['base_window']['100']:.2%}",
                         "候选并集覆盖":f"{row['pools']['union']['candidate_coverage']:.2%}",
                         "90/10 等预算覆盖":f"{row['pools']['0.1']['candidate_coverage']:.2%}",
                         "80/20 等预算覆盖":f"{row['pools']['0.2']['candidate_coverage']:.2%}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("Oracle 按官方目标从两个分支取最佳名次，用于诊断理论空间。FashionSigLIP 行衡量绝对属性匹配。")
    with st.expander("P1 · 命中保留与候选救回", expanded=True):
        b = current["behavior"]
        st.dataframe(pd.DataFrame([{"K":int(k),"原命中":r["baseline_hits"],"保留":r["retained"],
                                    "新增":r["gained"],"损失":r["lost"],"最终命中":r["ser_hits"]}
                                    for k,r in b["by_k"].items()]),hide_index=True)
        st.caption(f"{b['triggered']}/{b['queries']} 条触发 · {b['promotions']} 次提升 · "
                   f"池外目标提出 {b['outside100_in_proposed']} 个，实际入池 {b['outside100_in_effective']} 个，"
                   f"进入前五十 {b['outside100_final_top50']} 个。")
    with st.expander("实际案例与拒绝原因"):
        st.caption("案例由历史回归记录自动选择。各组数量：" +
                   " · ".join(f"{KINDS[k]} {n}" for k,n in report["case_counts"].items()))
        cases = report["cases"]
        if cases:
            by_case = {(r["kind"],r["id"]):r for r in cases}
            option = st.selectbox("自动案例", tuple(by_case),
                                  format_func=lambda key:f"{KINDS[key[0]]} · {key[1]}",key="ser-case")
            row = by_case[option]
            st.markdown(f"**原始指令**  {row['edit']}")
            a, b = st.columns(2)
            data = demo_data(settings)
            a.html(photo(data,row["reference"],"参考图"))
            b.html(photo(data,row["target"],"官方目标图"))
            st.caption(f"完整 Qwen 同类排名 #{row['aux_target_rank']}。"
                       f"候选池提出：{'是' if row['target_in_proposed_pool'] else '否'}。")
            st.dataframe(pd.DataFrame([{"方法":name,"官方目标名次":v["target_rank"]}
                                       for name,v in row["methods"].items()]),hide_index=True)
            if row["gates"]:
                st.json(row["gates"])
            else:
                st.caption("目标轨迹：" + row["failure_reason"])
