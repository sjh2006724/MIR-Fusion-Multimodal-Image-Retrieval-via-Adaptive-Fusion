"""Display frozen BPL research results in the existing experiments page."""

import pandas as pd
import streamlit as st

from config import ROOT
from cuelens.cir_bpl.actions import BASE, SIMPLE
from cuelens.cir_bpl.learn import ACTION, LINEAR
from cuelens.cir_bpl.study import MAIN
from utils.cache import read_json
from web.cir_experiments import demo_data, photo
from web.cir_widgets import table, paired_table
from web.common import page_heading

BPL_EDITION = "BPL · P2 研究"
LABEL = {"dev":"开发 · 90", "check":"历史校验 · 75", "historical":"历史回归 · 330"}
KIND = {"recovered10":"进入前十","recovered50":"进入前五十","protected_vs_simple":"保护原前十",
        "lost":"动作造成命中损失","rejected_beneficial":"拒绝了可恢复命中的动作"}


def receipt(settings):
    for path in (settings.results/"cuelens-cir-bpl/research.json",ROOT/"reports/cir-bpl/research.json"):
        if path.is_file():
            return read_json(path)
    return None


def experiments(settings):
    report = receipt(settings)
    if not report:
        return
    page_heading("FashionIQ · BPL 研究","边界感知偏好学习","固定 CSMCIR Top-100，学习是否将候选插入前十或前五十")
    frozen = report["frozen"]
    if not frozen["independent_holdout_authorized"]:
        st.info("BPL 未通过开发与校验门控。此页展示研究结果，检索仍采用既有默认方法。")
    role = st.selectbox("评估范围",tuple(LABEL),format_func=LABEL.get,key="bpl-role")
    metrics = report["e1-metrics"][role]
    for col,name in zip(st.columns(4),(BASE,SIMPLE,LINEAR,ACTION),strict=True):
        col.metric(name,f"{metrics[name]['M']:.2%}")
    st.caption("M 为三类宏平均 R@10 与 R@50 的均值。历史回归用于诊断。")
    with st.expander("E0 · Qwen 互补与边界动作 Oracle",expanded=True):
        e0 = report["e0-oracle"]["test" if role=="historical" else role]
        table(e0)
        n = report["training-audit"]["roles"]["train"]
        distribution = report["train_counts"]["full"]
        st.caption(f"训练储备 {n['n']} 条，{n['nonzero_distinct_queries']} 条可产生非零收益。"
                   f"去重动作包含正收益 {distribution['1']}、零收益 {distribution['0']}、负收益 {distribution['-1']}。")
    with st.expander("E1 与 E6 · 同池排序和配对比较"):
        table({name:metrics[name] for name in MAIN})
        paired_table(report["e6-paired"][role])
    with st.expander("E2 与 E4 · 特征消融和动作触发"):
        rows = [{"配置":k,"M":r["metrics"]["M"],"触发率":r["action_behavior"]["trigger_rate"],
                 "正收益":r["action_behavior"]["positive"],"损失":r["action_behavior"]["negative"]}
                for k,r in report["e2-ablation"].items()]
        frame = pd.DataFrame(rows)
        st.caption("不同特征和门控仅在开发组选择。风险来自官方目标的边界命中变化。")
        st.scatter_chart(frame,x="触发率",y="M",color="配置")
        st.dataframe(frame,hide_index=True)
        seen = report["e4-decisions"][role]
        st.caption(f"选定配置在本组执行 {seen['actions']} 次，正收益／零收益／负收益为 "
                   f"{seen['positive']}／{seen['neutral']}／{seen['negative']}。")
    with st.expander("E3 · 边界命中保留与新增",expanded=True):
        reference = st.radio("参照排序",(BASE,SIMPLE),horizontal=True,key="bpl-retention-reference")
        st.dataframe(pd.DataFrame([{"K":k,**r} for k,r in report["e3-boundaries"][role][reference].items()]),hide_index=True)
    with st.expander("E5 · 自动案例"):
        examples = report["e5-cases"][role]
        st.caption(" · ".join(f"{KIND[k]} {v['total']}" for k,v in examples.items()))
        cases = {(k,row["id"]):row for k,value in examples.items() for row in value["examples"]}
        if cases:
            key = st.selectbox("查看动作",tuple(cases),format_func=lambda item:f"{KIND[item[0]]} · {item[1]}",
                                key="bpl-case")
            row = cases[key]
            st.markdown(f"**原始指令**  {row['edit']}")
            data = demo_data(settings)
            left,right = st.columns(2)
            left.html(photo(data,row["reference"],"参考图"))
            right.html(photo(data,row["official_target"],"官方目标"))
            st.caption(f"完整 Qwen 图文给官方目标的同类图库名次为 #{row['qwen_target_rank']}")
            st.dataframe(pd.DataFrame([{"方法":m,"名次":row["methods"][m]["target_rank"]}
                                       for m in (BASE,SIMPLE,ACTION)]),hide_index=True)
            if row["beneficial_actions"]:
                st.json(row["beneficial_actions"])
    with st.expander("轻量训练与排序成本"):
        cost = report["efficiency"]
        st.caption(f"CPU 分组交叉验证与拟合共 {cost['cv_fit_and_replay_s']:.2f} 秒。"
                   f"选定线性头 {cost['selected_weight_count']} 个分类参数。"
                   f"缓存分数上的额外排序 P95 为 {cost['CPU_cached_historical_330']['total_added_ms']['p95']:.3f} ms。")
        st.dataframe(pd.DataFrame(cost["CPU_cached_historical_330"]).T)
