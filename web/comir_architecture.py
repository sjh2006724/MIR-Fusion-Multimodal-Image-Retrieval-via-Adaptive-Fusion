"""Describe the deployed high-dimensional ranking path."""

import streamlit as st

from .comir_common import heading


def architecture():
    heading("技术架构","两路模型在各自空间完成高维匹配，再用可解释的候选排序把证据合在一起。")
    st.html(
        '<section class="sc-motivation"><h2>查询输入</h2>'
        '<p>参考图片 + 修改文字 → 两路联合编码 → 候选校准融合 → BPL → 最终 Top-K</p></section>'
    )
    left,right = st.columns(2)
    with left,st.container(border=True):
        st.subheader("CSMCIR · 专用组合空间")
        st.write("EVA-G 和 Q-Former 将图文查询编码为一个 256 维向量。每张图库图离线编码成 32 个向量。")
        st.latex(r"s_C(I)=\max_{j=1}^{32} q_C^\top z_{I,j}")
        st.write("在同类完整图库选出 MaxSim 前 100 的候选。")
    with right,st.container(border=True):
        st.subheader("Qwen3-VL-Embedding-2B · 通用空间")
        st.write("任务指令、参考图和修改文字共同产生 2048 维归一化向量。图库图预先独立编码。")
        st.latex(r"s_Q(I)=q_Q^\top u_I")
        st.write("在同类完整图库计算相似度，为基础池提供另一套候选分数和排名。")
    st.markdown("↓")
    with st.container(border=True):
        st.subheader("稳健校准与同池融合")
        st.latex(r"z_m=\operatorname{clip}\left(\frac{s_m-\operatorname{Median}(s_m)}{\max(\operatorname{IQR}(s_m),0.005)},-6,6\right)")
        st.latex(r"S(I)=z_C(I)+0.15\,z_Q(I)")
        st.write("在排除参考图后的同类图库估计校准统计。只重排 CSMCIR Top-100，其后继续使用 CSMCIR 顺序。")
    st.markdown("↓")
    with st.container(border=True):
        st.subheader("BPL · 选择性边界动作")
        st.write("在 Qwen 全库前 20 中找仍位于 CSMCIR Top-100 的挑战者。第 10 与第 50 名两处各生成最多五个动作。")
        st.write("利用官方目标 ID 模拟每次提升对 R@10/50 的影响，训练 25 维、78 参数的三分类偏好模型。")
        st.latex(r"U(a)=g(a)P_+(a)-0.5P_-(a)")
        st.write("只有 U > 0.02 且 P(−) < 0.10 才考虑提升，每条查询至多执行一个动作。官方目标只用于评价。")
        st.caption("BPL 独立门控未通过，演示采用冻结研究配置。")
    st.markdown("↓")
    with st.container(border=True):
        st.subheader("最终 Top-K")
        st.write("有合格动作时把挑战者插入对应边界，其他候选保持相对顺序；否则继续使用简单融合顺序。")
    st.subheader("数据挖掘环节")
    st.dataframe([
        {"方法":"高维表征与近邻检索","系统实现":"双模型独立嵌入；精确 MaxSim 与向量点积；现有 CSMCIR FAISS Flat 索引"},
        {"方法":"稳健标准化与信息融合","系统实现":"每条查询使用 Median/IQR 校准异构证据"},
        {"方法":"基于官方目标的弱监督","系统实现":"构造正、零、负收益动作；按查询分组验证"},
        {"方法":"Learning to Rank","系统实现":"用模型分歧、局部证据与动作特征估计收益和风险"},
    ],hide_index=True,width="stretch")
