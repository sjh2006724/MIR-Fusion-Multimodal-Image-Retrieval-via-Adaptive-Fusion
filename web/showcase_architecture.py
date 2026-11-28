"""The online CIR data flow and the separate research reranking path."""

import streamlit as st

from web.common import page_heading


def showcase_architecture():
    page_heading("系统与算法", "从高维特征到检索结果",
                 "离线建库负责高维数据表示与索引。在线请求匹配两个分支，再把名次合成一个排序。")
    st.html(
        '<section class="sc-architecture" aria-label="FashionIQ 组合图像检索流程图">'
        '<div class="sc-offline">'
        '<h2>离线建库</h2>'
        '<div class="sc-offline-flow">'
        '<span>FashionIQ<br><b>按服装类别组织图库</b></span><i aria-hidden="true">→</i>'
        '<span>编码候选图<br><b>局部向量与整体向量</b></span><i aria-hidden="true">→</i>'
        '<span>持久化检索资产<br><b>向量矩阵、ID 映射与 FAISS 索引</b></span>'
        '</div></div>'
        '<div class="sc-down" aria-hidden="true">↓</div>'
        '<div class="sc-flow-input">在线查询 <strong>参考服饰图 + 修改指令 + 目标类别</strong></div>'
        '<div class="sc-down" aria-hidden="true">↓</div>'
        '<div class="sc-branches">'
        '<article class="sc-branch"><p>分支一 · 局部表征</p><h3>CSMCIR MaxSim</h3>'
        '<div>查询生成 <strong>256 维向量</strong>，每张候选图保存 <strong>32 × 256</strong> 个特征值。</div>'
        '<span class="sc-down" aria-hidden="true">↓</span>'
        '<div class="sc-score">逐向量计算内积，取 32 个响应中的最大值</div></article>'
        '<article class="sc-branch"><p>分支二 · 整体表征</p><h3>CLIP4Cir</h3>'
        '<div>Combiner 融合参考图和指令，得到 <strong>640 维查询向量</strong>。候选图各保留一个向量。</div>'
        '<span class="sc-down" aria-hidden="true">↓</span>'
        '<div class="sc-score">计算查询与候选向量的内积，按相似度排序</div></article></div>'
        '<div class="sc-down" aria-hidden="true">↓</div>'
        '<div class="sc-flow-output"><div><p>排序融合</p><h3>等权 RRF</h3>'
        '<span>排除参考图后，各分支名次分别转换为倒数得分，再合并成一条排序。</span></div>'
        '<span class="sc-out-arrow" aria-hidden="true">→</span>'
        '<div><p>工作台结果</p><h3>Top-K</h3>'
        '<span>展示图库照片、分支名次与实测耗时。</span></div></div></section>'
    )
    st.caption("CSMCIR 与 CLIP4Cir 提供已有的编码与匹配基线。项目实现了双路融合、"
               "定额候选并集，以及基于局部响应的 RER 可靠性重排。")
    st.subheader("数据挖掘发生在哪些步骤")
    with st.expander("高维表征与 MaxSim 距离", expanded=True):
        st.latex(r"s_{\mathrm{MaxSim}}(q,d)=\max_{1\leq t\leq 32}\langle q,z_{d,t}\rangle")
        st.markdown("同一商品的局部视觉信息保存在 32 个潜在向量里。MaxSim 用最强响应为商品打分，"
                    "整体向量分支补充款式与全局语义。")
    with st.expander("候选检索与分支名次融合"):
        st.latex(r"s_{\mathrm{RRF}}(d)=\frac{0.5}{60+r_{\mathrm{CSM}}(d)}+\frac{0.5}{60+r_{\mathrm{CLIP4Cir}}(d)}")
        st.markdown("默认工作台对同类图库做精确向量匹配。"
                    "建库也持久化 FAISS Flat 与整体向量 HNSW 索引，供索引加载和可复现实验使用。"
                    "RRF 直接使用各分支的名次，可以合并不同维度和分数尺度的检索结果。")
    with st.expander("离线研究分支：候选并集与可靠性重排"):
        st.html(
            '<div class="sc-study-flow"><span>双路配额取候选</span><i aria-hidden="true">→</i>'
            '<span>按图像 ID 去重、补足固定 K</span><i aria-hidden="true">→</i>'
            '<span>用局部响应与双路一致性修正头部排序</span></div>'
        )
        st.markdown("RER 用局部响应分布和分支重叠作可靠性约束。条件扩展另外把描述拆成子查询，"
                    "比较不同条件能否覆盖互补候选，并通过 CCM 检查同一候选对多个条件的响应是否一致。"
                    "研究分支的结果和运行成本见「实验结果」。")
    with st.expander("跨类别样式模式"):
        st.markdown("从框选区域提取指定配色、纹理或外观线索，再按目标对象类别筛选候选。"
                    "对支持校准的图库，ACBR-ALM 使用目标区域绑定和属性感知的局部匹配。"
                    "FashionIQ 的同类别结果只用于评价上方的组合检索流程。")
