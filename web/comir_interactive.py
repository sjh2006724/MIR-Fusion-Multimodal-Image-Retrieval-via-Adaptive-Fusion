"""Interactive dual-space PCA, BPL decision theater and retrieval replay."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from cuelens.cir.dataset import Query
from cuelens.cir_bpl.actions import BASE, SIMPLE, hit_score
from cuelens.comir.runtime import COMIR, QWEN, explain, frozen_policy, output
from .comir_common import (BRAND_NAME, READY, chart, engine, heading, image_cards,
                           method_name, numpy_file, rank, sample, selected_id)


def run_explain(blob, **settings):
    return explain(blob["query"],blob["ids"],blob["csm"],blob["qwen"],frozen_policy(),**settings)


def ranks(ctx, final):
    return {BASE:ctx.base,QWEN:ctx.qwen,SIMPLE:ctx.fused,COMIR:final}


def input_view(data, meta, blob):
    q = blob["query"]
    target = meta["row"]["target"] if meta["row"] else None
    if blob.get("uploaded_image") is not None:
        st.image(blob["uploaded_image"],width=190,caption="上传参考图")
    elif q.reference_id:
        image_cards(data,[q.reference_id,*([target] if target else [])],
                    ["参考图",*(["官方目标 · 仅用于评价"] if target else [])])
    st.write(q.edit)


def _space(coords, vector, index, selected, target, near, title):
    fig = go.Figure()
    fig.add_scattergl(x=coords[:,0],y=coords[:,1],mode="markers",name="图库",
                      customdata=index,marker=dict(size=4,color="#92b6b2",opacity=.42),
                      hovertemplate="%{customdata}<extra></extra>")
    for indexes,label,color,symbol,size in ((near,"真实 Top-10","#ff9f1c","circle",9),
                               (np.flatnonzero(index==target),"官方目标","#068a63","diamond",13),
                               (np.flatnonzero(index==selected),"当前图片","#e65348","circle-open",17)):
        if len(indexes):
            fig.add_scattergl(x=coords[indexes,0],y=coords[indexes,1],mode="markers",name=label,
                              customdata=index[indexes],marker=dict(size=size,color=color,symbol=symbol),
                              hovertemplate="%{customdata}<extra></extra>")
    fig.add_scattergl(x=[vector[0]],y=[vector[1]],mode="markers",name="查询",
                      marker=dict(size=13,color="#235eaa",symbol="x"),hoverinfo="skip")
    fig.update_layout(title=title,height=450,xaxis_title="PC1",yaxis_title="PC2",legend=dict(orientation="h",y=-.22))
    return fig


def explorer(settings):
    heading("双语义空间探索器","每个空间独立拟合 PCA。散点的二维距离仅用于展示，实际排名来自原始高维匹配。")
    data,meta,blob = sample(settings,"comir-explorer-case")
    if blob is None:
        return
    q = blob["query"]
    source = blob
    path = output(settings)/"pca"/f"{q.category}.npz"
    if not path.is_file():
        st.info(READY)
        return
    uid = f"{q.id}-{q.category}"
    draft = st.text_input("固定参考图，修改文字",q.edit,key=f"comir-expl-text-{uid}")
    if st.button("重新编码并查看空间变化",disabled=(not draft.strip() or data is None)):
        try:
            im = source.get("uploaded_image")
            if im is None:
                im = data.image(q.reference_id)
            changed = Query(q.id,q.category,q.reference_id,(draft.strip(),""))
            with st.spinner("重新运行双模型查询…"):
                blob = engine(settings).search(changed,im,COMIR)
            st.session_state["comir-explorer-edit"] = (uid,q.edit,draft,blob)
        except (OSError,ValueError,RuntimeError,ImportError,KeyError) as exc:
            st.error(str(exc))
    trial = st.session_state.get("comir-explorer-edit")
    counterfactual = bool(trial and trial[:3]==(uid,q.edit,draft))
    if counterfactual:
        blob = trial[3]
        st.caption("正在展示修改后的查询。此输入没有官方目标。")
    projection = numpy_file(path)
    ids = blob["ids"]
    if not np.array_equal(projection["ids"],ids):
        st.error("投影图库与当前模型图库不同，请重新生成投影。")
        return
    ctx,final,_,_,_ = run_explain(blob)
    target = meta["row"]["target"] if meta["row"] and not counterfactual else None
    point_key = f"comir-point-{uid}"
    if st.session_state.get(point_key) not in ids:
        st.session_state[point_key] = target or str(ids[final[0]])
    selected = st.session_state[point_key]
    events = []
    for col,prefix,order,title in zip(st.columns(2),("csm","qwen"),(ctx.base,ctx.qwen),
                   ("CSMCIR · 32 向量取均值后 PCA","Qwen · 2048 维 PCA"),strict=True):
        xy = (blob[f"{prefix}_vector"]-projection[f"{prefix}_mean"]) @ projection[f"{prefix}_axes"]
        fig = _space(projection[f"{prefix}_xy"],xy,ids,selected,target,order[:10],title)
        with col:
            events.append(selected_id(chart(fig,key=f"{prefix}-{uid}",selectable=True)))
    previous = st.session_state.get(f"{point_key}-events",[])
    for j,iid in enumerate(events):
        if isinstance(iid,str) and iid in ids and (j>=len(previous) or iid!=previous[j]) and iid!=selected:
            st.session_state[point_key] = iid
            st.session_state[f"{point_key}-events"] = events
            st.rerun()
    st.session_state[f"{point_key}-events"] = events
    options = [selected,*[str(i) for i in ids[final[:15]] if i!=selected]]
    chosen = st.selectbox("查看候选",options,key=f"comir-candidate-{uid}-{selected}")
    if chosen != selected:
        st.session_state[point_key] = chosen
        st.rerun()
    i = int(np.flatnonzero(ids==selected)[0])
    a,b = st.columns([1,3])
    with a:
        image_cards(data,[selected],[selected])
    with b:
        st.dataframe([{"方法":name,"真实匹配分数":float(blob[key][i]),"原始排名":rank(ids,order,selected)}
                      for name,key,order in ((BASE,"csm",ctx.base),(QWEN,"qwen",ctx.qwen))],
                     hide_index=True,width="stretch")
        if counterfactual:
            initial,_,_,_,_ = run_explain(source)
            for name,first,second in ((BASE,initial.base,ctx.base),(QWEN,initial.qwen,ctx.qwen)):
                n = len(set(first[:10]) & set(second[:10]))
                st.caption(f"{name} · 更改前后 Top-10 重合 {n}/10")
    st.caption("CSMCIR 每张图在真正搜索时仍使用 32 个独立向量计算 MaxSim。投影使用均值池化，只展示图库概貌。")


def _movement(blob, before, after, chosen, *, key):
    ids = blob["ids"]
    if not chosen:
        st.info("本次没有执行提升，候选维持简单融合排序。")
        return
    lo = max(1,chosen.boundary-1)
    hi = min(len(before),chosen.boundary+3)
    challengers = list(dict.fromkeys([*before[lo-1:hi],chosen.candidate]))
    labels = [str(ids[i]) for i in challengers]
    y = list(range(len(labels)))
    def lane(order):
        return [rank(ids,order,label) for label in labels]
    initial,final = lane(before),lane(after)
    def dots(x):
        return go.Scatter(x=x,y=y,mode="markers",text=labels,marker=dict(size=13,
                          color=["#ff9f1c" if i==chosen.candidate else "#2ebbad" for i in challengers]),
                          hovertemplate="%{text} · 第 %{x} 名<extra></extra>")
    frames = [go.Frame(name=f"{n}",data=[dots(np.asarray(initial)+(np.asarray(final)-initial)*n/12)])
              for n in range(13)]
    fig = go.Figure(data=[dots(initial)],frames=frames)
    fig.add_vline(x=chosen.boundary,line_dash="dot",line_color="#235eaa")
    fig.update_layout(height=270,xaxis_title="真实排名",xaxis_range=[min(initial+final)-1,max(initial+final)+1],
                      yaxis=dict(tickvals=y,ticktext=labels),
                      updatemenus=[dict(type="buttons",buttons=[dict(label="播放排名移动",method="animate",
                          args=[None,{"frame":{"duration":85,"redraw":False},"fromcurrent":False}])])])
    chart(fig,key=key)


def theater(settings):
    heading("偏好学习决策剧场","根据原始分数重算候选动作。BPL 每次最多把一张候选图片提升到第 10 或第 50 名。")
    data,meta,blob = sample(settings,"comir-theater-case")
    if blob is None:
        return
    policy = frozen_policy()
    a,b,c = st.columns(3)
    alpha = a.slider("Qwen 融合权重 α",0.,.5,.15,.01)
    utility = b.slider("最低预计收益",-.05,.20,float(policy[-2]),.005)
    risk = c.slider("最高负收益概率",0.,.5,float(policy[-1]),.01)
    if (alpha,utility,risk)!=(.15,*policy[-2:]):
        st.warning("探索参数已改变。此视图仅描述当前查询的重算结果。")
    ctx,after,chosen,actions,_ = explain(blob["query"],blob["ids"],blob["csm"],blob["qwen"],policy,
                                        alpha=alpha,utility=utility,risk=risk)
    input_view(data,meta,blob)
    order = ranks(ctx,after)
    if meta["row"]:
        target = meta["row"]["target"]
        before_rank = rank(blob["ids"],ctx.fused,target)
        after_rank = rank(blob["ids"],after,target)
        st.metric("官方目标排名",f"{before_rank} → {after_rank}",f"实际 ΔM {hit_score(after_rank)-hit_score(before_rank):+.2f}")
    else:
        st.caption("当前用户查询只有预测概率与排序结果。")
    ids = blob["ids"]
    reasons = {"qualified":"通过门槛","negative_risk":"超过风险限制","utility_below_floor":"预计收益低于门槛"}
    actual_target = meta["row"]["target"] if meta["row"] else None
    actions_table = [{"挑战图片":v["id"],"边界原图":v["anchor"],"CSMCIR":v["csm_rank"],"Qwen":v["qwen_rank"],
                   "融合排名":v["before"],"动作边界":v["boundary"],"P(+)":v["probability_positive"],
                   "P(0)":v["probability_zero"],"P(−)":v["probability_negative"],"收益":v["utility"],
                   "决策":"选中" if v["selected"] else reasons[v["reason"]]} for v in actions]
    if actual_target:
        current_rank = rank(ids,ctx.fused,actual_target)
        for item,v in zip(actions_table,actions,strict=True):
            candidate_rank = v["boundary"] if v["id"]==actual_target else current_rank+int(v["boundary"]<=current_rank<v["before"])
            item["若执行的实际 ΔM"] = hit_score(candidate_rank)-hit_score(current_rank)
    st.dataframe(actions_table,hide_index=True,width="stretch")
    if not actions:
        st.caption("当前查询没有满足候选生成条件的边界挑战者。")
    else:
        aid = st.selectbox("查看挑战者与边界候选",range(len(actions)),
                           format_func=lambda i:f"{actions[i]['id']} · 争取第 {actions[i]['boundary']} 名")
        record = actions[aid]
        image_cards(data,[record["id"],record["anchor"]],["挑战者","边界候选"])
        st.caption(f"主干校准分差 {record['csm_delta']:+.3f} · Qwen 校准分差 {record['qwen_delta']:+.3f} · "
                   f"两路 Top-10 重合 {record['overlap10']:.0%}。")
    depth = st.radio("查看排名范围",(10,50),horizontal=True)
    _rank_table(blob,order,depth)
    if st.button("Execute BPL",type="primary"):
        _movement(blob,ctx.fused,after,chosen,key="comir-decision-animation")


def _rank_table(blob, orders, head):
    ids = blob["ids"]
    rows = [{"排名":j,**{method_name(name):str(ids[order[j-1]]) for name,order in orders.items()}}
            for j in range(1,min(head,len(ids))+1)]
    st.dataframe(rows,hide_index=True,width="stretch")


STEPS = ("输入","两路查询编码","CSMCIR MaxSim","Qwen 语义匹配","双空间融合","BPL 决策","最终结果")


def replay(settings):
    heading("全过程检索回放","按阶段查看真实查询、候选和在线计时。")
    if st.radio("回放来源",(BRAND_NAME,"历史双模型回放"),horizontal=True)=="历史双模型回放":
        from web.cir_dual_study import replay as history
        history(settings,show_text_control=False)
        return
    data,meta,blob = sample(settings,"comir-replay-case")
    if blob is None:
        return
    stage = st.select_slider("检索阶段",options=STEPS,format_func=lambda value:f"{STEPS.index(value)+1}. {value}")
    index = STEPS.index(stage)
    timing = meta["timing"]
    ctx,final,chosen,actions,_ = run_explain(blob)
    ids = blob["ids"]
    if index==0:
        input_view(data,meta,blob)
    elif index==1:
        st.dataframe([{"模型":name,"查询形状":str(blob[f"{k}_vector"].shape),
                       "向量范数":float(np.linalg.norm(blob[f"{k}_vector"])),
                       "编码 ms":timing[f"{k}_encode_ms"]} for name,k in ((BASE,"csm"),(QWEN,"qwen"))],
                     hide_index=True,width="stretch")
    elif index in (2,3,4,6):
        name,key,order,total = {
            2:(BASE,"csm",ctx.base,timing["csm_match_ms"]),
            3:(QWEN,"qwen",ctx.qwen,timing["qwen_match_ms"]),
            4:(SIMPLE,None,ctx.fused,timing["fusion_ms"]),
            6:(COMIR,None,final,meta["elapsed_ms"]),
        }[index]
        st.metric(f"{method_name(name)} · {'请求总计' if index==6 else '阶段耗时'}",f"{total:.3f} ms")
        if index==6 and meta.get("online_target_ranks"):
            recorded = meta["row"]["methods"]
            st.dataframe([{"方法":method_name(m),"回放实测":r,"历史缓存":recorded[m]["target_rank"]}
                          for m,r in meta["online_target_ranks"].items()],hide_index=True,width="stretch")
        st.caption(f"完整排名 {len(order):,} 张 · 允许融合重排前 {len(ctx.pool)} 张")
        image_cards(data,ids[order[:5]])
        st.dataframe([{"排名":j,"图片":str(ids[i]),"MaxSim":float(blob["csm"][i]),
                       "Qwen 点积":float(blob["qwen"][i]),"校准融合分":float(ctx.bz[i]+.15*ctx.qz[i])}
                      for j,i in enumerate(order[:10],1)],hide_index=True,width="stretch")
    else:
        st.metric("BPL 候选特征与决策",f"{timing['bpl_ms']:.3f} ms")
        if "feature_calculation_ms" in timing:
            st.caption(f"动作生成 {timing['action_generation_ms']:.3f} ms · 特征计算 {timing['feature_calculation_ms']:.3f} ms · "
                       f"预测与插入 {timing['predict_decide_insert_ms']:.3f} ms")
        st.caption(f"评估 {len(actions)} 个候选动作 · {'执行一次提升' if chosen else '保留原序'}")
        st.dataframe(actions,hide_index=True,width="stretch")
        _movement(blob,ctx.fused,final,chosen,key="comir-replay-motion")