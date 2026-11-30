"""Five linked views for the MIR-Fusion Ranking Decision Lab."""

from collections import Counter
from html import escape
from io import BytesIO

import numpy as np
import plotly.graph_objects as go
from PIL import Image, ImageOps
import streamlit as st

from cuelens.cir_bpl.actions import BASE, SIMPLE, hit_score, insert
from cuelens.cir_bpl.data import Scores, output as bpl_output
from cuelens.comir.decision_lab import (DISTRIBUTION, METHODS, PREFERRED, REPORTS, ROLES, TYPES,
                                      Parameters, action_key, contribution, describe, fixed_pair, priority)
from cuelens.comir.runtime import COMIR, QWEN, frozen_policy
from web.cir_experiments import demo_data, photo
from .comir_interactive import _movement
from .comir_common import CATEGORIES, chart, heading, image_cards, live_queries, numpy_file, query_for, read, selected_id
from .decision_figures import (ACTUAL, NAMES, crossover, decision_map, evidence_bars, group,
                               oracle_bars, probabilities, trajectory)

RECOMMENDED = "推荐案例"
REASONS = {"qualified":"通过收益和风险门槛","negative_risk":"预测负收益概率达到风险上限",
           "utility_below_floor":"预计收益未超过阈值"}


@st.cache_resource(show_spinner=False)
def policy_cache():
    return frozen_policy()


@st.cache_resource(show_spinner=False,max_entries=1)
def scores_cache(settings):
    return Scores(settings)


@st.cache_data(show_spinner=False,max_entries=20)
def scores_for(settings, query, role):
    return scores_cache(settings)(query,role)


@st.cache_data(show_spinner=False,max_entries=400)
def thumbnail(path, modified):
    with Image.open(path) as image:
        thumb = ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"),(170,195))
        out = BytesIO()
        thumb.save(out,format="JPEG",quality=81)
    return out.getvalue()


def small_image(data, iid):
    if data is not None:
        try:
            path = data.path(iid)
            return thumbnail(path,path.stat().st_mtime_ns)
        except (OSError, KeyError, ValueError):
            pass
    return None


def case_controls(settings, catalog):
    state = st.session_state
    cases = catalog["cases"]
    pending = state.pop("lab-case-pending",None)
    if pending:
        case,kind,action = pending
        state.update({"lab-source":cases[case]["role"],"lab-kind":kind,"lab-category":None,
                      "lab-case":case,"lab-pending-action":action})
        if action:
            state["lab-boundary"] = int(action.split(":",1)[0])

    live = live_queries()
    local = (bpl_output(settings)/"supervision-manifest.json").is_file()
    available = set(cases) if local else set(catalog["snapshots"])
    cols = st.columns(3)
    role = cols[0].selectbox("数据范围",[*reversed(live), *ROLES],
                             format_func=lambda v:ROLES.get(v,v),key="lab-source")
    if role in live:
        return None,live[role]
    category = cols[1].selectbox("服装类别",[None,*CATEGORIES],
                                 format_func=lambda v:CATEGORIES.get(v,"全部服装"),key="lab-category")
    base = [r for r in cases.values() if r["role"]==role and (category is None or r["category"]==category)]
    counts = Counter(t for r in base for t in r["types"])
    kind = cols[2].selectbox("案例类型",[RECOMMENDED,*TYPES],key="lab-kind",
                            format_func=lambda v:v+(" · 暂无样本" if v!=RECOMMENDED and not counts[v] else ""))
    pool = [r for r in base if (kind==RECOMMENDED or kind in r["types"]) and r["id"] in available]
    if not pool:
        st.info("该类当前没有可回放查询。" if counts[kind] or kind==RECOMMENDED else "该类在冻结记录中暂无样本。")
        return None,None
    ordered = sorted(pool,key=priority,reverse=True)
    options = [r["id"] for r in ordered]
    if state.get("lab-case") and state["lab-case"] not in options:
        state["lab-case"] = options[0]
    choice = st.selectbox("查询案例",options,key="lab-case",
                         format_func=lambda iid:f"{iid} · {cases[iid]['edit'][:100]}")
    row = cases[choice]
    q = query_for(row)
    path = REPORTS/"scores"/f"{choice}.npz"
    if path.is_file():
        blob = {**numpy_file(path),"query":q}
    else:
        try:
            ids,csm,qwen = scores_for(settings,q,role)
            blob = {"ids":ids,"csm":csm,"qwen":qwen,"query":q}
        except (OSError, ValueError, KeyError) as exc:
            st.info(f"该查询的双路分数缓存不可读取。可切换到随代码发布的回放案例。{exc}")
            return row,None
    return row,blob


def param_controls(policy):
    state = st.session_state
    default = Parameters(.15,*policy[-2:])
    def reset():
        state.update({"lab-alpha":default.alpha,"lab-utility":default.utility,"lab-risk":default.risk})
        state.pop("lab-executed",None)
        state.pop("lab-simulation",None)
    cols = st.columns(3)
    state.setdefault("lab-alpha",default.alpha)
    state.setdefault("lab-utility",default.utility)
    state.setdefault("lab-risk",default.risk)
    alpha = cols[0].slider("Qwen 权重 α",0.,.5,step=.01,key="lab-alpha")
    utility = cols[1].slider("最低预计收益 τU",-.05,.20,step=.005,key="lab-utility")
    risk = cols[2].slider("最大负收益概率 τR",0.,.50,step=.01,key="lab-risk")
    boundary = st.radio("动作观察边界",(10,50),format_func=lambda k:f"Top-{k}",horizontal=True,key="lab-boundary")
    st.caption("边界切换用于观察候选。执行仍在 Top-10 与 Top-50 的全部动作中选择。")
    reset_col,run_col = st.columns(2)
    reset_col.button("Reset to Frozen Configuration",on_click=reset,width="stretch")
    execute = run_col.button("Execute BPL",type="primary",width="stretch")
    return Parameters(alpha,utility,risk),default,boundary,execute


def query_card(data,row,blob):
    q = blob["query"]
    left,mid,right = st.columns([1,2,1],gap="medium")
    with left:
        if blob.get("uploaded_image") is not None:
            st.image(blob["uploaded_image"],caption="参考图",width=190)
        else:
            st.html(photo(data,q.reference_id,"参考图"))
    with mid:
        st.caption(f"{CATEGORIES[q.category]} · {q.id}")
        st.markdown("**修改指令**")
        st.text(q.edit)
    with right:
        if row:
            st.html(photo(data,row["target"],"Ground Truth · Evaluation Only"))
        else:
            st.caption("工作台查询没有官方目标。")


def _event(chart_value, key):
    item = selected_id(chart_value)
    state = st.session_state
    old = state.get(key)
    state[key] = item
    return item if item!=old else None


def _pick(token, entries, boundary, pending=None):
    state = st.session_state
    filtered = {k:v for k,v in entries.items() if v["boundary"]==boundary}
    if not filtered:
        return None
    label = lambda k:f"#{entries[k]['before']} → #{entries[k]['boundary']} · {entries[k]['id']}"
    default = max(filtered,key=lambda k:(filtered[k]["actual"] or 0,filtered[k]["selected"],filtered[k]["utility"]))
    widget = f"lab-action-{token}"
    if pending in filtered:
        state[widget] = pending
    elif state.get(widget) not in filtered:
        state[widget] = default
    return st.selectbox("观察候选动作",list(filtered),format_func=label,key=widget)


def evidence(data, blob, ctx, params, entry, token, boundary):
    st.subheader("02 · Evidence")
    mode = st.radio("候选对观察方式",("Live Ranking","Fixed Pair"),horizontal=True,key="lab-pair-mode")
    state = st.session_state
    pair = state.get("lab-fixed-pair")
    repin = state.pop("lab-repin",False)
    if mode=="Live Ranking":
        pair = None
        state.pop("lab-fixed-pair",None)
    if entry and (mode=="Live Ranking" or pair is None or pair[:2]!=(token,boundary)
                  or repin):
        action = entry["action"]
        pair = (token,boundary,action.anchor,action.candidate)
        if mode=="Fixed Pair":
            state["lab-fixed-pair"] = pair
    if not pair:
        st.info("当前边界没有候选动作。可切换边界或查询。")
        return
    if mode=="Fixed Pair" and entry:
        if st.button("固定当前候选对",key="lab-pin"):
            a=entry["action"]
            pair=(token,boundary,a.anchor,a.candidate)
            state["lab-fixed-pair"]=pair
    _,_,anchor,candidate=pair
    ids=blob["ids"]
    image_cards(data,[ids[anchor],ids[candidate]],["A · 当前对照图","B · 挑战图"])
    for column,i in zip(st.columns(2),(anchor,candidate),strict=True):
        fusion_rank = int(np.flatnonzero(ctx.fused==i)[0])+1
        column.caption(f"CSMCIR #{ctx.br[i]} · Qwen #{ctx.qr[i]} · 融合 #{fusion_rank}")
        column.caption(f"原始分 {blob['csm'][i]:.4f} / {blob['qwen'][i]:.4f} · 校准 {ctx.bz[i]:+.3f} / {ctx.qz[i]:+.3f}")
    dc,dq,total,cross = fixed_pair(ctx,anchor,candidate,params.alpha)
    chart(evidence_bars(dc,params.alpha*dq,total),key="lab-evidence")
    chart(crossover(dc,dq,params.alpha,cross),key="lab-crossover")
    st.caption(f"α={params.alpha:.2f} 时融合分差 {total:+.4f}。"
               + (f"两图反超点 α={cross:.3f}。" if cross is not None and 0<=cross<=.5 else "当前权重范围内没有反超点。")
               + " 分数反超只描述这对图片。")


def dataset_view(catalog, role, default, snapshots_only):
    st.caption("冻结实验日志。图中门槛固定，滑块调整只重新计算当前查询。")
    cols=st.columns(3)
    gain=cols[0].selectbox("实际收益",("全部","正收益","零收益","负收益"))
    category=cols[1].selectbox("散点类别",[None,*CATEGORIES],format_func=lambda v:CATEGORIES.get(v,"全部服装"))
    status=cols[2].selectbox("门控状态",("全部","通过门控","拒绝","最终选中"))
    cut=st.radio("日志边界",("全部",10,50),horizontal=True)
    entries={}
    for qid,*values in catalog["distribution"].get(role,[]):
        r=dict(zip(DISTRIBUTION,values,strict=True))
        r.update(id=r["image_id"],actual=r["actual_delta_M"])
        if (category and catalog["cases"][qid]["category"]!=category) or (cut!="全部" and r["boundary"]!=cut):
            continue
        if gain!="全部" and group(r)!=gain:
            continue
        if (status=="通过门控" and not r["accepted"] or status=="拒绝" and r["accepted"]
                or status=="最终选中" and not r["selected"]):
            continue
        entries[f"{qid}|{action_key(r)}"]=r
    st.caption(f"{len(entries):,} 个真实动作")
    if not entries:
        st.info("当前筛选没有动作。")
        return
    clicked=_event(chart(decision_map(entries,default.utility,default.risk),
                         key="lab-dataset-map",selectable=True),"lab-dataset-event")
    if clicked in entries:
        qid,key=clicked.split("|",1)
        if snapshots_only and qid not in catalog["snapshots"]:
            st.caption("该点的冻结记录可见。打开完整回放需要本地双路分数缓存。")
        else:
            st.session_state["lab-case-pending"]=(qid,RECOMMENDED,key)
            st.session_state["lab-map-pending"]="Current Query"
            st.rerun()


def decision(entries, active, entry, params, default, row, catalog, policy, snapshots_only):
    st.subheader("03 · Decision")
    state=st.session_state
    pending=state.pop("lab-map-pending",None)
    if pending:
        state["lab-scope"]=pending
    scope=st.radio("决策地图范围",("Current Query","Dataset Overview"),horizontal=True,key="lab-scope")
    if scope=="Dataset Overview":
        role=row["role"] if row else "test"
        selected_role=st.selectbox("冻结日志范围",list(ROLES),index=list(ROLES).index(role),format_func=ROLES.get)
        dataset_view(catalog,selected_role,default,snapshots_only)
        return
    st.caption("颜色表示标签下的实际收益。空心点未过门槛，圆点通过，菱形为模型拟执行。")
    if not row:
        st.caption("用户查询的点按预测门控状态着色。")
    clicked=_event(chart(decision_map(entries,params.utility,params.risk,active),
                         key="lab-current-map",selectable=True),"lab-current-event")
    if clicked in entries and clicked!=active:
        state["lab-pending-action"]=clicked
        state["lab-next-boundary"]=entries[clicked]["boundary"]
        state["lab-repin"]=True
        st.rerun()
    selected = next((v for v in entries.values() if v["selected"]),None)
    st.caption(f"模型拟执行 · #{selected['before']} → #{selected['boundary']}" if selected else "模型拟保留简单融合排序")
    if not entry:
        return
    st.markdown(f"**{entry['id']} · #{entry['before']} → Top-{entry['boundary']}**")
    chart(probabilities(entry),key="lab-probabilities")
    st.caption(f"P(+) {entry['probability_positive']:.2%} · P(0) {entry['probability_zero']:.2%} · P(−) {entry['probability_negative']:.2%}")
    detail = "模型拟执行" if entry["selected"] else REASONS[entry["reason"]]
    st.write(f"U = {entry['utility']:+.6f} · {detail}")
    with st.expander("模型依据与完整动作特征"):
        values=contribution(policy[0],entry["features"])
        names=sorted(values,key=lambda k:abs(values[k]),reverse=True)[:7]
        fig=go.Figure(go.Bar(x=[values[k] for k in names],y=names,orientation="h",
                            marker_color=[ACTUAL["正收益"] if values[k]>0 else ACTUAL["负收益"] for k in names]))
        fig.update_layout(height=240,yaxis_autorange="reversed",xaxis_title="对正类减负类 logit 的贡献")
        chart(fig,key="lab-features")
        st.caption("条形表示标准化特征对模型 logit 差的线性贡献。")
        st.json({**{k:v for k,v in entry.items() if k not in ("action","features")},
                 "features":{k:float(v) for k,v in entry["features"].items()}})


def evolution(data, blob, ctx, preview, actuated, chosen, target, token, entry, param_key):
    st.subheader("04 · Ranking Evolution")
    st.caption("CSMCIR 与 Qwen 是独立检索分支。Simple Fusion → BPL 表示排序调整。")
    state=st.session_state
    ids=blob["ids"]
    depth=st.radio("排名显示范围",(5,10,50),index=1,format_func=lambda k:f"Top-{k}",horizontal=True,key="lab-depth")
    final = preview if actuated else ctx.fused
    orders=dict(zip(METHODS,(ctx.base,ctx.qwen,ctx.fused,final),strict=True))
    index={str(iid):i for i,iid in enumerate(ids)}
    initial = entry["id"] if entry else target or str(ids[ctx.fused[0]])
    focus_id = state.get("lab-focus-id")
    stamp = (token,initial)
    if state.get("lab-focus-stamp")!=stamp or focus_id not in index:
        focus_id=initial
        state["lab-focus-stamp"]=stamp
    focus=index[focus_id]
    fig,ranks=trajectory(orders,ids,depth,focus,index.get(target))
    new=_event(chart(fig,key="lab-trajectory",selectable=True),"lab-rank-event")
    if new in index and new!=focus_id:
        state["lab-focus-id"]=new
        st.rerun()
    state["lab-focus-id"]=focus_id
    if not actuated:
        st.caption("待执行。BPL 列显示当前初始排序。")
    elif not chosen:
        st.info("本次没有动作通过门控，排序与简单融合一致。")
    else:
        st.success(f"已执行 #{chosen.position} → #{chosen.boundary}。区间内其余候选依次顺延。")
        with st.expander("播放候选提升过程"):
            _movement(blob,ctx.fused,final,chosen,key="lab-movement")
    if depth<=10:
        cards=st.columns(4,gap="small")
        for col,method in zip(cards,METHODS,strict=True):
            with col:
                st.markdown(f"**{NAMES[method]}**")
                for pos,i in enumerate(orders[method][:depth],1):
                    iid=str(ids[i])
                    thumb=small_image(data,iid)
                    with st.container(border=(i in (focus,index.get(target)))):
                        img,button=st.columns([1,1.25])
                        if thumb:
                            img.image(thumb,width=65)
                        else:
                            img.caption("图片待准备")
                        if button.button(f"#{pos}"+(" · 目标" if iid==target else ""),key=f"lab-thumb-{method}-{pos}",width="stretch"):
                            state["lab-focus-id"]=iid
                            st.rerun()
    labels = [f"{NAMES[m]} #{ranks[m][focus]}" + (" · 超出显示范围" if ranks[m][focus]>depth else "") for m in METHODS]
    left,right=st.columns([1,3])
    with left:
        st.html(photo(data,focus_id,"当前图片" + (" · 官方目标" if target==focus_id else "")))
    with right:
        st.write(" / ".join(labels))
        st.caption(f"原始 MaxSim {blob['csm'][focus]:.4f} · 原始 Qwen {blob['qwen'][focus]:.4f} · "
                   f"融合分 {ctx.bz[focus]+param_key.alpha*ctx.qz[focus]:+.3f}")
    before=ctx.fused
    now=ranks[COMIR][before]
    improved=int(np.max(np.arange(1,len(before)+1)-now))
    cols=st.columns(3)
    cols[0].metric("发生名次变化",int(np.count_nonzero(before!=final)))
    cols[1].metric(f"Top-{depth} 集合重合",f"{len(set(before[:depth]) & set(final[:depth]))/depth:.0%}")
    cols[2].metric("最大提升",f"{improved} 位")
    if entry:
        idx=entry["action"].candidate
        st.caption(f"当前挑战图 · 第 {ranks[SIMPLE][idx]} → {ranks[COMIR][idx]} 名")
    if target in index:
        i=index[target]
        a,b=int(ranks[SIMPLE][i]),int(ranks[COMIR][i])
        st.caption(f"官方目标 · 第 {a} → {b} 名 · 单查询 ΔM {hit_score(b)-hit_score(a):+.1f}")


def opportunity(settings, catalog, ctx, entries, entry, row, applied, signature):
    st.subheader("05 · Opportunity Analysis")
    history = [case for case in catalog["cases"].values() if case["role"] == "test"]
    if history:
        categories = sorted({case["category"] for case in history})
        scores = {method: mean_by_category(
            history, categories, lambda case: hit_score(case["ranks"][method]))
            for method in (BASE, SIMPLE, COMIR)}
        values = [(NAMES[method], score) for method, score in scores.items()]
        ceiling = mean_by_category(history, categories, lambda case: case["gain"])
        upper = mean_by_category(
            history, categories, lambda case: hit_score(min(case["ranks"][BASE], case["ranks"][QWEN])))
        chart(oracle_bars([*values, ("Action Oracle", scores[SIMPLE] + ceiling),
                           ("Query-level Oracle", upper)]), key="lab-oracle")
        st.caption("FashionIQ 冻结历史复盘。斜纹条使用官方目标标签进行事后分析，分别表示当前动作集合内的最优选择和两路模型之间的最优选择。")

    if row:
        target=row["target"]
        target_i=int(np.flatnonzero(ctx.ids==target)[0])
        r=int(np.flatnonzero(ctx.fused==target_i)[0])+1
        in_pool=ctx.br[target_i]<=100
        gains=[v for v in entries.values() if v["actual"]>0]
        best_pred=max(entries.values(),key=lambda v:v["utility"],default=None)
        best_actual=max(gains,key=lambda v:(v["actual"],v["utility"]),default=None)
        notes=[]
        if r<=10: notes.append("已命中 Top-10")
        if not in_pool: notes.append("候选池限制")
        if r>10 and in_pool and not gains: notes.append("动作空间限制")
        if gains and not any(v["accepted"] for v in gains): notes.append("正收益动作被门控拒绝")
        if gains and best_pred["actual"]<best_actual["actual"]: notes.append("预测排序与实际收益不一致")
        if applied and any(v["selected"] and v["actual"]>0 for v in gains): notes.append("成功恢复")
        st.write(f"官方目标 #{r} · {'位于' if in_pool else '超出'} CSMCIR Top-100")
        if notes: st.caption(" · ".join(notes))
        if best_pred: st.caption(f"最高预测收益 · {best_pred['id']} → #{best_pred['boundary']} · U {best_pred['utility']:+.6f}")
        if best_actual:
            st.caption(f"事后最优 · {best_actual['id']} → #{best_actual['boundary']} · ΔM {best_actual['actual']:+.1f}"
                       + (" · 与最高预测动作一致" if best_actual is best_pred else " · 与最高预测动作不同"))
    available = [(r["id"],r["gain"],r["id"] in PREFERRED) for r in catalog["cases"].values()
                 if r["role"]==(row["role"] if row else "test") and "遗漏机会" in r["types"]
                 and (r["id"] in catalog["snapshots"] or (bpl_output(settings)/"supervision-manifest.json").is_file())]
    available.sort(key=lambda r:(not r[2],-r[1],r[0]))
    if st.button("Explore Missed Opportunities",disabled=not available):
        names=[r[0] for r in available]
        i=names.index(row["id"]) if row and row["id"] in names else -1
        choice=names[(i+1)%len(names)]
        st.session_state["lab-case-pending"]=(choice,"遗漏机会",None)
        st.rerun()
    if not entry:
        return
    if st.button("Simulate Candidate Promotion",key="lab-simulate"):
        st.session_state["lab-simulation"]=(signature,action_key(entry))
    if st.session_state.get("lab-simulation")!=(signature,action_key(entry)):
        return
    alternative=insert(ctx.fused,entry["action"])
    st.warning("Counterfactual / Oracle-assisted Analysis" if row else "Counterfactual · 用户查询手动模拟")
    st.write(f"手动插入第 {entry['boundary']} 名 · U {entry['utility']:+.6f} · {REASONS[entry['reason']]}")
    before=ctx.fused
    lo=max(0,entry["boundary"]-3)
    hi=min(len(before),entry["boundary"]+2)
    table=[{"位置":j+1,"简单融合":str(ctx.ids[before[j]]),"反事实排序":str(ctx.ids[alternative[j]])} for j in range(lo,hi)]
    with st.expander("查看边界附近的真实名次变化",expanded=True):
        st.dataframe(table,hide_index=True,width="stretch")
    if entry["actual"] is not None:
        target_index=int(np.flatnonzero(ctx.ids==row["target"])[0])
        target_before=int(np.flatnonzero(before==target_index)[0])+1
        st.metric("手动模拟 · 官方目标排名",f"#{target_before} → #{entry['actual_rank']}",f"单查询 ΔM {entry['actual']:+.1f}")


def mean_by_category(rows,categories,fn):
    return float(np.mean([np.mean([fn(r) for r in rows if r["category"]==c]) for c in categories]))


def lab(settings, *, embedded=False):
    if not embedded:
        heading("Ranking Decision Lab","跨模型融合与排序决策实验室")
    path=REPORTS/"catalog.json"
    if not path.is_file():
        st.info("实验室回放清单待生成。运行 python -m cuelens.comir.decision_lab。")
        return
    catalog=read(path)
    state=st.session_state
    shift=state.pop("lab-next-boundary",None)
    if shift:
        state["lab-boundary"]=shift
    st.subheader("01 · Query Input")
    row,blob=case_controls(settings,catalog)
    if blob is None:
        return
    data=demo_data(settings)
    query_card(data,row,blob)
    policy=policy_cache()
    params,default,cut,execute=param_controls(policy)
    token=(blob["query"].id,blob["query"].edit,blob["query"].reference_id,id(blob) if row is None else None)
    signature=(token,params)
    if state.get("lab-executed")!=signature:
        state.pop("lab-executed",None)
    if execute:
        state["lab-executed"]=signature
    actuated=state.get("lab-executed")==signature
    tag="Frozen Configuration" if params==default else "Interactive Exploration"
    st.caption(tag + (" · Executed Ranking" if actuated else " · 等待执行"))
    if params!=default:
        st.caption("当前排序和预测为交互重算。数据集统计仍使用原冻结记录。")
    target=row["target"] if row else None
    ctx,preview,chosen,entries=describe(blob,policy,params,target)
    pending=state.pop("lab-pending-action",None)
    active=_pick((token,cut),entries,cut,pending)
    entry=entries.get(active)
    previous=state.get("lab-last-pick")
    if previous and previous[0]==token and previous[1]==params.alpha and previous[2]!=active:
        state["lab-repin"]=True
    state["lab-last-pick"]=(token,params.alpha,active)
    left,right=st.columns(2,gap="large")
    with left,st.container(border=True):
        evidence(data,blob,ctx,params,entry,token,cut)
    with right,st.container(border=True):
        decision(entries,active,entry,params,default,row,catalog,policy,
                 not (bpl_output(settings)/"supervision-manifest.json").is_file())
    evolution(data,blob,ctx,preview,actuated,chosen,target,token,entry,params)
    opportunity(settings,catalog,ctx,entries,entry,row,actuated,signature)
