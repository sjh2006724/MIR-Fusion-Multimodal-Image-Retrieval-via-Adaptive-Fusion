"""Plotly views shared by the Ranking Decision Lab controls."""

import math

import plotly.graph_objects as go

from cuelens.cir_bpl.actions import BASE, SIMPLE
from cuelens.cir_ser.evidence import positions
from cuelens.comir.decision_lab import METHODS
from cuelens.comir.runtime import COMIR, QWEN

NAMES = {BASE:"CSMCIR",QWEN:"Qwen",SIMPLE:"Simple Fusion",COMIR:"BPL"}
COLOR = {BASE:"#558B9D",QWEN:"#50B8AC",SIMPLE:"#426C9E",COMIR:"#7768AE"}
ACTUAL = {"正收益":"#299D78","零收益":"#929AA4","负收益":"#D68B50",
          "通过门控":"#7768AE","未通过门控":"#929AA4"}
GOLD = "#E9B45A"


def evidence_bars(dc,dq,total):
    fig = go.Figure(go.Bar(x=[dc,dq,total],y=["CSMCIR","加权 Qwen","融合分差"],orientation="h",
                           marker_color=[COLOR[m] for m in (BASE,QWEN,SIMPLE)],
                           text=[f"{v:+.3f}" for v in (dc,dq,total)],textposition="auto",
                           hovertemplate="%{y}<br>候选 B 相对 A：%{x:+.4f}<extra></extra>"))
    fig.add_vline(x=0,line_color="#73828a",line_dash="dot")
    fig.update_layout(height=210,margin=dict(l=65),yaxis_autorange="reversed",
                      xaxis_title="← 支持边界候选 A                         支持挑战候选 B →")
    return fig


def crossover(dc,dq,alpha,crossing):
    fig = go.Figure()
    fig.add_scatter(x=[0,.5],y=[dc,dc+.5*dq],mode="lines",
                    line=dict(color=COLOR[SIMPLE],width=3),name="固定两图的融合分差")
    fig.add_hline(y=0,line_color="#77878d",line_dash="dot")
    fig.add_scatter(x=[alpha],y=[dc+alpha*dq],mode="markers",
                    marker=dict(size=13,color=COLOR[COMIR]),name="当前权重")
    if crossing is not None and 0<=crossing<=.5:
        fig.add_scatter(x=[crossing],y=[0],mode="markers",name=f"反超阈值 {crossing:.3f}",
                        marker=dict(size=12,symbol="diamond",color=GOLD))
    fig.update_layout(height=225,xaxis=dict(title="Qwen 权重 α",range=[-.015,.515]),
                      yaxis_title="两图融合分差",legend=dict(orientation="h",y=-.35))
    return fig


def group(entry):
    actual = entry.get("actual")
    if actual is None:
        return "通过门控" if entry["accepted"] else "未通过门控"
    return "正收益" if actual>0 else "负收益" if actual<0 else "零收益"


def decision_map(entries, utility, risk, focus=None):
    fig = go.Figure()
    items = list(entries.items())
    low = min([utility,*[r["utility"] for _,r in items]])
    high = max([utility,*[r["utility"] for _,r in items]])
    pad = max(.004,(high-low)*.1)
    xmin = -.004
    xmax = max(.04,risk+.025,*[v["probability_negative"]+.015 for _,v in items])
    fig.add_shape(type="rect", x0=0,x1=risk,y0=utility,y1=high+pad,
                  fillcolor="#dfeee8",line_width=0,layer="below")
    fig.add_vline(x=risk,line_dash="dash",line_color="#647e75")
    fig.add_hline(y=utility,line_dash="dash",line_color="#647e75")
    for name,color in ACTUAL.items():
        matches = [(k,x) for k,x in items if group(x)==name]
        if not matches:
            continue
        keys,entries = zip(*matches,strict=True)
        fig.add_scattergl(x=[x["probability_negative"] for x in entries],y=[x["utility"] for x in entries],
                          customdata=list(keys),mode="markers",name=name,
                          marker=dict(color=color,
                                      size=[9+min(16,2*math.sqrt(x["before"]-x["boundary"])) if "before" in x else 7 for x in entries],
                                      symbol=["diamond" if x["selected"] else "circle" if x["accepted"] else "circle-open"
                                              for x in entries],opacity=.76),
                          hovertemplate="风险 %{x:.3%}<br>预计收益 %{y:.6f}<extra>"+name+"</extra>")
    if focus in dict(items):
        e = dict(items)[focus]
        fig.add_scatter(x=[e["probability_negative"]],y=[e["utility"]],customdata=[focus],mode="markers",
                        marker=dict(size=24,symbol="circle-open",color=GOLD,line_width=2),
                        name="当前动作",hoverinfo="skip")
    fig.update_layout(height=335,clickmode="event+select",dragmode="zoom",
                      xaxis=dict(title="预测负收益概率 P(−)",tickformat=".0%",range=[xmin,xmax]),
                      yaxis=dict(title="预测期望收益 U",range=[low-pad,high+pad]),
                      legend=dict(orientation="h",y=-.29))
    return fig


def probabilities(entry):
    fig = go.Figure()
    for key,title,color in (("probability_positive","正收益",ACTUAL["正收益"]),
                            ("probability_zero","零收益",ACTUAL["零收益"]),
                            ("probability_negative","负收益",ACTUAL["负收益"])):
        value=entry[key]
        fig.add_bar(x=[value],y=[""],name=title,orientation="h",marker_color=color,
                    text=[f"{value:.2%}" if value>=.09 else ""],textposition="inside",
                    hovertemplate=f"{title} %{{x:.2%}}<extra></extra>")
    fig.update_layout(height=110,barmode="stack",legend=dict(orientation="h",y=.01),
                      xaxis=dict(range=[0,1],showticklabels=False),yaxis=dict(visible=False))
    return fig


def trajectory(orders, ids, depth, focus, target):
    ranks = {m:positions(orders[m],len(ids)) for m in METHODS}
    top = sorted({int(i) for order in orders.values() for i in order[:depth]})
    fig = go.Figure()
    x,y = [],[]
    for i in top:
        for j,m in enumerate(METHODS):
            x.append(j)
            y.append(int(ranks[m][i]) if ranks[m][i]<=depth else None)
        x.append(None)
        y.append(None)
    fig.add_scatter(x=x,y=y,mode="lines",line=dict(color="rgba(82,110,125,.20)",width=1),
                    hoverinfo="skip",showlegend=False)
    for j,m in enumerate(METHODS):
        inds = orders[m][:depth]
        fig.add_scatter(x=[j]*len(inds),y=list(range(1,len(inds)+1)),
                        customdata=ids[inds].tolist(),mode="markers",name=NAMES[m],
                        marker=dict(color=[GOLD if i==target else COLOR[m] for i in inds],
                                    size=[13 if i in (focus,target) else 8 for i in inds],
                                    opacity=[1 if i in (focus,target) else .64 for i in inds]),
                        hovertemplate="%{customdata}<br>第 %{y} 名<extra>"+NAMES[m]+"</extra>")
    if focus is not None:
        fig.add_scatter(x=list(range(4)),y=[int(ranks[m][focus]) if ranks[m][focus]<=depth else None for m in METHODS],
                        customdata=[str(ids[focus])]*4,mode="lines+markers",line=dict(color=GOLD,width=4),
                        marker=dict(color=GOLD,size=12),hovertemplate="%{customdata} · 第 %{y} 名<extra></extra>",
                        showlegend=False)
    fig.update_layout(height=415,clickmode="event+select",dragmode="zoom",showlegend=False,
                      xaxis=dict(tickvals=list(range(4)),ticktext=[NAMES[m] for m in METHODS],range=[-.26,3.26]),
                      yaxis=dict(title="排序名次",range=[depth+.6,.4],dtick=1 if depth<=10 else 5))
    return fig,ranks


def oracle_bars(values):
    labels,levels=zip(*values,strict=True)
    fig=go.Figure(go.Bar(x=levels,y=labels,orientation="h",text=[f"{x:.2%}" for x in levels],
                         textposition="outside",cliponaxis=False,
                         marker=dict(color=[COLOR[m] for m in (BASE,SIMPLE,COMIR)]+["#a7c6c9","#a7c6c9"],
                                     pattern=dict(shape=["","","","/","/"])),
                         hovertemplate="%{y}<br>M %{x:.2%}<extra></extra>"))
    fig.update_layout(height=285,xaxis=dict(tickformat=".0%",range=[0,1.03],title="综合指标 M"),
                      yaxis_autorange="reversed")
    return fig
