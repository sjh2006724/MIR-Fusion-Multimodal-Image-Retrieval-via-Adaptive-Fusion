
import pandas as pd
import streamlit as st
from cuelens.cir.retrieval import DOM, EQUAL, MATURE
from cuelens.cir.dataset import CATEGORIES
from cuelens.cir.metrics import SUP, jsonl

CATEGORY = {"dress":"连衣裙 · dress","shirt":"衬衫 · shirt","toptee":"上衣 · toptee"}

def name(method):
    return {MATURE:"CSMCIR MaxSim",SUP:"CLIP4Cir",EQUAL:"双路等权 RRF",
            DOM:"主导分支 RRF"}.get(method,method)

def percent(value):
    return f"{value:.2%}"

@st.cache_data(show_spinner=False)
def read_cases(path, digest, ids):
    return {r["id"]:r for r in jsonl(path) if r["id"] in ids}


QUESTIONS = ("RQ1 图文信息", "RQ2 多向量聚合", "RQ3 可靠性排序", "RQ4 质量与效率", "RQ5 数据洞察")


TRAITS = {"color": "颜色", "structure": "服装结构", "pattern": "图案", "relative": "相对修改",
          "multiple": "多属性修改", "short": "短指令"}


METRICS = {"r1": "R@1", "r5": "R@5", "r10": "R@10", "r50": "R@50", "M": "M", "mrr": "MRR"}


def scope(e1):
    sizes = " · ".join(f"{CATEGORY[c]} {e1['gallery_counts'][c]:,} 张" for c in CATEGORIES)
    return f"FashionIQ · {e1['n']} 条新留出查询 · 官方完整同类图库 · {sizes}"


def table(methods, definitions=None, by_category=None):
    rows = []
    for method, result in methods.items():
        d = result["by_category"][by_category] if by_category else result
        meta = definitions.get(method) if definitions else None
        row = {"方法": name(method)}
        if meta:
            row.update({"类别": meta[0], "训练条件": meta[1], "输入": meta[2]})
        row.update({label: percent(d[k]) for k, label in METRICS.items() if k in d})
        if by_category:
            row["M"] = percent((d["r10"] + d["r50"]) / 2)
        row["目标名次中位数"] = f"{d['median_rank']:g}"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def paired_table(items):
    rows = []
    for p in items:
        low, high = p["bootstrap95"]["M"]
        rows.append({"比较": f"{name(p['left'])} 对 {name(p['right'])}", "Δ M（百分点）": f"{p['delta']['M']*100:+.2f}",
                     "95% 配对区间（百分点）": f"[{low*100:+.2f}, {high*100:+.2f}]",
                     "目标名次胜 / 平 / 负": f"{p['wins']} / {p['ties']} / {p['losses']}",
                     "R@1 新增 / 损失": " / ".join(map(str, p["gained_lost"]["1"])),
                     "R@5 新增 / 损失": " / ".join(map(str, p["gained_lost"]["5"])),
                     "R@10 新增 / 损失": " / ".join(map(str, p["gained_lost"]["10"]))})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")



EXAMPLES = (
    ("toptee-val-0679","相对深浅与袖长"),
    ("dress-val-1181","长袖与不同纹样"),
    ("shirt-val-0410","深色与印花"),
    ("dress-val-1487","浅绿、无袖与薄纱"),
    ("toptee-val-0681","短袖与卡通图案"),
)


def product_tile(data,item):
    from PIL import Image, ImageOps
    original=data.image(item["image_id"])
    tile=ImageOps.contain(original,(280,320))
    canvas=Image.new("RGB",(280,320),"#f4f2ed")
    canvas.paste(tile,((280-tile.width)//2,(320-tile.height)//2))
    return canvas


@st.dialog("检索结果详情", width="large")
def image_detail(data, item):
    image, details = st.columns([.9, 1.1], gap="large")
    image.image(data.image(item["image_id"]), width="stretch")
    with details:
        st.markdown(f"### Rank #{item['rank']}")
        st.caption(f"图库图片 ID · {item['image_id']}")
        st.caption("检索分数属于当前排序方法，不能视作匹配概率。")
        if "score" in item:
            st.metric("当前排序分数", f"{item['score']:.4f}")
        for method, rank in item.get("source_ranks", {}).items():
            st.markdown(f"**{name(method)}**　#{rank:,}")


def cards(data,items,labels=None,columns=4,prefix="match"):
    labels=labels or {}
    for start in range(0,len(items),columns):
        group=items[start:start+columns]
        for col, item in zip(st.columns(columns), group):
            with col, st.container(border=True):
                st.markdown(f'<div class="result-rank">排名 <b>#{item["rank"]:02d}</b></div>',
                            unsafe_allow_html=True)
                try:
                    st.image(product_tile(data, item), width="stretch")
                except (OSError, KeyError, ValueError):
                    st.caption("图库图片暂不可用")
                st.caption(labels.get(item["image_id"], {}).get("label", item["image_id"]))
                if st.button("查看图片", key=f"{prefix}-{item['image_id']}", width="stretch"):
                    image_detail(data, item)
