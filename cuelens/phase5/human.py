"""Create a blinded Phase 5 review queue, and check evidence identity when importing."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from config import Settings
from cuelens.features import crop
from cuelens.gallery import Gallery
from cuelens.opt_experiments import jsonl
from cuelens.opt_human_review import csv_index,labels_from
from cuelens.phase5.attribute_ranking import ALM,FIXED
from evaluation.runs import atomic_json,now
from utils.cache import read_json
from utils.data_loader import decode_image


def hash_path(p):
    return sha256(p.read_bytes()).hexdigest()


def export_review(settings,out,sources,frozen):
    target=out/"human-review"
    target.mkdir(exist_ok=True)
    status=target/"status.json"
    if status.is_file():return
    primary=sources["primary"][1]
    queries={q["id"]:q for q in primary["splits"]["test"]["queries"]}
    gallery=Gallery.load(settings.indexes/"cuelens"/primary["splits"]["test"]["gallery"],None)
    photo={p.id:p for p in gallery.photos}
    p=out/"e1-test-primary.json"
    report=read_json(p)
    rows={r["id"]:r for r in jsonl(out/report["per_query_file"])}
    cfg=frozen["parameters"]["primary"]
    first=cfg["strongest_text"]
    methods=(first,ALM,"Qwen-TV" if frozen["qwen_status"]=="completed" else FIXED)
    image_dir=target/"images";image_dir.mkdir(exist_ok=True)
    rng=np.random.default_rng(1215)
    packets,signed=[],{}
    for qid in frozen["scopes"]["primary"]["review_ids"]:
        q=queries[qid]
        r=rows[qid]
        data=gallery.raw(photo[q["reference_id"]])
        reference=decode_image(data)
        crop_path=f"images/{qid}-crop.jpg"
        full_path=f"images/{qid}-reference.jpg"
        crop(reference,tuple(q["bbox"])).save(target/crop_path,quality=92)
        reference.save(target/full_path,quality=92)
        tops={m:[h["image_id"] for h in r["rankings"][m][:3]] for m in methods}
        source_images=sorted({i for v in tops.values() for i in v})
        entry={"reference_sha256":sha256(data).hexdigest(),"reference_crop_sha256":hash_path(target/crop_path),
               "reference_full_sha256":hash_path(target/full_path),
               "candidate_sha256":{},"top_3":tops}
        for candidate in rng.permutation(source_images):
            i=str(candidate)
            display=f"images/{i}.jpg"
            (target/display).write_bytes(gallery.raw(photo[i]))
            packets.append({"query_id":qid,"image_id":i,"facet":q["facet"],"target_text":q["target_text"],
                            "reference_crop":crop_path,"reference_full":full_path,"candidate_image":display,
                            "target_bbox":"","target_match":"","attribute_match":"","binding_match":"",
                            "relevance":"","reviewer":"","reason":""})
            entry["candidate_sha256"][i]=hash_path(target/display)
        signed[qid]=entry
    if not packets:
        atomic_json(status,{"status":"blocked","reason":"No eligible independent query"})
        return
    if len(packets)>36 or len(signed)>4:
        raise ValueError("human budget exceeded")
    queue=target/"queue.csv"
    with queue.open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(packets[0]));writer.writeheader();writer.writerows(packets)
    atomic_json(target/"frozen-rankings.json",{"ranking_time":report["finished_at"],"created_at":now(),
                "e1_rows_sha256":hash_path(out/report["per_query_file"]),"queue_sha256":hash_path(queue),
                "methods":methods,"queries":signed})
    atomic_json(status,{"status":"pending","queries":len(signed),"primary_pairs":len(packets),
                        "secondary_budget":4,"quality_audit_human_used":0,"labels_supplied":0})
    (target/"instructions.md").write_text("""# CueLens Phase 5 人工盲审

在 queue.csv 按相对路径查看 reference_crop、reference_full 与 candidate_image。文字只给目标物品。判断参考纹样是否出现在目标物品上，留意形状、方向、密度与分布，避免用背景或其他物体作为匹配依据。

目标类别、视觉元素和同对象绑定各填 yes、no 或 unknown。联合相关度填 0（不满足）、1（目标正确且元素部分相似）、2（同一目标物品上的元素明显相似）或 Unknown（难以判断，请填写原因）。填写评审代号，保留所有 ID 及题面字段。第二人最多独立抽查 4 项。保存另一个文件供导入。
""",encoding="utf-8")


def validate_submission(folder,submitted):
    sealed=read_json(folder/"frozen-rankings.json")
    results=read_json(folder.parent/"e1-test-primary.json")
    if hash_path(folder.parent/results["per_query_file"])!=sealed["e1_rows_sha256"]:
        raise ValueError("The fixed-pool rankings no longer match the hash")
    queue=folder/"queue.csv"
    if hash_path(queue)!=sealed["queue_sha256"]:
        raise ValueError("The blinded queue was changed")
    originals=csv_index(queue)
    for (q,i),entry in originals.items():
        expect=sealed["queries"][q]
        for name,key in (("reference_crop","reference_crop_sha256"),("reference_full","reference_full_sha256")):
            if hash_path(folder/entry[name])!=expect[key]:
                raise ValueError(f"{q} reference image did not match the frozen hash")
        if hash_path(folder/entry["candidate_image"])!=expect["candidate_sha256"][i]:
            raise ValueError(f"{q}/{i} candidate image did not match the frozen hash")
    return labels_from(csv_index(submitted),originals),sealed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission",type=Path)
    parser.add_argument("--qwen-native", action="store_true", help="Use the Qwen supplement's sealed blind packet")
    args=parser.parse_args()
    phase = Settings.from_env().results / "cuelens-phase5"
    folder = phase / ("qwen-native/human-review" if args.qwen_native else "human-review")
    labels,sealed=validate_submission(folder,args.submission)
    from cuelens.metrics import quality
    result={}
    for qid,grading in labels.items():
        row=sealed["queries"][qid]
        pool={i: label | {"joint": {"yes": True, "no": False, "unknown": None}[label["binding_match"]]}
              for i,label in grading.items()}
        result[qid]={m:quality([{"image_id":i} for i in tops],pool,3) for m,tops in row["top_3"].items()}
    atomic_json(folder/"reviewed.json",{"status":"primary complete","submission_sha256":hash_path(args.submission),
                "rankings_sha256":hash_path(folder/"frozen-rankings.json"),"labels":labels,"per_query_measures":result})
    s=read_json(folder/"status.json")
    atomic_json(folder/"status.json",s|{"status":"primary complete","labels_supplied":sum(len(x) for x in labels.values())})


if __name__=="__main__":
    main()
