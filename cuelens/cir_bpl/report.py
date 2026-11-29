"""Build the portable, read-only BPL research exhibit."""

from config import Settings
from cuelens.cir.dataset import file_hash
from evaluation.runs import atomic_json
from utils.cache import read_json
from .data import output


def main(settings):
    root = output(settings)
    names = ("training-audit","e0-oracle","e1-metrics","e2-ablation","e3-boundaries",
             "e4-decisions","e5-cases","e6-paired","frozen","efficiency")
    reports = {name:read_json(root/f"{name}.json") for name in names}
    reports["train_counts"] = read_json(root/"grouped-cv.json")["training_counts"]
    if (file_hash(root/"experiment-design.json") != reports["frozen"]["design_sha256"]
            or file_hash(root/"weights.json") != reports["frozen"]["weights_sha256"]):
        raise ValueError("BPL research receipts and frozen weights disagree")
    reports["e5-cases"] = {role:{k:{"total":v["total"],"examples":[{
        "id":row["id"],"reference":row["reference"],"official_target":row["official_target"],
        "edit":row["edit"],"qwen_target_rank":row["qwen_target_rank"],"methods":row["methods"],
        "beneficial_actions":[a for a in row["profiles"][reports["frozen"]["chosen"]]["actions"]
                             if a["actual_delta_M"]>0][:2],
        } for row in v["examples"]]} for k,v in cases.items()} for role,cases in reports["e5-cases"].items()}
    reports["source_sha256"] = {name:file_hash(root/f"{name}.json") for name in names}
    atomic_json(root/"research.json",reports)


if __name__=="__main__":
    main(Settings.from_env())
