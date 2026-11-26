"""Native Qwen3-VL comparison with gallery images and explicit modality controls."""

import argparse
from pathlib import Path
from time import perf_counter

from PIL import Image

from config import Settings
from cuelens.features import crop
from cuelens.phase5.evaluate import branch,paths
from evaluation.runs import atomic_json
from utils.cache import read_json

MODEL="Qwen/Qwen3-VL-Reranker-2B"
REVISION="4bd860ac4f15ad1897a214615cccc700f8f71818"
MODES=("T","V","TV")
WEIGHT_BYTES=4_255_140_312
SYSTEM="Evaluate whether the Document meets the Query and Instruct. Reply only with yes or no."


def pair_messages(mode,target,facet,reference,candidate):
    if mode not in MODES or (mode!="T" and reference is None):
        raise ValueError("Unknown Qwen input modality or missing reference")
    instruction={
        "T":"Rank images that satisfy the target item described in the text.",
        "V":f"Match the visible {facet} of the reference region. Ignore object categories and unrelated background.",
        "TV":f"Require the target text and matching reference {facet} on the same target object. Ignore unrelated background.",
    }[mode]
    content=[{"type":"text","text":f"<Instruct>: {instruction}\n<Query>: "}]
    images=[]
    if mode!="V":
        content.append({"type":"text","text":target})
    if mode!="T":
        content.append({"type":"image"})
        images.append(reference)
    content.extend(({"type":"text","text":"\n<Document>: "},{"type":"image"}))
    images.append(candidate)
    return [{"role":"system","content":SYSTEM},{"role":"user","content":content}],images


def _bounded_image(image, size):
    image=image.convert("RGB").copy()
    image.thumbnail((size,size),Image.Resampling.BICUBIC)
    return image


class Reranker:
    def __init__(self, local_path=None, device="cuda", resolution=448):
        import torch
        from transformers import AutoProcessor,Qwen3VLForConditionalGeneration

        self.torch=torch
        self.device=device
        self.size=resolution
        dtype=torch.bfloat16 if device=="cuda" and torch.cuda.is_bf16_supported() else (
              torch.float16 if device=="cuda" else torch.float32)
        source=str(local_path) if local_path else MODEL
        if local_path and not (Path(local_path)/"model.safetensors").is_file():
            raise FileNotFoundError("The official pinned model.safetensors is absent")
        options={"local_files_only":True}
        if not local_path:
            options["revision"]=REVISION
        if device=="cuda": torch.cuda.reset_peak_memory_stats()
        mark=perf_counter()
        self.processor=AutoProcessor.from_pretrained(source,**options)
        self.processor.tokenizer.padding_side="left"
        model=Qwen3VLForConditionalGeneration.from_pretrained(source,dtype=dtype,
                    attn_implementation="sdpa",**options).eval().to(device)
        self.model=model.model
        ids=self.processor.tokenizer.get_vocab()
        self.head=(model.lm_head.weight[ids["yes"]]-model.lm_head.weight[ids["no"]]).detach()
        if device=="cuda": torch.cuda.synchronize()
        self.loading_ms=(perf_counter()-mark)*1000

    def scores(self, mode,target,facet,reference,candidates,batch_size=4):
        torch=self.torch
        predictions=[]
        if self.device=="cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start=perf_counter()
        for index in range(0,len(candidates),batch_size):
            group=candidates[index:index+batch_size]
            prompts,images=[],[]
            for candidate in group:
                msgs,pictures=pair_messages(mode,target,facet,reference,candidate)
                prompts.append(self.processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True))
                images.extend(_bounded_image(im,self.size) for im in pictures)
            batch=self.processor(text=prompts,images=images,padding=True,return_tensors="pt").to(self.device)
            with torch.inference_mode():
                hidden=self.model(**batch,use_cache=False).last_hidden_state[:,-1]
                logits=(hidden.float()@self.head.float()).cpu().tolist()
            predictions.extend(logits)
        if self.device=="cuda":torch.cuda.synchronize()
        return predictions,{"pairs":len(candidates),"batch":batch_size,"ms":(perf_counter()-start)*1000,
                             "peak_bytes":torch.cuda.max_memory_allocated() if self.device=="cuda" else None}


def development(settings,out,desc,path,smoke):
    engine=branch(settings,desc,out,captions=False)
    source=desc["queries"]
    query,img,_=engine.query_input(source[0])
    cand=[engine.read(engine.ids[i])[1] for i in source[0]["candidate_ids"]]
    model=Reranker(path,engine.search.encoder.device)
    ref=crop(img,query.box)
    _,single=model.scores("TV",query.target_text,query.facet,ref,cand[:1],1)
    _,small=model.scores("TV",query.target_text,query.facet,ref,cand[:4],4)
    score_rows=[]
    for q in source[:1 if smoke else 8]:
        query,im,_=engine.query_input(q)
        candidates=[engine.read(engine.ids[i])[1] for i in q["candidate_ids"]]
        report={}
        for mode in MODES:
            scores,timing=model.scores(mode,query.target_text,query.facet,crop(im,query.box),candidates)
            report[mode]={"scores":dict(zip(q["candidate_ids"],scores,strict=True)),"timing":timing}
        score_rows.append({"id":q["id"],"mode":report})
    return {"status":"smoke completed" if smoke else "completed","single":single,"small":small,
            "model_load_ms":model.loading_ms,"rows":score_rows,"image_max_side":model.size,"calls":sum(
            1 for row in score_rows for _ in row["mode"])}


def main():
    import torch
    import re
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir",type=Path)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4)
    settings=Settings.from_env()
    out,sources=paths(settings)
    if not (out/"dev_config.json").exists():
        raise SystemExit("Phase 5.2 must complete first")
    report={"model":MODEL,"revision":REVISION,"weight_bytes":WEIGHT_BYTES,
            "scope":"native image document and validated mode-specific query inputs","vlm":{
                "status":"skipped","reason":"One enabled visual feature branch; reweighting cannot change the weights."}}
    path=args.model_dir
    try:
        if path is None:
            # Try resolving the exact cached checkpoint before deciding against a multi-hour fresh transfer.
            from huggingface_hub import hf_hub_download
            path=Path(hf_hub_download(MODEL,"model.safetensors",revision=REVISION,local_files_only=True)).parent
        report|=development(settings,out,sources["primary"][1]["splits"]["dev"],path,args.smoke)
        report["model_dir"]=str(path)
    except (ValueError,OSError,RuntimeError,ImportError) as exc:
        probe_path=out/"qwen-transfer-probe.log"
        probe=probe_path.read_text(encoding="utf-8-sig") if probe_path.is_file() else ""
        speed=re.search(r"rate (\d+)",probe)
        rate=int(speed.group(1)) if speed else 0
        report|={"status":"blocked","stage":"local checkpoint resolution or inference","error":f"{type(exc).__name__}: {exc}",
                 "transfer_probe":probe.strip(),"estimated_hours_at_probe_rate":WEIGHT_BYTES/rate/3600 if rate else None,
                 "ran_pairs":0,"modes_not_run":list(MODES)}
    atomic_json(out/("qwen-smoke.json" if args.smoke else "qwen.json"),report)
    print(report["status"],report.get("error",""),flush=True)


if __name__=="__main__":
    main()
