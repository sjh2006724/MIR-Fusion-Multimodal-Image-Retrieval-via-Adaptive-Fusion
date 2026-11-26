"""Load official FashionIQ CSMCIR state into the upstream inference components."""
import ast
import os
from functools import partial
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from types import ModuleType, SimpleNamespace

import numpy as np

from config import Settings
from cuelens.cir.dataset import file_hash
from cuelens.cir.supervised import caption_text, import_source, source_root

SOURCE="774f94e2076ff17ea91703a6239d2a08f0e1a44e"
REVISION="cf0c19bb346266c295b4b5772ebf03bd1c4f0467"
WEIGHT="c8812071de0640d647c5ba2a70628b80a3289ee2c47676f7a1b6abaa313fa49e"
MODEL_KEY="Blip2QformerCirAlignPromptTargetImageCaptionshiyan92"
MATURE="CSMCIR (no extra captions)"


def root():
    return Path(os.getenv("VECTO_CSMCIR",Settings.from_env().model_cache/"csmcir")).resolve()


def vendor(name,path,rewrites):
    source=path.read_text(encoding="utf8")
    for old,new in rewrites:
        if source.count(old)!=1:
            raise ValueError(f"Unexpected upstream source change in {path.name}: {old}")
        source=source.replace(old,new)
    module=ModuleType(name)
    module.__file__=str(path)
    sys.modules[name]=module
    exec(compile(source,str(path),"exec"),module.__dict__)
    return module


def _path_state(state,prefix):
    return {name.removeprefix(prefix+"."):tensor for name,tensor in state.items()
            if name.startswith(prefix+".")}


def clean_caption(captions):
    text=caption_text(captions).lower()
    text=re.sub(r'([.!"()*#:;~])'," ",text)
    return " ".join(text.split()[:50])


class CSM:
    def __init__(self,settings):
        import torch
        from torch import nn
        from transformers import BertTokenizer

        start=perf_counter()
        models=root()
        checkpoint=models/"fashioniq_tuned_clip_best.pt"
        if file_hash(checkpoint)!=WEIGHT:
            raise ValueError("FashionIQ CSMCIR checkpoint digest mismatch")
        checkout=settings.model_cache/"sources/CSMCIR"
        current=subprocess.check_output(["git","-C",str(checkout),"rev-parse","HEAD"],text=True).strip()
        dirty=subprocess.check_output(["git","-C",str(checkout),"status","--porcelain","--untracked-files=no"],text=True)
        if current!=SOURCE or dirty.strip():
            raise ValueError("CSMCIR upstream source differs from the pinned release")
        self.torch=torch
        self.device=torch.device("cuda" if settings.device!="cpu" and torch.cuda.is_available() else "cpu")
        if settings.device=="cuda" and self.device.type!="cuda":
            raise RuntimeError("CUDA unavailable")
        sources=checkout/"src"
        base=sources/"lavis/models"
        eva=vendor("cuelens_csm_eva",base/"eva_vit.py",(
            ("from lavis.common.dist_utils import download_cached_file",""),
            ("torch.linspace(0, drop_path_rate, depth)","torch.linspace(0, drop_path_rate, depth, device='cpu')"),
        ))
        qf=vendor("cuelens_csm_bert",base/"blip2_models/Qformer.py",(
            ("from transformers.modeling_utils import (","from transformers.modeling_utils import ("),
            ("    apply_chunking_to_forward,\n    find_pruneable_heads_and_indices,\n    prune_linear_layer,\n)\n",
             ")\nfrom transformers.pytorch_utils import apply_chunking_to_forward, find_pruneable_heads_and_indices, prune_linear_layer\n"),
        ))
        raw=torch.load(checkpoint,map_location="cpu",mmap=True,weights_only=True)
        if set(raw)!={"epoch",MODEL_KEY}:
            raise ValueError(f"Unexpected checkpoint keys {list(raw)}")
        state=raw[MODEL_KEY]
        cross=[i for i in range(12) if f"Qformer.bert.encoder.layer.{i}.crossattention.self.key.weight" in state]
        if cross!=[0,2,4,6,8,10]:
            raise ValueError("CSMCIR Q-Former cross-attention layers differ from the validation config")
        if any(tuple(state[k].shape)!=v for k,v in {"query_tokens":(1,32,768),"vision_proj.weight":(256,768),
                  "text_proj.weight":(256,768),"ln_vision.weight":(1408,),
                  "Qformer.bert.embeddings.word_embeddings.weight":(30523,768)}.items()):
            raise ValueError("CSMCIR checkpoint dimensions do not match EVA-G / Q-Former")
        cfg=qf.BertConfig(vocab_size=30523,hidden_size=768,num_attention_heads=12,num_hidden_layers=12,intermediate_size=3072)
        cfg.encoder_width=1408
        cfg.add_cross_attention=True
        cfg.cross_attention_freq=2
        cfg.query_length=32
        with torch.device("meta"):
            self.visual_encoder=eva.VisionTransformer(img_size=224,patch_size=14,use_mean_pooling=False,
                embed_dim=1408,depth=39,num_heads=16,mlp_ratio=4.3637,qkv_bias=True,
                drop_path_rate=0,norm_layer=partial(nn.LayerNorm,eps=1e-6),use_checkpoint=False)
            self.bert=qf.BertModel(cfg,add_pooling_layer=False)
            self.ln_vision=nn.LayerNorm(1408)
            self.vision_proj=nn.Linear(768,256)
            self.text_proj=nn.Linear(768,256)
        for prefix,model in (("visual_encoder",self.visual_encoder),("Qformer.bert",self.bert),
                             ("ln_vision",self.ln_vision),("vision_proj",self.vision_proj),("text_proj",self.text_proj)):
            model.load_state_dict(_path_state(state,prefix),strict=True,assign=True)
            model.eval().requires_grad_(False).to(self.device)
        if self.device.type=="cpu":
            self.visual_encoder.float()
        self.Qformer=SimpleNamespace(bert=self.bert)
        self.query_tokens=state["query_tokens"].to(self.device)
        self.max_txt_len=32
        self.tokenizer=BertTokenizer(vocab_file=str(models/"bert-vocab.txt"),do_lower_case=True,truncation_side="right")
        self.tokenizer.add_special_tokens({"bos_token":"[DEC]"})
        if len(self.tokenizer)!=30523:
            raise ValueError("Unexpected BERT vocabulary length")
        prep=source_root()/"src/data_utils.py"
        preprocess=import_source("cuelens_csm_targetpad",prep).targetpad_transform(1.25,224)
        self.preprocess=preprocess
        owner=base/"blip2_models/blip2_qformer_cir_align_prompt_csmcir.py"
        upstream=next(n for n in ast.parse(owner.read_text(encoding="utf8")).body if isinstance(n,ast.ClassDef))
        scope={"torch":torch,"F":torch.nn.functional}
        for key in ("inference","extract_target_caption_features"):
            tree=next(n for n in upstream.body if isinstance(n,ast.FunctionDef) and n.name==key)
            exec(compile(ast.Module(body=[tree],type_ignores=[]),str(owner),"exec"),scope)
        self.upstream=scope
        self.load_ms=(perf_counter()-start)*1000
        self.identity={"name":MATURE,"reference":"https://huggingface.co/peng12138/CSMCIR",
            "repo":SOURCE,"revision":REVISION,"sha256":WEIGHT,"checkpoint_key":MODEL_KEY,
            "epoch":int(raw["epoch"]),"encoding":"EVA-G 224, 32x256 target tokens, max inner product",
            "caption_policy":"No extra text on either side. Official query function ignores text_cot; official README describes no-caption setting.",
            "model_contract":"Stock validator expects a different dictionary key. Inference-used state tensors are loaded strictly from the published key.",
            "tokenizer_sha256":file_hash(models/"bert-vocab.txt"),"precision":"checkpoint EVA weights with fp16 autocast on CUDA"}
        del state,raw

    def maybe_autocast(self):
        return self.torch.autocast(self.device.type,dtype=self.torch.float16,enabled=self.device.type=="cuda")

    def inputs(self,images):
        return self.torch.stack([self.preprocess(i) for i in images]).to(self.device)

    def patches(self,images):
        torch=self.torch
        with torch.inference_mode():
            x,_=self.upstream["extract_target_caption_features"](self,self.inputs(images),[""]*len(images))
        values=x.float().cpu().numpy()
        if not np.isfinite(values).all() or not np.allclose(np.linalg.norm(values,axis=-1),1,atol=.0002):
            raise ValueError("Invalid CSMCIR gallery embedding")
        return values

    def reference(self,image):
        with self.torch.inference_mode(),self.maybe_autocast():
            return self.ln_vision(self.visual_encoder(self.inputs([image]))).float()

    def query_from_reference(self,reference,captions):
        torch=self.torch
        with torch.inference_mode():
            q=self.query_tokens
            text=self.tokenizer([clean_caption(captions)],padding="max_length",truncation=True,
                                max_length=self.max_txt_len,return_tensors="pt").to(self.device)
            query_mask=torch.ones(q.shape[:-1],dtype=torch.long,device=self.device)
            ref_mask=torch.ones(reference.shape[:-1],dtype=torch.long,device=self.device)
            x=self.bert(text.input_ids,query_embeds=q,attention_mask=torch.cat((query_mask,text.attention_mask),dim=1),
                        encoder_hidden_states=reference,encoder_attention_mask=ref_mask,
                        return_dict=True).last_hidden_state
            v=torch.nn.functional.normalize(self.text_proj(x[:,32,:]),dim=-1)[0]
            if not bool(torch.isfinite(v).all()):
                raise ValueError("Non-finite CSMCIR query")
        return v

    def query(self,image,captions):
        return self.query_from_reference(self.reference(image),captions)

    def parity(self,image,captions,patches):
        torch=self.torch
        with torch.inference_mode():
            source=self.reference(image)
            tokens=torch.as_tensor(patches,device=self.device)
            actual=(tokens@self.query_from_reference(source,captions)).max(dim=-1).values
            expected=self.upstream["inference"](self,source,tokens,[clean_caption(captions)],[""])
            err=float(torch.max(torch.abs(actual-expected)))
            if err>1e-5 or not torch.equal(actual.argsort(descending=True),expected.argsort(descending=True)):
                raise ValueError(f"Upstream CSMCIR candidate order differs, max delta {err}")
        return err
