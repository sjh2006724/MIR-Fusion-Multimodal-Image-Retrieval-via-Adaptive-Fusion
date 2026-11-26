"""CSMCIR and CLIP4Cir full-gallery retrieval."""
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from filelock import FileLock
from cuelens.cir.dataset import CATEGORIES, file_hash, object_hash
from cuelens.cir.gallery import Gallery
from cuelens.cir.metrics import SUP, exact, fused_order
from cuelens.cir.supervised import Clip4Cir
from cuelens.cir.csm import CSM, MATURE
from evaluation.runs import atomic_json
from utils.cache import read_json
from utils.data_loader import decode_image

def output(settings):
    return settings.results / "fashioniq"

def previous(settings):
    return output(settings) / "clip4cir"

def gallery_data(data, root):
    return SimpleNamespace(output=root, ids=data.ids, image=data.image, files=data.files)

def galleries(data, root):
    return {c: Gallery(gallery_data(data, root), c) for c in CATEGORIES}


EQUAL="CSMCIR + CLIP4Cir equal"


DOM="CSMCIR + CLIP4Cir dominant"


SLICE=128


def folder(settings,scope,category):
    return output(settings)/f"csm-gallery-{scope}"/category


def build(settings,data,model,scope,category,batch=12):
    import faiss

    root=folder(settings,scope,category)
    root.mkdir(parents=True,exist_ok=True)
    ids=data.ids(category,scope)
    meta={"scope":scope,"category":category,"ids":ids,"identity":model.identity,"batch":batch,
          "image_manifest_sha256":file_hash(data.output/"manifest.json"),"device":str(model.device)}
    key=object_hash(meta)
    with FileLock(str(root/"build.lock"),timeout=0):
        if (root/"manifest.json").is_file():
            receipt=read_json(root/"manifest.json")
            if receipt["key"]!=key:
                raise ValueError("CSMCIR cache fingerprint changed")
            return receipt
        parts=root/"blocks"
        parts.mkdir(exist_ok=True)
        seal=parts/"config.json"
        if seal.is_file() and read_json(seal)["key"]!=key:
            raise ValueError("Resume checkpoint is part of another CSMCIR cache")
        atomic_json(seal,{"key":key,"config":meta})
        readings=[]
        for first in range(0,len(ids),SLICE):
            part=parts/f"{first:05}.npz"
            group=ids[first:first+SLICE]
            if not part.is_file():
                begin=perf_counter()
                values=np.concatenate([model.patches([data.image(i) for i in group[j:j+batch]])
                                       for j in range(0,len(group),batch)])
                elapsed=(perf_counter()-begin)*1000
                stage=part.with_suffix(".partial")
                with stage.open("wb") as handle:
                    np.savez(handle,x=values,ms=elapsed)
                stage.replace(part)
            readings.append(part)
            if first%(SLICE*8)==0:
                print(scope,category,first+len(group),"/",len(ids),flush=True)
        staged=root/"vectors.partial"
        matrix=np.lib.format.open_memmap(staged,dtype=np.float32,mode="w+",shape=(len(ids),32,256))
        index=faiss.IndexFlatIP(256)
        encode_ms=0
        tick=perf_counter()
        for first,part in zip(range(0,len(ids),SLICE),readings,strict=True):
            with np.load(part,allow_pickle=False) as f:
                values=f["x"]
                matrix[first:first+len(values)]=values
                index.add(values.reshape(-1,256))
                encode_ms+=float(f["ms"])
        matrix.flush()
        del matrix
        staged.replace(root/"vectors.npy")
        faiss.write_index(index,str(root/"Flat.faiss"))
        receipt={"key":key,"config":meta,"encode_ms":encode_ms,"index_ms":(perf_counter()-tick)*1000,
            "vectors_sha256":file_hash(root/"vectors.npy"),"index_sha256":file_hash(root/"Flat.faiss"),
            "index_bytes":(root/"Flat.faiss").stat().st_size,"index_rows":index.ntotal,
            "score":"Exact MaxSim across the 32 per-image vectors; Flat index rows map by row // 32"}
        atomic_json(root/"manifest.json",receipt)
        return receipt


class MultiGallery:
    def __init__(self,settings,data,model,scope,category):
        root=folder(settings,scope,category)
        self.report=read_json(root/"manifest.json")
        self.ids=np.asarray(data.ids(category,scope))
        if self.ids.tolist()!=self.report["config"]["ids"] or self.report["config"]["identity"]!=model.identity:
            raise ValueError("CSMCIR gallery IDs or model differ")
        self.vectors=np.load(root/"vectors.npy",allow_pickle=False,mmap_mode="r")
        if self.vectors.shape!=(len(self.ids),32,256):
            raise ValueError("Unexpected cached CSMCIR vector shape")
        self.row={str(i):j for j,i in enumerate(self.ids)}
        self.model=model
        self._tensor=None

    def rank(self,vec,excluded=()):
        torch=self.model.torch
        if self._tensor is None:
            self._tensor=torch.from_numpy(np.array(self.vectors)).to(self.model.device)
        with torch.inference_mode():
            scores=(self._tensor@vec).max(dim=-1).values.cpu().numpy()
        allowed=np.flatnonzero(~np.isin(self.ids,excluded))
        order=allowed[np.lexsort((self.ids[allowed],-scores[allowed]))]
        return order,scores

    def ann(self,vec,k,excluded=()):
        """Reuse the exact per-token Flat index with prefix expansion and image-ID deduplication."""
        import faiss

        root=Path(self.vectors.filename).parent
        if not hasattr(self,"_index"):
            self._index=faiss.read_index(str(root/"Flat.faiss"))
        search=min(self._index.ntotal,max(k*4,k+64))
        excluded=set(excluded)
        query=np.ascontiguousarray(vec.detach().cpu().numpy()[None,:])
        while True:
            _,rows=self._index.search(query,search)
            unique=list(dict.fromkeys(int(r)//32 for r in rows[0] if r>=0 and self.ids[int(r)//32] not in excluded))
            if len(unique)>=k or search==self._index.ntotal:
                return unique[:k]
            search=min(self._index.ntotal,search*2)


def combined(orders,weights,size):
    order,scores,_=fused_order(orders,weights,size,k=60)
    return order,scores


class Ranker:
    def __init__(self,settings,data,methods=(SUP,MATURE)):
        self.settings,self.data=settings,data
        self.csm=CSM(settings) if any(m!=SUP for m in methods) else None
        self.clip=Clip4Cir(settings) if any(m!=MATURE for m in methods) else None
        self.clip_gallery=galleries(data,previous(settings)) if self.clip else {}
        self.csm_gallery={}
        self.phase={}

    def multi(self,c):
        if c not in self.csm_gallery:
            self.csm_gallery[c]=MultiGallery(self.settings,self.data,self.csm,"full",c)
        return self.csm_gallery[c]

    def rank(self,im,captions,c,exclude,methods,dominant=MATURE):
        result={}
        order_keys=any(m in (DOM,EQUAL) for m in methods)
        if SUP in methods or order_keys:
            g=self.clip_gallery[c]
            mark=perf_counter()
            result[SUP]=exact(g,self.clip.compose(im,captions),exclude)
            self.phase[SUP]=(perf_counter()-mark)*1000
        if MATURE in methods or order_keys:
            g=self.multi(c)
            mark=perf_counter()
            result[MATURE]=g.rank(self.csm.query(im,captions),exclude)
            self.phase[MATURE]=(perf_counter()-mark)*1000
        if order_keys:
            if not np.array_equal(g.ids,self.clip_gallery[c].ids):
                raise ValueError("CSMCIR and CLIP4Cir gallery order differs")
            orders={m:result[m][0] for m in (SUP,MATURE)}
            weights={m:(.75 if m==dominant else .25) for m in orders}
            if EQUAL in methods:
                result[EQUAL]=combined(orders,{SUP:.5,MATURE:.5},len(g.ids))
            if DOM in methods:
                result[DOM]=combined(orders,weights,len(g.ids))
        return g.ids,result
