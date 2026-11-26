"""Patch extraction and attribute-conditioned local similarity."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.color import rgb2lab

from cuelens.features import describe, normalized
from cuelens.opt_rank import relative
from cuelens.phase5.foreground import foreground
from utils.cache import fingerprint

PREPROCESS="letterbox-rgb-feat-v1"
DINO_SCALE=224


@dataclass
class Patches:
    vectors: np.ndarray
    coordinates: np.ndarray
    structure: np.ndarray
    cls: np.ndarray
    mean: np.ndarray
    lab: np.ndarray
    texture: np.ndarray
    hsv: np.ndarray
    foreground_score: float

    def payload(self):
        return vars(self) | {"foreground_score": np.float32(self.foreground_score)}

    @classmethod
    def from_file(cls, path):
        with np.load(path,allow_pickle=False) as data:
            return cls(**{k:data[k] for k in data.files})


def lab_histogram(image, weights):
    tile=image.convert("RGB").resize((64,64),Image.Resampling.BILINEAR)
    lab=rgb2lab(np.asarray(tile)).reshape(-1,3)
    mask=np.asarray(Image.fromarray(weights).resize((64,64),Image.Resampling.NEAREST)).ravel()
    if not mask.any():
        mask=np.ones(64*64,dtype=bool)
    values=np.clip(lab,[0.,-96.,-96.],[99.99,95.99,95.99])
    histogram,_=np.histogramdd(values[mask],bins=(8,12,12),range=((0.,100.),(-96.,96.),(-96.,96.)))
    # Smooth adjacent bins in Lab so nearby colors can contribute despite quantisation.
    mass=ndimage.gaussian_filter(histogram,sigma=.65,mode="nearest")
    return np.sqrt(mass.ravel()/max(mass.sum(),1e-12)).astype(np.float32)


def letterbox(image, size, patch):
    if size%patch:
        raise ValueError("resolution must be divisible by patch size")
    image=image.convert("RGB")
    w,h=image.size
    ratio=size/max(w,h)
    d=(max(1,round(w*ratio)),max(1,round(h*ratio)))
    fg=foreground(image)
    x,y=(size-d[0])//2,(size-d[1])//2
    tile=image.resize(d,Image.Resampling.BICUBIC)
    array=np.asarray(tile).astype("f")/255
    tensor=np.zeros((size,size,3),dtype="f")
    tensor[:]=[.485,.456,.406]
    tensor[y:y+d[1],x:x+d[0]]=array
    valid=np.zeros((size,size),dtype="f")
    mask=np.asarray(Image.fromarray(fg.mask).resize(d,Image.Resampling.NEAREST))
    valid[y:y+d[1],x:x+d[0]]=mask
    gray=.299*array[:,:,0]+.587*array[:,:,1]+.114*array[:,:,2]
    gradient=np.zeros((size,size),dtype="f")
    grad=np.zeros_like(gray)
    grad[:,1:]+=np.abs(np.diff(gray,axis=1))
    grad[1:,:]+=np.abs(np.diff(gray,axis=0))
    gradient[y:y+d[1],x:x+d[0]]=grad
    side=size//patch
    avg=lambda a:a.reshape(side,patch,side,patch).mean(axis=(1,3)).ravel()
    yy,xx=np.mgrid[0:side,0:side]
    coordinates=np.stack(((xx+.5)*patch,(yy+.5)*patch),axis=-1).reshape(-1,2)
    coordinates=(coordinates-[x,y])/np.array(d,dtype="f")
    keep=(avg(valid)>=.48)&np.all((coordinates>=0)&(coordinates<=1),axis=1)
    structure=avg(gradient*valid)
    return tensor,keep,coordinates[keep].astype("f"),structure[keep].astype("f"),fg


class PatchCache:
    def __init__(self, dino, model_id, directory, size=DINO_SCALE, *, persist=True):
        self.dino=dino
        self.directory=Path(directory)
        self.model_id=model_id
        self.size=size
        self.persist=persist
        self.hits=0
        self.calls=0
        self.feature_ms=0.
        self.memory={}

    def key(self,image_hash,box):
        return fingerprint({"image":image_hash,"box":list(box),"preprocess":PREPROCESS,
                            "model":self.model_id,"size":self.size})

    def _save(self, path, bundle):
        path.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=path.parent,suffix=".npz",delete=False) as temp:
            stage=Path(temp.name)
        try:
            np.savez_compressed(stage,**bundle.payload())
            stage.replace(path)
        finally:
            stage.unlink(missing_ok=True)

    def gather(self, requests):
        result={}
        pending={}
        for key,data in requests.items():
            self.calls+=1
            if key in self.memory:
                result[key]=self.memory[key];self.hits+=1;continue
            path=self.directory/(key+".npz")
            if self.persist and path.is_file():
                try:
                    result[key]=Patches.from_file(path);self.hits+=1
                    continue
                except (OSError,ValueError,KeyError):
                    pass
            pending[key]=data
        keys=list(pending)
        torch=self.dino.torch
        mark=perf_counter()
        config=self.dino.model.config
        patch=int(config.patch_size)
        registers=int(getattr(config,"num_register_tokens",0))
        for offset in range(0,len(keys),12):
            group=keys[offset:offset+12]
            prepared=[letterbox(pending[k],self.size,patch) for k in group]
            values=np.stack([i[0] for i in prepared])
            pixels=(values-np.array([.485,.456,.406],dtype="f"))/np.array([.229,.224,.225],dtype="f")
            pixels=torch.from_numpy(pixels.transpose(0,3,1,2)).to(self.dino.device)
            with torch.inference_mode():
                states=self.dino.model(pixel_values=pixels).last_hidden_state.float().cpu().numpy()
            for k,state,(_,valid,coords,activity,fg) in zip(group,states,prepared,strict=True):
                tokens=state[1+registers:]
                if len(tokens)!=len(valid):
                    raise ValueError("DINO patch-grid shape does not match special-token layout")
                selected=normalized(tokens[valid]).astype("float16")
                token_mean=normalized(tokens[valid].mean(axis=0)) if len(selected) else np.zeros_like(state[0])
                tile=pending[k]
                vec=Patches(selected,coords,activity,normalized(state[0]),token_mean,
                            lab_histogram(tile,fg.mask),describe(tile,"pattern"),describe(tile,"color",False),
                            .6+.4*fg.dominance if fg.reliable else .65)
                result[k]=vec
                if self.persist:
                    self._save(self.directory/(k+".npz"),vec)
        self.feature_ms+=(perf_counter()-mark)*1000
        for key,vec in result.items():
            if len(self.memory)>=384 and key not in self.memory: self.memory.pop(next(iter(self.memory)))
            self.memory[key]=vec
        return result


def spatial_weights(structure, weighted):
    if not len(structure):
        return np.empty(0,dtype=np.float32)
    if not weighted or not np.any(structure>0):
        return np.full(len(structure),1/len(structure),dtype=np.float32)
    floor=max(float(np.median(structure))*.3,.012)
    scores=np.minimum(np.maximum(structure,0),max(float(np.quantile(structure,.9)),floor))+floor
    return normalized_mass(scores)


def normalized_mass(scores):
    return np.asarray(scores,dtype=np.float32)/max(float(np.sum(scores)),1e-12)


def components(q, r, *, weighted=True, k=3, comparable_size=True):
    if not len(q.vectors) or not len(r.vectors):
        return None
    similarity=np.clip(normalized(q.vectors)@normalized(r.vectors).T,-1.,1.)
    top=min(max(1,k),similarity.shape[1])
    closest=np.argmax(similarity,axis=1)
    maxima=similarity[np.arange(len(closest)),closest]
    forward=np.partition(similarity,-top,axis=1)[:,-top:].mean(axis=1)
    a=spatial_weights(q.structure,weighted)
    return {
        "maxsim":float(maxima.mean()),"unweighted_topk":float(forward.mean()),"forward":float(a@forward),
        "reverse":float(similarity.max(axis=0).mean()),"reverse_allowed":bool(comparable_size),
        "maxima":maxima,"weights":a,"closest":closest,"q_n":len(q.vectors),"r_n":len(r.vectors),
    }


def local_raw(item, rho):
    blend=rho if item["reverse_allowed"] else 0.
    return (1.-blend)*item["forward"]+blend*item["reverse"]


def calibrated(item, config):
    raw=local_raw(item,config["rho"])
    coverage=float(item["weights"]@(item["maxima"]>=config["tau"]))
    mapped=relative(raw,config["patch"])
    return (1-config["beta"])*mapped+config["beta"]*coverage,raw,coverage


def evidence(q, r, item, limit=64):
    maxima=item["maxima"]
    order=np.argsort(-(np.maximum(0.,maxima)*item["weights"]), kind="stable")[:limit]
    return [{"query":[round(float(v),4) for v in q.coordinates[i]],
             "candidate":[round(float(v),4) for v in r.coordinates[item["closest"][i]]],
             "similarity":round(float(maxima[i]),5),"weight":round(float(item["weights"][i]),6)} for i in order]
