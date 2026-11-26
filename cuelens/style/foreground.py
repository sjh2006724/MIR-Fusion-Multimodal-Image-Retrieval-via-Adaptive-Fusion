"""A conservative border-background heuristic shared by image audit and patch masks."""
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.color import rgb2lab


@dataclass(frozen=True)
class Foreground:
    mask: np.ndarray
    box: tuple[int,int,int,int]
    reliable: bool
    fraction: float
    dominance: float


def foreground(image):
    width,height=image.size
    thumb=image.convert("RGB").copy()
    thumb.thumbnail((112,112),Image.Resampling.BILINEAR)
    lab=rgb2lab(np.asarray(thumb))
    border=np.concatenate((lab[0],lab[-1],lab[:,0],lab[:,-1]))
    color=np.median(border,axis=0)
    distances=np.linalg.norm(border-color,axis=1)
    threshold=max(9.,float(np.quantile(distances,.8))+3.)
    raw=np.linalg.norm(lab-color,axis=2)>threshold
    closed=ndimage.binary_closing(raw,iterations=1,border_value=0)
    labels,count=ndimage.label(closed)
    if count==0:
        return Foreground(np.ones((height,width),dtype=bool),(0,0,width,height),False,0.,0.)
    counts=np.bincount(labels.ravel())
    counts[0]=0
    mask=ndimage.binary_fill_holes(labels==int(np.argmax(counts)))
    fraction=float(mask.mean())
    dominance=float(counts.max()/max(1,counts.sum()))
    reliable=.12<=fraction<=.89 and dominance>=.76 and np.quantile(distances,.8)<=18.
    full=np.asarray(Image.fromarray(mask).resize((width,height),Image.Resampling.NEAREST))
    if not reliable:
        return Foreground(np.ones((height,width),dtype=bool),(0,0,width,height),False,fraction,dominance)
    yy,xx=np.where(full)
    return Foreground(full,(int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)),True,fraction,dominance)
