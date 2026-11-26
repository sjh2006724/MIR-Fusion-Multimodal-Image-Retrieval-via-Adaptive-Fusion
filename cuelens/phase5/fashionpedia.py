"""Fashionpedia's official validation sample, selectively read from the image archive."""

import io
import struct
import time
import zlib
import zipfile
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from config import ROOT
from cuelens.phase5.abo import connected_groups
from cuelens.phase5.paco_audit import mask_for
from evaluation.near_duplicates import perceptual_hash
from evaluation.runs import atomic_json
from utils.cache import read_json
from utils.data_loader import decode_image

ARCHIVE="https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip"
ARCHIVE_SIZE=236499034
CATEGORIES={"shirt, blouse":"shirt","top, t-shirt, sweatshirt":"t-shirt","dress":"dress","pants":"pants",
            "jacket":"jacket","skirt":"skirt","coat":"coat","cardigan":"cardigan","sweater":"sweater",
            "shorts":"shorts","bag, wallet":"handbag","scarf":"scarf","shoe":"shoe"}
PATTERNS={"plain (pattern)":"solid","abstract":"abstract","check":"checked","dot":"dotted","floral":"floral",
          "geometric":"geometric","stripe":"striped","houndstooth (pattern)":"houndstooth",
          "herringbone (pattern)":"herringbone","chevron":"chevron","paisley":"paisley"}


def range_bytes(start,size):
    if size==0: return b""
    end=min(ARCHIVE_SIZE,start+size)-1
    if end<start: return b""
    request=Request(ARCHIVE,headers={"Range":f"bytes={start}-{end}","User-Agent":"CueLens data research"})
    with urlopen(request,timeout=16) as response:
        if response.status!=206 or not response.headers.get("Content-Range","").startswith(f"bytes {start}-{end}/"):
            raise OSError("Fashionpedia server did not honour the bounded Range")
        value=response.read(end-start+2)
    if len(value)!=end-start+1: raise OSError("Fashionpedia truncated Range")
    return value


class RemoteArchive(io.RawIOBase):
    def __init__(self): self.location=0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.location
    def seek(self,offset,whence=0):
        self.location=(self.location if whence==1 else ARCHIVE_SIZE if whence==2 else 0)+offset
        return self.location
    def read(self,size=-1):
        data=range_bytes(self.location,min(1_400_000,ARCHIVE_SIZE-self.location) if size<0 else size)
        self.location+=len(data)
        return data


def directory():
    with zipfile.ZipFile(RemoteArchive()) as z:
        return {a.filename.rsplit("/",1)[-1]:a for a in z.infolist() if not a.is_dir()}


def member_bytes(info):
    if info.file_size>1_650_000: raise ValueError("fashion source image above configured download limit")
    data=range_bytes(info.header_offset, info.compress_size+1024)
    sig,_,_,_,_,_,_,_,_,name_size,extra=struct.unpack("<IHHHHHIIIHH",data[:30])
    start=30+name_size+extra
    if sig!=0x04034b50 or start+info.compress_size>len(data):
        raise ValueError("invalid ZIP local header")
    compressed=data[start:start+info.compress_size]
    if info.compress_type not in (zipfile.ZIP_DEFLATED,zipfile.ZIP_STORED): raise ValueError("ZIP compression unavailable")
    raw=zlib.decompress(compressed,-15) if info.compress_type==zipfile.ZIP_DEFLATED else compressed
    if len(raw)!=info.file_size or zlib.crc32(raw)!=info.CRC: raise ValueError("member CRC mismatch")
    return raw


def candidates(path, seed, budget, *, supplement=False):
    dataset=read_json(path)
    cats={a["id"]:CATEGORIES[a["name"]] for a in dataset["categories"] if a["name"] in CATEGORIES and a["level"]==2}
    attr={a["id"]:PATTERNS[a["name"]] for a in dataset["attributes"] if a["name"] in PATTERNS}
    attrs_all={a["id"]:a["name"] for a in dataset["attributes"] if a["supercategory"]=="textile pattern"}
    lic={a["id"]:a["url"] for a in dataset["licenses"] if "creativecommons.org/licenses/" in a["url"] and "-nd/" not in a["url"]}
    photos={a["id"]:a for a in dataset["images"]}
    rows=defaultdict(list)
    for ann in dataset["annotations"]:
        pat_ids={a for a in ann["attribute_ids"] if a in attrs_all}
        if len(pat_ids)!=1 or not isinstance(ann["segmentation"],list):
            continue
        pattern=attr.get(next(iter(pat_ids)))
        photo=photos[ann["image_id"]]
        category=cats.get(ann["category_id"])
        _,_,width,height=ann["bbox"]
        if not category or not pattern or photo["license"] not in lic or min(width,height)<(96 if supplement else 112) or ann["area"]/(width*height)<(.38 if supplement else .42):
            continue
        rows[category,pattern].append((photo,ann,lic[photo["license"]]))
    groups={k:v for k,v in rows.items() if len(v)>=(3 if supplement else 4)}
    rng=np.random.default_rng(seed)
    for key in sorted(groups): rng.shuffle(groups[key])
    chosen=[]
    used_images=set()
    # First take 22 known solids per category across the eligible garment types. Named prints get remaining slots.
    for index in range(5 if supplement else 22):
        for group, entries in sorted(groups.items()):
            if group[1]!="solid": continue
            add_next(chosen,used_images,group,entries)
    for index in range(26):
        if len(chosen)>=budget:break
        for group,entries in sorted(groups.items(),key=lambda item:(len(item[1]),item[0])):
            if group[1]=="solid": continue
            add_next(chosen,used_images,group,entries)
            if len(chosen)>=budget: break
    coverage=[{"category":k[0],"attribute":k[1],"annotations":len(v)} for k,v in sorted(rows.items())]
    return chosen[:budget],{"licensed_sources":len(lic),"images":len(photos),"attribute_coverage":coverage,
                            "color_ground_truth":"absent from the official ontology","selected":len(chosen[:budget])}


def add_next(out,seen,group,entries):
    while entries:
        photo,ann,license=entries.pop()
        if photo["id"] in seen:continue
        seen.add(photo["id"])
        out.append((group,photo,ann,license))
        return


def download_one(task,files,folder):
    (category,pattern),image,ann,license=task
    name=image["file_name"]
    ident=f"fp-{image['id']}"
    dest=folder/f"{ident}.jpg"
    try:
        if dest.is_file():
            raw=dest.read_bytes()
            cropped=decode_image(raw)
            # Store source-image duplicate hash beside the already processed JPEG.
            hashstr=dest.with_suffix(".phash").read_text(encoding="ascii")
        else:
            raw_src=member_bytes(files[name])
            decoded=decode_image(raw_src)
            if decoded.size!=(image["width"],image["height"]): raise ValueError("source orientation/size mismatch")
            x,y,w,h=ann["bbox"]
            box=(max(0,round(x)),max(0,round(y)),min(decoded.width,round(x+w)),min(decoded.height,round(y+h)))
            mask=mask_for(ann,box)
            if mask is None: raise ValueError("missing polygon")
            native=decoded.crop(box)
            cropped=Image.composite(native,Image.new("RGB",native.size,(235,235,235)),mask)
            tmp=dest.with_suffix(".partial")
            cropped.save(tmp,format="JPEG",quality=92)
            hashstr="".join(str(int(x)) for x in perceptual_hash(decoded))
            dest.with_suffix(".phash").write_text(hashstr,encoding="ascii")
            tmp.replace(dest);raw=dest.read_bytes()
        return {"item_id":ident,"image_id":str(image["id"]),"category":category,"path":dest.relative_to(ROOT).as_posix(),
                "source_url":image["original_url"],"archive":ARCHIVE,"archive_file":name,"license":license,
                "attributes":{"color":[],"pattern":[pattern],"material":[],"style":[]},"other_views":[],"variant_keys":[],
                "foreground_reliable":True,"dominance":min(1,ann["area"]/(ann["bbox"][2]*ann["bbox"][3])),
                "foreground_fraction":min(1,ann["area"]/(ann["bbox"][2]*ann["bbox"][3])),
                "width":cropped.width,"height":cropped.height,"box":[0,0,cropped.width,cropped.height],
                "sha256":sha256(raw).hexdigest(),"phash":hashstr,"bytes":len(raw), "annotation_id":ann["id"]},None
    except (OSError,ValueError,KeyError) as exc:
        return None,{"image_id":image["id"],"reason":str(exc)}


def download_jobs(tasks, files, folder, out, workers):
    folder.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    good,bad=[],[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(row,err) in enumerate(pool.map(download_one,tasks,[files]*len(tasks),[folder]*len(tasks)),1):
            if err:bad.append(err)
            else:good.append(row)
            if i%30==0: print("Fashionpedia",i,len(good),len(bad),flush=True)
    result=connected_groups(good,True) if good else []
    summary={"requested":len(tasks),"decoded":len(good),"deduplicated":len(result),"failed":len(bad),
             "seconds":time.perf_counter()-start,"source":"Fashionpedia validation official ZIP selective byte ranges",
             "protocol":"public garment masks applied offline to candidate and reference crops; no labels passed to ranker"}
    atomic_json(out/"fashionpedia-download.json",summary)
    atomic_json(out/"fashionpedia-failures.json",bad)
    atomic_json(out/"fashionpedia-products.json",result)
    return result,summary
