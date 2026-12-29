import argparse,numpy as np
MODEL="laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
REVISION="1a25a446712ba5ee05982a381eed697ef9b435cf"
def load_encoder(download=False):
    from transformers import CLIPProcessor,CLIPModel
    p=CLIPProcessor.from_pretrained(MODEL,revision=REVISION,local_files_only=not download,use_fast=False)
    m=CLIPModel.from_pretrained(MODEL,revision=REVISION,local_files_only=not download).eval()
    return p,m
def rank_authorized(catalog,image_embeddings,query_embedding,tenant,k=3):
    def array(x):return np.asarray(x.detach().cpu() if hasattr(x,"detach") else x,dtype=float)
    a,q=array(image_embeddings),array(query_embedding)
    if len(a)!=len(catalog) or a.ndim!=2 or q.shape!=(a.shape[1],) or k<1 or not np.isfinite(a).all() or not np.isfinite(q).all() or np.linalg.norm(q)==0:raise ValueError("Invalid embedding")
    scores=[]
    for item,v in zip(catalog,a):
        if item["tenant"]==tenant and np.linalg.norm(v)>0:scores.append((item["id"],float(v@q/(np.linalg.norm(v)*np.linalg.norm(q)))))
    return sorted(scores,key=lambda x:(-x[1],x[0]))[:k]
def evaluate(download=False):
    import torch,json
    from PIL import Image
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from eaep.cases.catalog_fixture import load
    with TemporaryDirectory() as root:
        catalog,_=load(root)
        processor,model=load_encoder(download)
        images=[]
        for item in catalog:
            with Image.open(item["image"]) as image:images.append(image.convert("RGB"))
        targets=[item for item in catalog if item["tenant"]=="a"]
        queries=[f'a {item["color"]} {item["shape"]}' for item in targets]
        with torch.inference_mode():
            o=model(**processor(text=queries,images=images,padding=True,return_tensors="pt"))
        results=[]
        for i,target in enumerate(targets):
            ranked=rank_authorized(catalog,o.image_embeds,o.text_embeds[i],"a",k=3)
            if len(ranked)!=3 or any(not x.startswith("a") for x,_ in ranked):
                raise RuntimeError("Tenant filtering or result size failed")
            # Query image itself exercises aligned image-to-image ranking in the same space.
            image_index=next(j for j,item in enumerate(catalog) if item["id"]==target["id"])
            visual=rank_authorized(catalog,o.image_embeds,o.image_embeds[image_index],"a",k=3)
            if target["id"] not in [x for x,_ in visual] or any(not x.startswith("a") for x,_ in visual):
                raise RuntimeError("Image self retrieval or scope failure")
            results.append({"query":queries[i],"target":target["id"],"ranked":[x for x,_ in ranked],"hit_at_3":target["id"] in [x for x,_ in ranked]})
        recall=sum(x["hit_at_3"] for x in results)/len(results)
        return {"model":MODEL,"revision":REVISION,"mode":"real_local_CLIP_synthetic_shapes","image_count":len(catalog),"queries":results,"recall_at_3":recall,"criteria":{"recall_at_3_min":.8},"qualified_for_lab":recall>=.8,"all_scope_and_self_retrieval_checks":True,"production_approved":False}

if __name__=="__main__":
    import json
    from pathlib import Path
    ap=argparse.ArgumentParser();ap.add_argument("--download",action="store_true");a=ap.parse_args()
    result=evaluate(a.download);Path("reports/multimodal_eval.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
