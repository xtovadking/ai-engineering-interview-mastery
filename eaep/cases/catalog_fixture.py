from pathlib import Path
def load(root="artifacts/catalog"):
    from PIL import Image,ImageDraw
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    catalog=[]
    for tenant in ("a","b"):
        for i,(color,shape,category) in enumerate([("red","rectangle","office"),("blue","ellipse","office"),("green","rectangle","garden"),("yellow","ellipse","garden"),("purple","rectangle","office"),("orange","ellipse","home")]):
            item=f"{tenant}{i+1}";path=root/f"{item}.png"
            im=Image.new("RGB",(64,64),"white");d=ImageDraw.Draw(im);getattr(d,shape)((10,10,54,54),fill=color);im.save(path)
            catalog.append(dict(id=item,tenant=tenant,category=category,image=str(path),color=color,shape=shape))
    events=[dict(tenant=t,user=u,item_id=f"{t}{i}",time=tm) for t in ("a","b") for u,sequence in [("u1",[(1,1),(2,3),(5,12)]),("u2",[(3,1),(4,2),(6,13)])] for i,tm in sequence]
    return catalog,events
