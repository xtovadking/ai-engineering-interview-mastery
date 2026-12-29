from collections import Counter
def recommend(catalog,events,tenant,user,cutoff,k=3,candidate_limit=5,personalized=True):
    if not 1<=k<=candidate_limit:raise ValueError("Invalid ranking limit")
    items={x["id"]:x for x in catalog if x["tenant"]==tenant}
    history=[e for e in events if e["tenant"]==tenant and e["time"]<cutoff and e["item_id"] in items]
    seen={e["item_id"] for e in history if e["user"]==user}
    preference=Counter(items[e["item_id"]]["category"] for e in history if e["user"]==user)
    popularity=Counter(e["item_id"] for e in history)
    candidates=sorted((i for i in items if i not in seen),key=lambda i:(-popularity[i],i))[:candidate_limit]
    return sorted(candidates,key=lambda i:(-(preference[items[i]["category"]] if personalized else 0),-popularity[i],i))[:k]
def evaluate(catalog,events,personalized=True):
    targets=[e for e in events if e["time"]>=10]
    ranks=[]
    for e in targets:
        ranked=recommend(catalog,events,e["tenant"],e["user"],10,personalized=personalized)
        ranks.append(ranked.index(e["item_id"])+1 if e["item_id"] in ranked else None)
    if not ranks:raise ValueError("No holdout events")
    return {"recall_at_3":sum(x is not None for x in ranks)/len(ranks),"mrr_at_3":sum(1/x if x else 0 for x in ranks)/len(ranks),"targets":len(ranks)}
