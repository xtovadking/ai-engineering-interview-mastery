import math
def check_age_shift(reference,current,threshold=.2,min_count=40):
    if not 0<=threshold<=1 or min_count<1:raise ValueError("Invalid threshold")
    if len(reference)<min_count or len(current)<min_count:return {"status":"insufficient_data","distance":None}
    def hist(rows):
        if any(not math.isfinite(x) or x<0 for x in rows):raise ValueError("Invalid age")
        n=len(rows);return [sum(x<2 for x in rows)/n,sum(2<=x<12 for x in rows)/n,sum(x>=12 for x in rows)/n]
    d=sum(abs(a-b) for a,b in zip(hist(reference),hist(current)))/2
    return {"status":"shift_detected" if d>=threshold else "stable","distance":round(d,10)}
