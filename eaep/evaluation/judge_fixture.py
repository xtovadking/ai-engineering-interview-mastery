"""Curated replay fixture -- deliberately two false rejections, NOT inference evidence."""
from eaep.evaluation.golden import load_golden
def replay():
    # Independent hand-coded negative example for exercising rubric logic.
    judgments={"g01":True,"g02":False,"g03":False,"g04":False,"g05":False,"g06":False,"g07":False}
    return {r["case_id"]:{"reference":r["reference_supported"],"predicted":judgments[r["case_id"]]} for r in load_golden() if r["reference_supported"] is not None}
