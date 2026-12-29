import csv
from pathlib import Path
from collections.abc import Mapping

def weighted_score(ratings: Mapping[str, int]) -> float:
    with Path(__file__).with_name("rubrics.csv").open(encoding="utf-8") as f:
        weights = {row["competency"]: int(row["weight"]) for row in csv.DictReader(f)}
    if sum(weights.values()) != 100 or set(ratings) != set(weights):
        raise ValueError("Ratings must cover the complete 100-point rubric")
    if any(type(value) is not int or not 0 <= value <= 4 for value in ratings.values()):
        raise ValueError("Ratings must be integers from 0 to 4")
    return sum(weights[key] * ratings[key] / 4 for key in weights)
