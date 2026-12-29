from collections import Counter

def deduplicate_events(
    events: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    unique: list[tuple[str, str]] = []
    for event in events:
        if event not in seen:
            seen.add(event)
            unique.append(event)
    return unique

def top_k_categories(
    categories: list[str], k: int
) -> list[tuple[str, int]]:
    if k < 0:
        raise ValueError("k must be nonnegative")
    if k == 0:
        return []
    counts = Counter(categories)
    return sorted(
        counts.items(), key=lambda item: (-item[1], item[0])
    )[:k]
