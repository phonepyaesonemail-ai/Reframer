"""Map a Studio edit to the retained source-frame intervals."""


def frame_count(plan):
    return sum(e["end"]-e["start"]+1 for e in plan["entries"])


def source_spans(entries):
    """Return contiguous half-open source ranges in timeline order."""
    spans = []
    for entry in entries:
        start,stop = entry["start"],entry["end"]+1
        if spans and spans[-1][1]==start:
            spans[-1] = spans[-1][0],stop
        else:
            spans.append((start,stop))
    return spans
