from copy import deepcopy

from pipeline.geometry import pose


def normalized(entry, frame):
    return (frame-entry["start"])/max(1,entry["end"]-entry["start"])


def trim_path(entry,start,end):
    segment = deepcopy(entry)
    segment.update(start=start,end=end)
    if not entry.get("keyframes") or entry.get("interpolation")=="static":
        return segment
    if entry["interpolation"]=="ease_in_out":
        samples = range(start,end+1)
    else:
        span = entry["end"]-entry["start"]
        samples = sorted({start,end,*[entry["start"]+round(p["t_norm"]*span)
                         for p in entry["keyframes"] if start<=entry["start"]+
                         round(p["t_norm"]*span)<=end]})
    segment["keyframes"] = [dict(zip(("t_norm","x","y","zoom"),
                               (normalized(segment,f),*pose(entry,f)))) for f in samples]
    segment["interpolation"] = "linear"
    return segment
