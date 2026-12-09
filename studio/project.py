from copy import deepcopy

from pipeline.geometry import pose, same_shot_camera


def normalized(entry, frame):
    return (frame-entry["start"])/max(1,entry["end"]-entry["start"])


def trim_path(entry,start,end):
    segment = deepcopy(entry)
    segment.update(start=start,end=end)
    if entry.get("mode")=="split_stack" and entry.get("split_kind")!="cross_shot":
        for index,key in enumerate(("top_box","bottom_box")):
            if (entry.get(key) or {}).get("keyframes"):
                camera = trim_path({**same_shot_camera(entry,index),"mode":"crop"},start,end)
                segment[key].update(keyframes=camera["keyframes"],interpolation=camera["interpolation"])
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
