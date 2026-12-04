import numpy as np


def vocal_intervals(audio, fps, first, count):
    # 20 ms hops and 40 ms analysis windows isolate pauses from transients.
    samples = np.pad(audio.astype(np.float32)/32768, (320, 320))
    if len(samples) < 640:
        return []
    active = []
    band = (np.fft.rfftfreq(640, 1/16000) >= 180) & (np.fft.rfftfreq(640, 1/16000) <= 3600)
    windows = np.lib.stride_tricks.sliding_window_view(samples, 640)[::320]
    hann = np.hanning(640).astype(np.float32)
    for start in range(0, len(windows), 1500):
        batch = windows[start:start+1500]*hann
        power = np.abs(np.fft.rfft(batch))**2
        rms = np.sqrt(np.mean(batch**2, axis=1))
        noise = max(.002, min(.028, np.percentile(rms, 30)*2.6))
        active.extend((rms >= noise) & (power[:, band].sum(1) >= .43*power.sum(1)))
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    merged = []
    for start, stop in edges.reshape(-1, 2):
        if merged and start-merged[-1][1] <= 8:
            merged[-1][1] = stop
        else:
            merged.append([start, stop])
    return [[first+round(int(a)*fps/50), min(first+count, first+round(int(b)*fps/50))]
            for a,b in merged if b-a >= 5]


def waveform(audio, rate):
    hop = max(1, rate//20)
    count = len(audio)//hop
    if not count:
        return {"hz": 20, "peaks": []}
    blocks = audio[:count*hop].reshape(count, hop, -1)
    low, high = blocks.min(axis=(1,2)), blocks.max(axis=(1,2))
    peaks = np.maximum(-low.astype(np.int32), high)/32768
    return {"hz": 20, "peaks": np.round(peaks, 4).tolist()}
