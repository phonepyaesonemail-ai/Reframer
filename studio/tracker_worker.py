"""Single-owner CUDA tracker with a bounded idle lifetime."""
from concurrent.futures import ThreadPoolExecutor
from threading import Lock, Timer
from time import monotonic


class TrackerWorker:
    def __init__(self,ttl=120):
        self.ttl = ttl
        self.executor = ThreadPoolExecutor(max_workers=1,thread_name_prefix="studio-tracker")
        self.lock = Lock()
        self.backend = self.reader = self.timer = self.source = None
        self.used = 0.
        self.exports = 0
        self.closed = False

    def _get(self):
        from pipeline.point_tracker import create_backend

        if self.backend is None:
            self.backend = create_backend(interactive=True)
        return self.backend

    def _warm(self):
        import numpy as np
        from pipeline.point_tracker import INTERACTIVE_SIZE

        w,h = INTERACTIVE_SIZE
        self._get().predict(np.zeros((2,h,w,3),dtype=np.uint8),0,.5,.5,.012,.017)
        self._touch()

    def warm(self):
        with self.lock:
            if not self.closed and not self.exports:
                return self.executor.submit(self._warm)

    def _touch(self):
        self.used = monotonic()
        if self.timer:
            self.timer.cancel()
        self.timer = Timer(self.ttl,self._schedule_expiry)
        self.timer.daemon = True
        self.timer.start()

    def _schedule_expiry(self):
        with self.lock:
            if not self.closed:
                self.executor.submit(self._expire)

    def _expire(self):
        if monotonic()-self.used>=self.ttl:
            self._evict()

    def _evict(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        if self.reader:
            self.reader.close()
            self.reader = self.source = None
        if self.backend:
            self.backend.close()
            self.backend = None

    def _track(self,path,entry,seed,plan,origin):
        from pipeline.point_tracker import track_point_in_shot
        from pipeline.video_io import FrameReader

        try:
            if path!=self.source:
                if self.reader:
                    self.reader.close()
                self.reader = FrameReader(path,cache=80)
                self.source = path
            return track_point_in_shot(path,entry["start"],entry["end"],*seed,geometry=plan,
                style=plan.get("style","cinema_balanced"),backend=self._get(),
                reader=self.reader,origin=origin,entry=entry)
        finally:
            self._touch()

    def track(self,path,entry,seed,plan,origin):
        with self.lock:
            if self.exports or self.closed:
                raise RuntimeError("Object tracking is paused during export")
            future = self.executor.submit(self._track,path,entry,seed,plan,origin)
        return future.result()

    def begin_export(self):
        with self.lock:
            self.exports += 1
            future = self.executor.submit(self._evict)
        future.result()

    def evict(self):
        with self.lock:
            future = self.executor.submit(self._evict)
        future.result()

    def end_export(self):
        with self.lock:
            self.exports -= 1

    def close(self):
        with self.lock:
            self.closed = True
            future = self.executor.submit(self._evict)
        future.result()
        self.executor.shutdown()
