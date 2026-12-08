"""Atomic stage artifacts and durable, prefix-replayable shot journals."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from time import perf_counter, time_ns

from .media import read, save
from .schemas import VERSION

ENGINE_REVISION = "v6.2-scene-graph"


class ShotJournal:
    def __init__(self,path):
        self.path = path
        self.records = {}
        if not path.is_file():
            return
        with path.open("r+b") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    # A killed writer may have left a partial final record.
                    stream.truncate(stream.tell()-len(line))
                    break
                data = json.loads(line)
                self.records[data["id"]] = data

    def restore(self,index,shot):
        if index not in self.records:
            return None
        record = self.records[index]
        shot.update(record["shot"])
        return record

    def save(self,index,shot,state=None):
        data = {"id":index,"shot":shot}
        if state is not None:
            data["state"] = state
        payload = json.dumps(data,separators=(",",":"),allow_nan=False).encode()+b"\n"
        with self.path.open("ab") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())


class Checkpoint:
    def __init__(self,work,source,start,duration,*,resume=True,clean=False,settings=None):
        work = Path(work)
        self.root = work/"checkpoint"
        if clean and self.root.exists():
            if self.root.resolve()!=work.resolve()/"checkpoint":
                raise ValueError("Checkpoint directory resolves outside the project")
            shutil.rmtree(self.root)
        self.root.mkdir(exist_ok=True)
        self.manifest = self.root/"manifest.json"
        stat = source.stat()
        fingerprint = dict(source=str(source),size=stat.st_size,mtime_ns=stat.st_mtime_ns,
                           start=start,duration=duration,pipeline_version=VERSION,
                           engine=ENGINE_REVISION,settings=settings or {})
        previous = read(self.manifest) if self.manifest.is_file() else {}
        if resume and previous.get("fingerprint")==fingerprint:
            self.state = previous
        else:
            identifier = sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()[:12]
            self.state = dict(fingerprint=fingerprint,cache=f"{identifier}-{time_ns()}",stages={})
            save(self.manifest,self.state)
        self.folder = self.root/self.state["cache"]
        if not self.folder.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Invalid checkpoint directory")
        self.folder.mkdir(exist_ok=True)
        self.reused = []

    def journal(self,name):
        return ShotJournal(self.folder/f"{name}_shots.jsonl")

    def stage(self,timings,name,step,*,artifact=None,required=()):
        destination = self.folder/(artifact or f"{name}.json")
        initial = self.state["stages"].get(name,{})
        if (initial.get("status")=="complete" and destination.is_file()
                and all(item.is_file() and item.stat().st_size for item in required)):
            timings[name] = initial["seconds"]
            self.reused.append(name)
            print(f"Resumed {name} from checkpoint",flush=True)
            return read(destination)
        self.state["stages"][name] = {"status":"running"}
        save(self.manifest,self.state)
        print(f"Starting {name}",flush=True)
        start = perf_counter()
        result = step()
        elapsed = round(perf_counter()-start,3)
        save(destination,result)
        self.state["stages"][name] = {"status":"complete","seconds":elapsed}
        save(self.manifest,self.state)
        timings[name] = elapsed
        print(f"{name} finished in {elapsed:.3f}s",flush=True)
        return result
