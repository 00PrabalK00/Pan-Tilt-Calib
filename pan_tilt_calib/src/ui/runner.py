from __future__ import annotations
from PyQt6.QtCore import QThread, pyqtSignal
from pathlib import Path
import time, json, datetime
from .adapter import SimAdapter, JobSpec

class RunWorker(QThread):
    progress = pyqtSignal(dict)   # emits {"stage":..., "msg":...}
    finished = pyqtSignal(dict)   # emits summary

    def __init__(self, base_cfg: dict, queue: list[dict], out_root: Path):
        super().__init__()
        self.base_cfg = base_cfg
        self.queue = queue
        self.out_root = out_root
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        adapter = SimAdapter()
        all_results = []
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        root = self.out_root / stamp
        root.mkdir(parents=True, exist_ok=True)

        for i, job_def in enumerate(self.queue, 1):
            if self._stop: break
            name = job_def["name"]
            overrides = job_def["overrides"]
            dur = float(job_def["duration_sec"])
            out_dir = root / f"{i:03d}_{name}"
            self.progress.emit({"stage":"start", "msg":f"{i}/{len(self.queue)} {name}"})

            res = adapter.run_one(JobSpec(
                name=name, base_cfg=self.base_cfg, overrides=overrides,
                duration_sec=dur, save_dir=out_dir
            ))
            all_results.append({"name": name, "ok": res.ok, "metrics": res.metrics, "dir": res.out_dir, "err": res.error})
            # Flush summary after each job
            (root / "summary.json").write_text(json.dumps(all_results, indent=2))
            self.progress.emit({"stage":"done", "msg":f"{name} -> {res.out_dir}", "ok": res.ok})

        self.finished.emit({"root": str(root), "n": len(all_results)})
