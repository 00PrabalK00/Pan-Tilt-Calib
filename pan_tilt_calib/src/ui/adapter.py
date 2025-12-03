from __future__ import annotations
import time, copy, json
from pathlib import Path
import numpy as np
from dataclasses import dataclass, asdict

from src.io.bus import RingBus
from src.viz.dashboard_matplotlib import Dashboard
from src.metrics.metrics import reprojection_error
from src.synth.images import render_grid_frame
# If you added SGBM code in your run, import the same builder function here.

@dataclass
class JobSpec:
    name: str
    base_cfg: dict
    overrides: dict        # nested keys: e.g. {"laser": {"interval_frames": 50}}
    duration_sec: float
    save_dir: Path
    want_figs: bool = True
    want_series: bool = True

@dataclass
class RunResult:
    ok: bool
    metrics: dict
    out_dir: str
    error: str | None = None

def deep_merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict):
            dst[k] = deep_merge(dst.get(k, {}), v)
        else:
            dst[k] = v
    return dst

class SimAdapter:
    """Wraps your existing sim+EKF+stereo pipeline for one run and collects metrics."""
    def __init__(self):
        pass

    def run_one(self, job: JobSpec) -> RunResult:
        import sys, subprocess, yaml
        try:
            job.save_dir.mkdir(parents=True, exist_ok=True)
            cfg = copy.deepcopy(job.base_cfg)
            cfg = deep_merge(cfg, job.overrides)
            cmd = [
                sys.executable, "scripts/run_dashboard.py",
                "--cfg", "-", "--duration", str(job.duration_sec),
                "--headless", "--out", str(job.save_dir)
            ]
            p = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                cwd=str(Path(__file__).resolve().parents[2])
            )
            cfg_yaml = yaml.safe_dump(cfg).encode()
            out_bytes, _ = p.communicate(input=cfg_yaml)
            (job.save_dir / "stdout.txt").write_text(out_bytes.decode(errors="ignore"))
            if p.returncode != 0:
                return RunResult(False, {}, str(job.save_dir), error=f"returncode={p.returncode}")
            mpath = job.save_dir / "metrics.json"
            if not mpath.exists():
                return RunResult(False, {}, str(job.save_dir), error="metrics.json not produced")
            metrics = json.loads(mpath.read_text())
            return RunResult(True, metrics, str(job.save_dir))
        except Exception as e:
            return RunResult(False, {}, str(job.save_dir), error=str(e))
