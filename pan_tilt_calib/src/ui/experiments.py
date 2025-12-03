from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List

@dataclass
class ExpDef:
    id: str
    title: str
    description: str
    grid: Dict[str, List]     # nested dot keys -> list of values
    duration_sec: float

def flatten_grid(grid: Dict[str, list]) -> List[dict]:
    # dot.notation keys -> nested dicts per combo
    import itertools
    keys = list(grid.keys())
    combos = itertools.product(*[grid[k] for k in keys])
    outs = []
    for combo in combos:
        d = {}
        for k, val in zip(keys, combo):
            cur = d
            parts = k.split(".")
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            cur[parts[-1]] = val
        outs.append(d)
    return outs

def registry(base_cfg: dict) -> List[ExpDef]:
    return [
        ExpDef(
          id="A1",
          title="Laser cadence vs accuracy",
          description="Vary laser.interval_frames and measure reproj/offset/depth",
          grid={"laser.interval_frames": [10,25,50,100,200]},
          duration_sec=20.0
        ),
        ExpDef(
          id="A2",
          title="Backlash necessity",
          description="Vary deadband_deg; watch reversal spikes & settling",
          grid={"backlash.deadband_deg": [0.0, 0.1, 0.3, 0.5]},
          duration_sec=25.0
        ),
        ExpDef(
          id="B5",
          title="Downsample vs RMSE/FPS",
          description="Downsample sweep for SGBM",
          grid={"stereo_sgbm.downsample": [1.0, 0.75, 0.5, 0.375, 0.25]},
          duration_sec=20.0
        ),
        # Add others (B4, C7, C8, D10, E14, etc.) similarly
    ]
