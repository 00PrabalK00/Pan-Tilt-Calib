# pan_tilt_calib

This directory contains a tiny example layout for a pan-tilt calibration
project. Files are intentionally minimal stubs useful for demos and tests.

Structure:

- `config/default.yaml` - basic configuration values
- `src/core/kinematics.py` - kinematics helpers
- `src/synth/images.py` - simple synthetic image utilities
- `src/ekf/filter.py` - EKF stub
- `src/metrics/metrics.py` - evaluation metrics
- `src/io/bus.py` - simple in-process bus
- `src/viz/dashboard_matplotlib.py` - tiny matplotlib dashboard
- `scripts/run_dashboard.py` - launcher script for the dashboard

How to run the dashboard (from project root):

```powershell
python .\pan_tilt_calib\scripts\run_dashboard.py
```

Replace with your preferred Python environment. These modules are small
stubs — feel free to expand them for your calibration pipeline.
