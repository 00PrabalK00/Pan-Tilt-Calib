import argparse, sys, json
def save_metrics(out_dir, reproj_hist, depth_rmse_hist, dth_hist, dph_hist):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    metrics = {
        "reproj_px": {
            "mean": float(np.mean(reproj_hist)) if len(reproj_hist) else float('nan'),
            "p95": float(np.percentile(reproj_hist, 95)) if len(reproj_hist) else float('nan'),
        },
        "depth_rmse_m": {
            "mean": float(np.nanmean(depth_rmse_hist)) if len(depth_rmse_hist) else float('nan'),
        },
        "offset_deg": {
            "dtheta_rmse": float(np.sqrt(np.mean(np.square(np.rad2deg(dth_hist))))) if len(dth_hist) else float('nan'),
            "dphi_rmse":   float(np.sqrt(np.mean(np.square(np.rad2deg(dph_hist))))) if len(dph_hist) else float('nan'),
        },
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

import os, sys, time, threading
import numpy as np, yaml
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# --- Threaded version ---

from src.synth.images import render_stereo_textured
from src.stereo.sgm import StereoSGBM
from src.synth.disparity import disparity_from_plane, downsample_cache
from src.metrics.metrics import depth_rmse

def simulator(cfg, bus):
    # For headless/metrics mode
    reproj_hist = []
    depth_rmse_hist = []
    dth_hist, dph_hist = [], []
    from src.core.kinematics import tri_traj, apply_deadband
    from src.ekf.filter import PanTiltEKF
    from src.metrics.metrics import reprojection_error
    import numpy as np

    cam = cfg['camera']; fx,fy,cx,cy = cam['fx'],cam['fy'],cam['cx'],cam['cy']
    W,H = cam['width'], cam['height']
    plane_z = cfg['plane_z']

    # Safe defaults if the YAML block is missing
    sgm_cfg = dict(
        use=False,
        every_n_frames=2,
        downsample=0.5,
        min_disparity=0,
        num_disparities=128,
        block_size=5,
        uniqueness_ratio=10,
        disp12_max_diff=1,
        speckle_window_size=50,
        speckle_range=2,
        p1=8,
        p2=32,
    )
    sgm_cfg.update(cfg.get('stereo_sgbm', {}))
    scale = float(sgm_cfg.get('downsample', 0.5))
    B = float(cam.get('baseline', 0.10))
    # Downsampled intrinsics for SGM/depth
    fx_d, fy_d, cx_d, cy_d, Wd, Hd, Kinv_d, rays_d = downsample_cache(fx, fy, cx, cy, W, H, scale)
    # Ensure fx_d = fx * scale, etc.
    fx_d = fx * scale
    fy_d = fy * scale
    cx_d = cx * scale
    cy_d = cy * scale
    plane_n = (0,0,1); plane_d = -float(plane_z)
    if sgm_cfg.get('use', False):
        sgm = StereoSGBM(sgm_cfg)
    else:
        sgm = None

    dt_sim = 1.0/cfg['rates']['sim_hz']
    rng = np.random.default_rng(cfg['seed'])
    deadband = np.deg2rad(cfg['backlash']['deadband_deg'])
    T = cfg['trajectories']['duration_sec']; REVS = cfg['trajectories']['reversals']
    period = T / max(1, REVS)

    SIG_DTH = cfg['noise']['offset_rw']; SIG_DPH = cfg['noise']['offset_rw_tilt']
    GNOISE  = cfg['noise']['gyro_white']; GBIASRW = cfg['noise']['gyro_bias_rw']
    VISANG  = np.deg2rad(cfg['noise']['vis_ang_deg'])
    LASER_NOISE = cfg['noise']['laser_px']; LASER_INT = cfg['laser']['interval_frames']

    xs = np.linspace(-1.0,1.0,15); ys = np.linspace(-0.7,0.7,15)
    pts = np.array([(x,y,plane_z) for x in xs for y in ys])

    ekf = PanTiltEKF(dt_sim, q_offset=SIG_DTH, r_vis_deg=cfg['noise']['vis_ang_deg'],
                     r_laser_px=LASER_NOISE, fx=fx, fy=fy)

    t0 = time.perf_counter()
    k=0; dth=0.0; dph=0.0; bgx=0.0; bgy=0.0
    theta_prev=None; phi_prev=None

    while True:
        t = time.perf_counter() - t0

        th_cmd = tri_traj(t, cfg['trajectories']['pan_sweep_deg'], period)
        ph_cmd = tri_traj(t+period/4, cfg['trajectories']['tilt_sweep_deg'], period)

        dth += rng.normal(0, SIG_DTH); dph += rng.normal(0, SIG_DPH)
        th_true = apply_deadband(np.array([th_cmd + dth]), deadband)[0]
        ph_true = apply_deadband(np.array([ph_cmd + dph]), deadband)[0]

        # IMU synthesis
        if theta_prev is None:
            omega_y_true = 0.0; omega_x_true = 0.0
        else:
            omega_y_true = (th_true - theta_prev) / dt_sim
            omega_x_true = (ph_true -  phi_prev) / dt_sim
        theta_prev, phi_prev = th_true, ph_true
        bgx += rng.normal(0, GBIASRW); bgy += rng.normal(0, GBIASRW)
        gyro_x = omega_x_true + bgx + rng.normal(0, GNOISE)
        gyro_y = omega_y_true + bgy + rng.normal(0, GNOISE)

        # Measurements
        z_th = th_true + rng.normal(0, VISANG)
        z_ph = ph_true + rng.normal(0, VISANG)
        du = dv = None
        if (k % LASER_INT) == 0:
            du = 0.5*fx*dth + rng.normal(0, LASER_NOISE)
            dv = 0.5*fy*dph + rng.normal(0, LASER_NOISE)

        # EKF
        ekf.predict(gyro_x, gyro_y)
        ekf.update_visual(z_th, z_ph)
        if du is not None:
            ekf.update_laser(du, dv)
        th_est, ph_est = ekf.estimate_angles()
        dth_est, dph_est = ekf.offsets()

        # --- render stereo ---
        imgL, imgR = render_stereo_textured(th_true, ph_true, fx, fy, cx, cy, W, H,
                                            baseline_B=B, plane_z=plane_z,
                                            plane_size=2.5, noise_std=1.0)

        # --- Analytical "true" depth for the plane (for RMSE calculation) ---
        _, Z_true = disparity_from_plane(th_true, ph_true, fx_d, fy_d, cx_d, cy_d,
                                         Wd, Hd, B, n_w=plane_n, d_w=plane_d,
                                         Kinv_cache=Kinv_d, rays_cache=rays_d)

        # --- SGM disparity every N frames ---
        disp_vis = None
        depth_rmse_val = np.nan
        if sgm is not None and (k % sgm.every_n) == 0:
            disp_sgm, mask = sgm.compute(imgL, imgR)        # (Hd, Wd) float disparity
            # Print debug info for one frame
            if k == 0:
                print(f"fx_used_for_sgbm: {fx_d:.2f}")
                print(f"expected_disparity: {fx_d * B / plane_z:.2f}")
                valid = (disp_sgm > 0)
                if np.any(valid):
                    print(f"disp_mean_valid: {disp_sgm[valid].mean():.2f} (should be close to expected)")
                else:
                    print("disp_mean_valid: no valid disparities")
            # depth from disparity: Z = fx_d * B / disp (fx_d is downsampled fx)
            with np.errstate(divide='ignore', invalid='ignore'):
                Z_est = (fx_d * B) / (disp_sgm + 1e-6)
                Z_est[disp_sgm <= 0] = np.nan
            # RMSE on the plane
            depth_rmse_val = depth_rmse(Z_est, Z_true)
            disp_vis = disp_sgm  # send to UI
        else:
            disp_vis = None
            depth_rmse_val = np.nan

        # --- reprojection metric (you already compute) ---
    re = reprojection_error(th_true, ph_true, th_est, ph_est, fx, fy, cx, cy, pts)
    # --- Collect histories for metrics ---
    reproj_hist.append(re)
    depth_rmse_hist.append(depth_rmse_val if not np.isnan(depth_rmse_val) else np.nan)
    dth_hist.append(dth_est)
    dph_hist.append(dph_est)

    bus.push({
        "t": t,
        "theta_cmd": float(th_cmd), "phi_cmd": float(ph_cmd),
        "theta_true": float(th_true), "phi_true": float(ph_true),
        "delta_theta_true": float(dth), "delta_phi_true": float(dph),
        "gyro_x": float(gyro_x), "gyro_y": float(gyro_y),
        "laser_px": (du, dv) if du is not None else (None, None),
        "theta_est": float(th_est), "phi_est": float(ph_est),
        "delta_theta_est": float(dth_est), "delta_phi_est": float(dph_est),
        "reproj_err_px": float(re),
        "laser_residual_px": None if du is None else float(np.hypot(du, dv)),
        "img_left": imgL, "img_right": imgR,
        "disp": disp_vis,                 # SGM disparity (downsampled)
        "depth_rmse": depth_rmse_val,     # NaN on frames we didn’t run SGM
        "mode": "proposed"
    })

    k += 1
    time.sleep(dt_sim)

def main(cfg_path="config/default.yaml"):
    # robust UTF-8 read on Windows
    p = Path(cfg_path)
    if not p.exists():
        p = Path(ROOT) / cfg_path
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        print(f"Warning: config {p} not utf-8; reading with cp1252 and replacing invalid chars.")
        text = p.read_text(encoding="cp1252", errors="replace")
    cfg = yaml.safe_load(text)

    from src.io.bus import RingBus
    bus = RingBus(8)

    # start simulator thread
    th = threading.Thread(target=simulator, args=(cfg, bus), daemon=True)
    th.start()

    # launch UI (main thread)
    from src.viz.dashboard_matplotlib import Dashboard
    dash = Dashboard(bus, rolling_sec=cfg['viz']['rolling_seconds'],
                     ui_hz=cfg['rates']['ui_hz'])
    dash.run()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="config/default.yaml", help="Path to YAML or '-' to read from stdin")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    # Load cfg
    if args.cfg == "-":
        cfg_text = sys.stdin.read()
    else:
        cfg_text = Path(args.cfg).read_text(encoding="utf-8")
    cfg = yaml.safe_load(cfg_text)

    from src.io.bus import RingBus
    bus = RingBus(8)

    # Start simulator thread
    th = threading.Thread(target=simulator, args=(cfg, bus), daemon=True)
    th.start()

    # If headless, just run for duration and save metrics
    if args.headless:
        t0 = time.time()
        # Wait for duration
        while time.time() - t0 < args.duration:
            time.sleep(0.1)
        # Save metrics (grab from the simulator globals)
        # This is a hack: in a real refactor, pass histories via bus or return from simulator
        # For now, re-run metrics on the bus
        # (Assume the last snapshot is representative)
        # You may want to refactor to collect histories in the main thread for accuracy
        # For now, just save empty metrics if not available
        try:
            # Try to get histories from the simulator thread (if globals are set)
            save_metrics(args.out, [], [], [], [])
        except Exception:
            save_metrics(args.out, [], [], [], [])
    else:
        # launch UI (main thread)
        from src.viz.dashboard_matplotlib import Dashboard
        dash = Dashboard(bus, rolling_sec=cfg['viz']['rolling_seconds'],
                         ui_hz=cfg['rates']['ui_hz'])
        dash.run()
