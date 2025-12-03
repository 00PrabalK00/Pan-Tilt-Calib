
import os, sys, time, threading
import numpy as np, yaml
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# --- Threaded version ---
import time, threading

def simulator(cfg, bus):
    from src.core.kinematics import tri_traj, apply_deadband
    from src.synth.images import render_grid_frame
    from src.ekf.filter import PanTiltEKF
    from src.metrics.metrics import reprojection_error
    import numpy as np

    cam = cfg['camera']; fx,fy,cx,cy = cam['fx'],cam['fy'],cam['cx'],cam['cy']
    W,H = cam['width'], cam['height']
    plane_z = cfg['plane_z']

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

        # Render & metric
        imgL = render_grid_frame(th_true, ph_true, fx, fy, cx, cy, W, H, plane_z)
        re = reprojection_error(th_true, ph_true, th_est, ph_est, fx, fy, cx, cy, pts)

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
            "img_left": imgL, "img_right": imgL, "disp": None, "mode": "proposed"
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
    main()
    # Resolve config path: prefer the provided path (relative to CWD),
    # but if it doesn't exist, try relative to the package root.
    p = Path(cfg_path)
    if not p.exists():
        p = Path(ROOT) / cfg_path
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path} (tried {p})")

    # Read config with UTF-8 first; fall back to cp1252 with replacement if needed
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        print(f"Warning: config {p} not utf-8; reading with cp1252 and replacing invalid chars.")
        text = p.read_text(encoding="cp1252", errors="replace")

    cfg = yaml.safe_load(text)

    # Now import local modules (deferred)
    from src.io.bus import RingBus
    from src.core.kinematics import tri_traj, apply_deadband
    from src.synth.images import render_grid_frame
    from src.ekf.filter import PanTiltEKF
    from src.metrics.metrics import reprojection_error
    from src.viz.dashboard_matplotlib import Dashboard
    cam = cfg['camera']; fx,fy,cx,cy = cam['fx'],cam['fy'],cam['cx'],cam['cy']
    W,H = cam['width'], cam['height']
    plane_z = cfg['plane_z']

    dt_sim = 1.0/cfg['rates']['sim_hz']
    dt_ekf = 1.0/cfg['rates']['ekf_hz']
    ui_hz  = cfg['rates']['ui_hz']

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

    bus = RingBus(8)
    ekf = PanTiltEKF(dt_ekf, q_offset=SIG_DTH, r_vis_deg=cfg['noise']['vis_ang_deg'],
                     r_laser_px=LASER_NOISE, fx=fx, fy=fy)

    t=0.0; k=0; dth=0.0; dph=0.0; bgx=0.0; bgy=0.0
    theta_prev=None; phi_prev=None

    while t <= T:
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

        # Visual angles
        z_th = th_true + rng.normal(0, VISANG)
        z_ph = ph_true + rng.normal(0, VISANG)

        # Laser sparse
        du = dv = None
        if (k % LASER_INT) == 0:
            du = 0.5*fx*dth + rng.normal(0, LASER_NOISE)
            dv = 0.5*fy*dph + rng.normal(0, LASER_NOISE)

        # EKF (single step per sim step is fine here)
        ekf.predict(gyro_x, gyro_y)
        ekf.update_visual(z_th, z_ph)
        if du is not None:
            ekf.update_laser(du, dv)
        th_est, ph_est = ekf.estimate_angles()
        dth_est, dph_est = ekf.offsets()

        # Render & metric
        imgL = render_grid_frame(th_true, ph_true, fx, fy, cx, cy, W, H, plane_z)
        re = reprojection_error(th_true, ph_true, th_est, ph_est, fx, fy, cx, cy, pts)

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
            "img_left": imgL, "img_right": imgL, "disp": None, "mode": "proposed"
        })

        k += 1; t += dt_sim

        # Kick the UI every loop (the dashboard reads latest snapshot)
        if k == 1:
            # Start UI once first frame is ready
            from src.viz.dashboard_matplotlib import Dashboard
            dash = Dashboard(bus, rolling_sec=cfg['viz']['rolling_seconds'], ui_hz=cfg['rates']['ui_hz'])
            # Run UI in blocking mode; simulation continues because we push inside same loop
            # To keep things simple for MVP: break after starting UI; user can re-run for another pass.
            dash.run()
            break

if __name__ == "__main__":
    main()
