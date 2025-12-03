#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

# ------------------- Config -------------------
DT = 0.02            # 50 Hz
T  = 120.0
N  = int(T/DT)
REVS = 3
LASER_INTERVAL = 50

FX, FY = 700.0, 700.0
CX, CY = 640.0/2, 480.0/2

PLANE_Z = 4.0
NPTS_SIDE = 15

GYRO_NOISE   = 0.005         # rad/s (white)
GYRO_BIAS_RW = 1e-5          # rad/s per sqrt(step)
LASER_PX_NOISE = 0.3         # px
VIS_ANG_NOISE  = np.deg2rad(0.05)  # ~0.05 deg std for the visual “angle” measurement

SIG_DTH = 2e-4               # offset RW (rad/step)
SIG_DPH = 2e-4
BACKLASH_DB = np.deg2rad(0.3)

# ------------------- Helpers -------------------
def tri_traj(t, sweep_deg, period):
    sweep = np.deg2rad(sweep_deg)
    tau = (t % period) / period
    tri = 4*tau if tau < 0.25 else (2-4*tau if tau < 0.75 else (-4+4*tau))
    return sweep*np.clip(tri, -1, 1)

def apply_deadband(sig, deadband):
    out = np.zeros_like(sig); out[0] = sig[0]
    for k in range(1, len(sig)):
        delta = sig[k] - sig[k-1]
        if np.sign(delta) != np.sign(sig[k-1]-sig[k-2] if k>1 else delta):
            if abs(delta) < deadband:
                out[k] = out[k-1]; continue
        out[k] = sig[k]
    return out

def proj_pts(theta, phi, pts):
    Ry = np.array([[ np.cos(theta), 0, np.sin(theta)],
                   [ 0,             1, 0],
                   [-np.sin(theta), 0, np.cos(theta)]])
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(phi), -np.sin(phi)],
                   [0, np.sin(phi),  np.cos(phi)]])
    P = (Ry @ Rx @ pts.T).T
    u = FX*(P[:,0]/P[:,2]) + CX
    v = FY*(P[:,1]/P[:,2]) + CY
    return u, v

# ------------------- Trajectories -------------------
t = np.arange(N)*DT
period = T / max(1, REVS)
theta_cmd = np.array([tri_traj(tt, 45.0, period)          for tt in t])        # pan
phi_cmd   = np.array([tri_traj(tt+period/4, 20.0, period) for tt in t])        # tilt

rng = np.random.default_rng(7)
delta_theta_true = np.zeros(N); delta_phi_true = np.zeros(N)
for k in range(1, N):
    delta_theta_true[k] = delta_theta_true[k-1] + rng.normal(0, SIG_DTH)
    delta_phi_true[k]   = delta_phi_true[k-1]   + rng.normal(0, SIG_DPH)

theta_true = apply_deadband(theta_cmd + delta_theta_true, BACKLASH_DB)
phi_true   = apply_deadband(phi_cmd   + delta_phi_true,   BACKLASH_DB)

# ------------------- IMU -------------------
bias_gx = np.zeros(N); bias_gy = np.zeros(N)
for k in range(1, N):
    bias_gx[k] = bias_gx[k-1] + rng.normal(0, GYRO_BIAS_RW)
    bias_gy[k] = bias_gy[k-1] + rng.normal(0, GYRO_BIAS_RW)
omega_x_true = np.gradient(phi_true, DT)
omega_y_true = np.gradient(theta_true, DT)
gyro_x = omega_x_true + bias_gx + rng.normal(0, GYRO_NOISE, N)
gyro_y = omega_y_true + bias_gy + rng.normal(0, GYRO_NOISE, N)

# ------------------- Laser (sparse) -------------------
u0, v0 = CX, CY
laser_u = np.full(N, np.nan); laser_v = np.full(N, np.nan)
for k in range(0, N, LASER_INTERVAL):
    u = u0 + 0.5*FX*delta_theta_true[k]
    v = v0 + 0.5*FY*delta_phi_true[k]
    laser_u[k] = u + rng.normal(0, LASER_PX_NOISE)
    laser_v[k] = v + rng.normal(0, LASER_PX_NOISE)

# ------------------- Visual "angle" measurements (sim only) -------------------
# In a real system you’d derive these from feature residuals; for simulation we
# create noisy observations of true pan/tilt angles in radians.
vis_theta = theta_true + rng.normal(0, VIS_ANG_NOISE, N)
vis_phi   = phi_true   + rng.normal(0, VIS_ANG_NOISE, N)

# ------------------- Grid for reprojection error -------------------
xs = np.linspace(-1.0, 1.0, NPTS_SIDE)
ys = np.linspace(-0.7, 0.7, NPTS_SIDE)
pts = np.array([(x, y, PLANE_Z) for x in xs for y in ys])

def reproj_series(th_true, ph_true, th_est, ph_est):
    e = np.zeros(N)
    for k in range(N):
        ut, vt = proj_pts(th_true[k], ph_true[k], pts)
        ue, ve = proj_pts(th_est[k],  ph_est[k],  pts)
        e[k] = np.sqrt((ut-ue)**2 + (vt-ve)**2).mean()
    return e

# ------------------- EKF (stable) -------------------
# State: [theta, phi, dtheta, dphi, bgx, bgy]
Q = np.diag([1e-6, 1e-6, SIG_DTH**2, SIG_DPH**2, 5e-9, 5e-9])
R_vis   = np.diag([VIS_ANG_NOISE**2, VIS_ANG_NOISE**2])
R_laser = np.diag([(LASER_PX_NOISE/FX)**2, (LASER_PX_NOISE/FY)**2])

def predict(x, P, gx, gy):
    F = np.eye(6)
    x = x.copy()
    x[0] = x[0] + DT*(gy - x[5])   # theta
    x[1] = x[1] + DT*(gx - x[4])   # phi
    P = F @ P @ F.T + Q
    return x, P

def joseph(P, K, H, R):
    I = np.eye(P.shape[0])
    return (I-K@H)@P@(I-K@H).T + K@R@K.T

def update_vis(x, P, ztheta, zphi):
    H = np.zeros((2,6)); H[0,0]=1.0; H[1,1]=1.0
    z = np.array([ztheta, zphi])
    y = z - H@x
    S = H@P@H.T + R_vis + 1e-12*np.eye(2)
    K = P@H.T@np.linalg.inv(S)
    x = x + K@y
    P = joseph(P, K, H, R_vis)
    return x, P

def update_laser(x, P, lu, lv):
    if np.isnan(lu) or np.isnan(lv): return x, P
    fx_eff, fy_eff = 0.5*FX, 0.5*FY
    z = np.array([(lu - u0)/fx_eff, (lv - v0)/fy_eff])  # δθ, δφ
    H = np.zeros((2,6)); H[0,2]=1.0; H[1,3]=1.0
    y = z - H@x
    S = H@P@H.T + R_laser + 1e-12*np.eye(2)
    K = P@H.T@np.linalg.inv(S)
    x = x + K@y
    P = joseph(P, K, H, R_laser)
    return x, P

# Baselines
x_rigid = np.zeros((N,6))
x_imu   = np.zeros((N,6))
x_prop  = np.zeros((N,6))
x_laser = np.zeros((N,6))
P_imu = np.eye(6)*1e-2    # not tiny -> avoids aggressive updates
P_pr  = np.eye(6)*1e-2

x_imu[0,0], x_imu[0,1] = theta_cmd[0], phi_cmd[0]
x_prop[0] = x_imu[0]
x_laser[0]= x_imu[0]
x_rigid[:,0], x_rigid[:,1] = theta_cmd, phi_cmd

# Laser-only: follow commanded θ,φ; correct offsets on laser times
for k in range(1, N):
    x = x_laser[k-1].copy()
    x[0], x[1] = theta_cmd[k], phi_cmd[k]
    if not np.isnan(laser_u[k]):
        fx_eff, fy_eff = 0.5*FX, 0.5*FY
        x[2] = 0.8*x[2] + 0.2*((laser_u[k]-u0)/fx_eff)
        x[3] = 0.8*x[3] + 0.2*((laser_v[k]-v0)/fy_eff)
    x_laser[k] = x

# IMU-only / Proposed
for k in range(1, N):
    xi, P_imu = predict(x_imu[k-1], P_imu, gyro_x[k], gyro_y[k])
    xi, P_imu = update_vis(xi, P_imu, vis_theta[k], vis_phi[k])
    x_imu[k]  = xi

    xp, P_pr  = predict(x_prop[k-1], P_pr, gyro_x[k], gyro_y[k])
    xp, P_pr  = update_vis(xp, P_pr, vis_theta[k], vis_phi[k])
    xp, P_pr  = update_laser(xp, P_pr, laser_u[k], laser_v[k])
    x_prop[k] = xp

# Compose θ,φ (include offsets where relevant)
th_rigid, ph_rigid = theta_cmd, phi_cmd
th_imu,   ph_imu   = x_imu[:,0], x_imu[:,1]
th_prop,  ph_prop  = x_prop[:,0]  + x_prop[:,2],  x_prop[:,1]  + x_prop[:,3]
th_laser, ph_laser = x_laser[:,0] + x_laser[:,2], x_laser[:,1] + x_laser[:,3]

# Reprojection error
xs = np.linspace(-1.0, 1.0, NPTS_SIDE)
ys = np.linspace(-0.7, 0.7, NPTS_SIDE)
pts = np.array([(x, y, PLANE_Z) for x in xs for y in ys])

def reproj_series(th_true, ph_true, th_est, ph_est):
    e = np.zeros(N)
    for k in range(N):
        ut, vt = proj_pts(th_true[k], ph_true[k], pts)
        ue, ve = proj_pts(th_est[k],  ph_est[k],  pts)
        e[k] = np.sqrt((ut-ue)**2 + (vt-ve)**2).mean()
    return e

err_rigid = reproj_series(theta_true, phi_true, th_rigid, ph_rigid)
err_imu   = reproj_series(theta_true, phi_true, th_imu,   ph_imu)
err_laser = reproj_series(theta_true, phi_true, th_laser, ph_laser)
err_prop  = reproj_series(theta_true, phi_true, th_prop,  ph_prop)

off_err_th = np.abs(x_prop[:,2] - delta_theta_true)
off_err_ph = np.abs(x_prop[:,3] - delta_phi_true)

df = pd.DataFrame({
    "t": t,
    "theta_true": theta_true, "phi_true": phi_true,
    "delta_theta_true": delta_theta_true, "delta_phi_true": delta_phi_true,
    "theta_cmd": theta_cmd, "phi_cmd": phi_cmd,
    "theta_rigid": th_rigid, "phi_rigid": ph_rigid, "reproj_rigid": err_rigid,
    "theta_imu": th_imu, "phi_imu": ph_imu, "reproj_imu": err_imu,
    "theta_laser": th_laser, "phi_laser": ph_laser, "reproj_laser": err_laser,
    "theta_prop": th_prop, "phi_prop": ph_prop, "reproj_prop": err_prop,
    "offset_err_prop_theta": off_err_th, "offset_err_prop_phi": off_err_ph,
})
df.to_csv("simulation_log.csv", index=False)
print("Wrote simulation_log.csv  (rows: %d)" % len(df))
