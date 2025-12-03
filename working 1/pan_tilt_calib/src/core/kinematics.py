import numpy as np

def tri_traj(t, sweep_deg, period):
    sweep = np.deg2rad(sweep_deg)
    tau = (t % period) / period
    tri = 4*tau if tau < 0.25 else (2 - 4*tau if tau < 0.75 else (-4 + 4*tau))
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
