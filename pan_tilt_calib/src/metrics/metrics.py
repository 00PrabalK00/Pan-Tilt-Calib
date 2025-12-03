# Depth RMSE metric
import numpy as np

def depth_rmse(Z_est, Z_true, mask_valid=None):
    """
    RMSE on valid pixels. Z_* shape (H,W).
    """
    if mask_valid is None:
        mask_valid = np.isfinite(Z_true) & np.isfinite(Z_est) & (Z_true > 0) & (Z_est > 0)
    m = mask_valid
    if not np.any(m):
        return np.nan
    diff = (Z_est[m] - Z_true[m])
    return float(np.sqrt(np.mean(diff*diff)))
import numpy as np

def reprojection_error(theta_true, phi_true, theta_est, phi_est, fx, fy, cx, cy, pts):
    Ry_t = np.array([[ np.cos(theta_true), 0, np.sin(theta_true)],
                     [ 0,                  1, 0],
                     [-np.sin(theta_true), 0, np.cos(theta_true)]])
    Rx_t = np.array([[1,0,0],[0,np.cos(phi_true),-np.sin(phi_true)],[0,np.sin(phi_true),np.cos(phi_true)]])
    Ptrue = (Ry_t @ Rx_t @ pts.T).T
    ut = fx*(Ptrue[:,0]/Ptrue[:,2]) + cx
    vt = fy*(Ptrue[:,1]/Ptrue[:,2]) + cy

    Ry_e = np.array([[ np.cos(theta_est), 0, np.sin(theta_est)],
                     [ 0,                  1, 0],
                     [-np.sin(theta_est), 0, np.cos(theta_est)]])
    Rx_e = np.array([[1,0,0],[0,np.cos(phi_est),-np.sin(phi_est)],[0,np.sin(phi_est),np.cos(phi_est)]])
    Pest = (Ry_e @ Rx_e @ pts.T).T
    ue = fx*(Pest[:,0]/Pest[:,2]) + cx
    ve = fy*(Pest[:,1]/Pest[:,2]) + cy
    return np.sqrt((ut-ue)**2 + (vt-ve)**2).mean()
