import numpy as np

def rays_from_pixels(Kinv, W, H):
    """Return (H,W,3) unit rays in camera coords for each pixel center."""
    us = np.arange(W) + 0.5
    vs = np.arange(H) + 0.5
    U, V = np.meshgrid(us, vs)
    ones = np.ones_like(U)
    pix = np.stack([U, V, ones], axis=-1)            # (H,W,3)
    rays = pix @ Kinv.T                               # (H,W,3)
    # normalize direction vectors
    norm = np.linalg.norm(rays, axis=-1, keepdims=True) + 1e-12
    return rays / norm

def rotation_cam_from_pan_tilt(theta, phi):
    """
    Right-handed, camera at origin.
    Pan = yaw about +Z, Tilt = pitch about +Y (ROS-like).
    Returns R_cw (world->camera) so X_c = R_cw * X_w.
    """
    cth, sth = np.cos(theta), np.sin(theta)
    cph, sph = np.cos(phi),  np.sin(phi)
    Rz = np.array([[ cth,-sth,0],
                   [ sth, cth,0],
                   [  0,   0, 1]])
    Ry = np.array([[ cph, 0, sph],
                   [   0, 1,   0],
                   [-sph, 0, cph]])
    # Camera looks along +Z in its own frame; world plane is fixed.
    # World->camera rotation: R = Ry^T * Rz^T (equivalently (Rz*Ry)^T)
    return (Rz @ Ry).T

def plane_world(nw, d):
    """
    Plane in world coords: n_w^T X_w + d = 0.
    For a fronto-parallel plane at Z=Z0 (world), use n=[0,0,1], d=-Z0.
    """
    n = np.array(nw, dtype=float).reshape(3)
    return n / (np.linalg.norm(n) + 1e-12), float(d)

def plane_to_camera(nw, d, R_cw):
    """
    With camera at origin (no translation), plane in camera frame:
    n_c = R_cw * n_w,  d_c = d  (since t=0)
    Equation: n_c^T X_c + d_c = 0
    """
    return R_cw @ nw, d

def disparity_from_plane(theta, phi, fx, fy, cx, cy, W, H, baseline_B,
                         n_w=(0,0,1), d_w=-3.0, Kinv_cache=None, rays_cache=None):
    """
    Compute dense disparity for a plane fixed in world coords.
    """
    K = np.array([[fx, 0, cx],
                  [ 0, fy, cy],
                  [ 0,  0,  1]], dtype=float)
    if Kinv_cache is None:
        Kinv = np.linalg.inv(K)
    else:
        Kinv = Kinv_cache

    if rays_cache is None:
        rays = rays_from_pixels(Kinv, W, H)   # (H,W,3)
    else:
        rays = rays_cache

    # camera rotation wrt world
    R_cw = rotation_cam_from_pan_tilt(theta, phi)
    n_w, d_w = plane_world(n_w, d_w)
    n_c, d_c = plane_to_camera(n_w, d_w, R_cw)   # plane in camera coords

    # For each ray r, intersect n_c^T (t r) + d_c = 0 => t = -d_c / (n_c^T r)
    denom = (rays @ n_c).astype(np.float64)      # (H,W)
    t = -d_c / (denom + 1e-12)                   # (H,W)
    # Valid only where denom has same sign as -d_c (ray hits plane in front)
    t = np.where(t > 0, t, np.nan)

    # 3D point in camera coords; we only need Z
    Z = t * rays[..., 2]                         # (H,W)
    # Disparity: d = f * B / Z  (use fx)
    disp = fx * baseline_B / (Z + 1e-12)
    # Mask invalid
    disp = np.where(np.isfinite(Z), disp, 0.0)
    return disp.astype(np.float32), Z.astype(np.float32)

def downsample_cache(fx, fy, cx, cy, W, H, scale=0.5):
    """Return downscaled intrinsics and cached K^{-1} and rays for speed."""
    Wd, Hd = int(W*scale), int(H*scale)
    fx_d, fy_d = fx*scale, fy*scale
    cx_d, cy_d = cx*scale, cy*scale
    K_d = np.array([[fx_d, 0, cx_d],
                    [ 0,  fy_d, cy_d],
                    [ 0,    0,   1]], dtype=float)
    Kinv_d = np.linalg.inv(K_d)
    rays_d = rays_from_pixels(Kinv_d, Wd, Hd)
    return (fx_d, fy_d, cx_d, cy_d, Wd, Hd, Kinv_d, rays_d)
