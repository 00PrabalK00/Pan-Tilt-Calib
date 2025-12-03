def _K(fx, fy, cx, cy):
    return np.array([[fx, 0,  cx],
                     [ 0, fy, cy],
                     [ 0,  0,  1]], dtype=np.float32)

def _R_cam_from_pan_tilt(theta, phi):
    cth, sth = np.cos(theta), np.sin(theta)
    cph, sph = np.cos(phi),  np.sin(phi)
    Rz = np.array([[ cth,-sth,0],
                   [ sth, cth,0],
                   [  0,   0, 1]], np.float32)
    Ry = np.array([[ cph, 0, sph],
                   [   0, 1,   0],
                   [-sph, 0, cph]], np.float32)
    # world->camera
    return (Rz @ Ry).T.astype(np.float32)

def _P_rect(K, R, t):
    Rt = np.concatenate([R, t.reshape(3,1)], axis=1)
    return K @ Rt

def _make_plane_corners(size=2.5, Z=3.0):
    # world plane centered at (0,0,Z), square 'size' meters
    s = size * 0.5
    Xw = np.array([[-s,-s, Z],
                   [ s,-s, Z],
                   [ s, s, Z],
                   [-s, s, Z]], np.float32)
    return Xw

def _checker_texture(w=800, h=800, cell=40):
    tex = np.zeros((h,w), np.uint8)
    for y in range(0,h,cell):
        for x in range(0,w,cell):
            if ((x//cell + y//cell) & 1) == 0:
                tex[y:y+cell, x:x+cell] = 210
            else:
                tex[y:y+cell, x:x+cell] = 40
    # add small noise for realism
    tex = cv2.GaussianBlur(tex, (3,3), 0)
    return tex

def render_stereo_textured(theta, phi, fx, fy, cx, cy, W, H, baseline_B, plane_z,
                           plane_size=2.5, noise_std=1.0):
    """
    Render a fronto-parallel world plane at Z=plane_z into left/right images
    with the camera rotated by pan/tilt (world->cam rotation).
    Baseline is along +X (right camera = +B/2, left = -B/2).
    """
    K = _K(fx, fy, cx, cy).astype(np.float32)
    R_cw = _R_cam_from_pan_tilt(theta, phi)              # world->cam

    # Camera centers in world coords
    Cl = np.array([-baseline_B/2, 0, 0], np.float32)     # left camera center in rig frame
    Cr = np.array([ baseline_B/2, 0, 0], np.float32)

    # In camera coordinates, translation is t = -R * C_world
    t_l = -(R_cw @ Cl)
    t_r = -(R_cw @ Cr)

    P_l = _P_rect(K, R_cw, t_l)
    P_r = _P_rect(K, R_cw, t_r)

    # world plane corners + homography
    Xw = _make_plane_corners(size=plane_size, Z=plane_z)
    Xw_h = np.concatenate([Xw, np.ones((4,1), np.float32)], 1)
    uv_l = (P_l @ Xw_h.T).T; uv_l = uv_l[:, :2] / uv_l[:, 2:3]
    uv_r = (P_r @ Xw_h.T).T; uv_r = uv_r[:, :2] / uv_r[:, 2:3]

    src = np.array([[0,0],[799,0],[799,799],[0,799]], np.float32)
    tex = _checker_texture(800,800,cell=40)

    H_l = cv2.getPerspectiveTransform(src, uv_l.astype(np.float32))
    H_r = cv2.getPerspectiveTransform(src, uv_r.astype(np.float32))

    imgL = cv2.warpPerspective(tex, H_l, (W,H), flags=cv2.INTER_LINEAR, borderValue=128)
    imgR = cv2.warpPerspective(tex, H_r, (W,H), flags=cv2.INTER_LINEAR, borderValue=128)

    if noise_std > 0:
        nL = (np.random.randn(H,W) * noise_std).astype(np.float32)
        nR = (np.random.randn(H,W) * noise_std).astype(np.float32)
        imgL = np.clip(imgL.astype(np.float32) + nL, 0, 255).astype(np.uint8)
        imgR = np.clip(imgR.astype(np.float32) + nR, 0, 255).astype(np.uint8)

    return imgL, imgR
import numpy as np
import cv2

def render_grid_frame(theta, phi, fx, fy, cx, cy, w, h, plane_z=4.0):
    """Render a simple grayscale grid on a plane under yaw=theta, pitch=phi."""
    xs = np.linspace(-2.0, 2.0, 20)
    ys = np.linspace(-1.5, 1.5, 15)
    pts = np.array([(x, y, plane_z) for x in xs for y in ys], dtype=np.float32)

    Ry = np.array([[ np.cos(theta), 0, np.sin(theta)],
                   [ 0,             1, 0],
                   [-np.sin(theta), 0, np.cos(theta)]], dtype=np.float32)
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(phi), -np.sin(phi)],
                   [0, np.sin(phi),  np.cos(phi)]], dtype=np.float32)
    P = (Ry @ Rx @ pts.T).T
    u = fx*(P[:,0]/P[:,2]) + cx
    v = fy*(P[:,1]/P[:,2]) + cy

    img = np.full((h, w), 220, np.uint8)
    for uu, vv in zip(u, v):
        uu = int(round(uu)); vv = int(round(vv))
        if 0 <= uu < w and 0 <= vv < h:
            cv2.circle(img, (uu, vv), 2, 50, -1)
    return img
