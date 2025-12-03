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
