import numpy as np

class PanTiltEKF:
    """State: [theta, phi, dtheta, dphi, bgx, bgy]"""
    def __init__(self, dt, q_offset=2e-4, r_vis_deg=0.05, r_laser_px=0.3, fx=700, fy=700):
        self.dt = dt; self.fx = fx; self.fy = fy
        self.Q  = np.diag([1e-6, 1e-6, q_offset**2, q_offset**2, 5e-9, 5e-9])
        self.Rv = np.diag([np.deg2rad(r_vis_deg)**2, np.deg2rad(r_vis_deg)**2])
        self.Rl = np.diag([(r_laser_px/fx)**2, (r_laser_px/fy)**2])
        self.x  = np.zeros(6)
        self.P  = np.eye(6)*1e-2

    def predict(self, gx, gy):
        x = self.x.copy(); P = self.P
        x[0] = x[0] + self.dt*(gy - x[5])   # theta
        x[1] = x[1] + self.dt*(gx - x[4])   # phi
        F = np.eye(6); P = F @ P @ F.T + self.Q
        self.x, self.P = x, P

    @staticmethod
    def _joseph(P, K, H, R):
        I = np.eye(P.shape[0])
        return (I-K@H)@P@(I-K@H).T + K@R@K.T

    def update_visual(self, z_theta, z_phi):
        H = np.zeros((2,6)); H[0,0]=1.0; H[1,1]=1.0
        z = np.array([z_theta, z_phi]); y = z - H@self.x
        S = H@self.P@H.T + self.Rv + 1e-12*np.eye(2)
        K = self.P@H.T@np.linalg.inv(S)
        self.x = self.x + K@y
        self.P = self._joseph(self.P, K, H, self.Rv)

    def update_laser(self, du_px, dv_px):
        if du_px is None or dv_px is None: return
        fx_eff, fy_eff = 0.5*self.fx, 0.5*self.fy
        z = np.array([du_px/fx_eff, dv_px/fy_eff])  # δθ, δφ
        H = np.zeros((2,6)); H[0,2]=1.0; H[1,3]=1.0
        y = z - H@self.x
        S = H@self.P@H.T + self.Rl + 1e-12*np.eye(2)
        K = self.P@H.T@np.linalg.inv(S)
        self.x = self.x + K@y
        self.P = self._joseph(self.P, K, H, self.Rl)

    def estimate_angles(self):
        return self.x[0] + self.x[2], self.x[1] + self.x[3]

    def offsets(self):
        return self.x[2], self.x[3]
