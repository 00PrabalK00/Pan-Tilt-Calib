import numpy as np, matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class Dashboard:
    def __init__(self, bus, rolling_sec=20.0, ui_hz=30):
        self.bus = bus
        self.dt  = 1.0/max(1, ui_hz)
        self.rolling = rolling_sec

        self.fig = plt.figure(figsize=(10,8))
        gs = self.fig.add_gridspec(3,2)
        self.ax_imgL = self.fig.add_subplot(2,2,1)
        self.ax_disp = self.fig.add_subplot(2,2,2)
        self.ax_repj = self.fig.add_subplot(3,2,3)
        self.ax_lres = self.fig.add_subplot(3,2,4)
        self.ax_offsets = self.fig.add_subplot(3,2,5)
        self.ax_depthrmse = self.fig.add_subplot(3,2,6)

        self.imL = self.ax_imgL.imshow(np.zeros((480,640), dtype=np.uint8), cmap='gray', vmin=0, vmax=255)
        self.ax_imgL.set_title("Left image")
        self.ax_imgL.set_yticks([]); self.ax_imgL.set_xticks([])
        self.imD = self.ax_disp.imshow(np.zeros((240,320), dtype=np.float32), cmap='magma')
        self.ax_disp.set_title("Disparity (SGM)")
        self.ax_disp.set_yticks([]); self.ax_disp.set_xticks([])
        self._disp_arr = None

        self.line_repj, = self.ax_repj.plot([], [], label='reproj (px)')
        self.ax_repj.legend(loc='upper right')

        self.line_lres, = self.ax_lres.plot([], [], label='laser residual (px)')
        self.ax_lres.legend(loc='upper right')

        self.line_dth_t, = self.ax_offsets.plot([], [], label='δθ true')
        self.line_dph_t, = self.ax_offsets.plot([], [], label='δφ true')
        self.line_dth_e, = self.ax_offsets.plot([], [], label='δθ est')
        self.line_dph_e, = self.ax_offsets.plot([], [], label='δφ est')
        self.ax_offsets.legend(loc='upper left')

        self.line_rmse, = self.ax_depthrmse.plot([], [], label='Depth RMSE (m)')
        self.ax_depthrmse.legend(loc='upper right')

        self.ts=[]; self.repj_vals=[]; self.laser_vals=[]
        self.dth_t_vals=[]; self.dph_t_vals=[]; self.dth_e_vals=[]; self.dph_e_vals=[]
        self.rmse_vals=[]

    def _trim(self):
        if not self.ts: return
        tmax = self.ts[-1]; tmin = tmax - self.rolling
        while self.ts and self.ts[0] < tmin:
            self.ts.pop(0); self.repj_vals.pop(0); self.laser_vals.pop(0)
            self.dth_t_vals.pop(0); self.dph_t_vals.pop(0); self.dth_e_vals.pop(0); self.dph_e_vals.pop(0); self.rmse_vals.pop(0)

    def _update(self, _):
        s = self.bus.latest()
        if s is None:
            return self.imL, self.imD
        self.imL.set_data(s['img_left'])
        disp = s.get('disp', None)
        if disp is None:
            # show a blank image
            if self._disp_arr is None:
                self._disp_arr = np.zeros(self.imD.get_array().shape, dtype=np.float32)
            show = self._disp_arr
        else:
            show = np.nan_to_num(disp, nan=0.0, neginf=0.0, posinf=0.0).astype(np.float32)
            self._disp_arr = show
        self.imD.set_data(show)
        # Optional: fix color limits once for stability (tune to your range)
        if not hasattr(self, "_clim_set"):
            vmax_guess = max(16.0, np.percentile(show, 99))
            self.imD.set_clim(0.0, vmax_guess)
            self._clim_set = True

        t = s['t']; self.ts.append(t)
        self.repj_vals.append(s['reproj_err_px'])
        self.laser_vals.append(s['laser_residual_px'] if s['laser_residual_px'] is not None else 0.0)
        self.dth_t_vals.append(s['delta_theta_true']); self.dph_t_vals.append(s['delta_phi_true'])
        self.dth_e_vals.append(s['delta_theta_est']);  self.dph_e_vals.append(s['delta_phi_est'])
        self.rmse_vals.append(s.get('depth_rmse', np.nan))

        # Trim to rolling window
        T = self.rolling
        while self.ts and (t - self.ts[0] > T):
            for lst in (self.ts, self.repj_vals, self.laser_vals,
                        self.dth_t_vals, self.dph_t_vals, self.dth_e_vals, self.dph_e_vals, self.rmse_vals):
                lst.pop(0)

        # Update curves
        self.line_repj.set_data(self.ts, self.repj_vals)
        self.ax_repj.relim(); self.ax_repj.autoscale_view()
        self.line_lres.set_data(self.ts, self.laser_vals)
        self.ax_lres.relim(); self.ax_lres.autoscale_view()
        self.line_dth_t.set_data(self.ts, self.dth_t_vals)
        self.line_dph_t.set_data(self.ts, self.dph_t_vals)
        self.line_dth_e.set_data(self.ts, self.dth_e_vals)
        self.line_dph_e.set_data(self.ts, self.dph_e_vals)
        self.ax_offsets.relim(); self.ax_offsets.autoscale_view()
        self.line_rmse.set_data(self.ts, self.rmse_vals)
        self.ax_depthrmse.relim(); self.ax_depthrmse.autoscale_view()
        return self.imL, self.imD

    def run(self):
        import matplotlib.animation as animation
        # Store animation in self.anim to prevent garbage collection
        self.anim = animation.FuncAnimation(
            self.fig, self._update, interval=int(1000*self.dt), blit=False,
            cache_frame_data=False
        )
        import matplotlib.pyplot as plt
        plt.show()
