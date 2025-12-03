import numpy as np, matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class Dashboard:
    def __init__(self, bus, rolling_sec=20.0, ui_hz=30):
        self.bus = bus
        self.dt  = 1.0/max(1, ui_hz)
        self.rolling = rolling_sec

        self.fig = plt.figure(figsize=(10,8))
        gs = self.fig.add_gridspec(3,2)
        self.ax_img   = self.fig.add_subplot(gs[0,0])
        self.ax_disp  = self.fig.add_subplot(gs[0,1])
        self.ax_rep   = self.fig.add_subplot(gs[1,0])
        self.ax_laser = self.fig.add_subplot(gs[1,1])
        self.ax_off   = self.fig.add_subplot(gs[2,0])
        self.ax_stat  = self.fig.add_subplot(gs[2,1])

        self.im1 = self.ax_img.imshow(np.zeros((480,640),np.uint8), cmap='gray', vmin=0, vmax=255)
        self.ax_img.set_title("Left image")
        self.im2 = self.ax_disp.imshow(np.zeros((480,640),np.uint8), cmap='inferno')
        self.ax_disp.set_title("Disparity (placeholder)")

        self.line_rep,   = self.ax_rep.plot([], [], label='reproj (px)')
        self.line_laser, = self.ax_laser.plot([], [], label='laser residual (px)')
        self.line_dth_t, = self.ax_off.plot([], [], label='δθ true')
        self.line_dph_t, = self.ax_off.plot([], [], label='δφ true')
        self.line_dth_e, = self.ax_off.plot([], [], label='δθ est')
        self.line_dph_e, = self.ax_off.plot([], [], label='δφ est')
        self.ax_rep.legend(); self.ax_laser.legend(); self.ax_off.legend()

        self.t=[]; self.rep=[]; self.laz=[]
        self.dth_t=[]; self.dph_t=[]; self.dth_e=[]; self.dph_e=[]

    def _trim(self):
        if not self.t: return
        tmax = self.t[-1]; tmin = tmax - self.rolling
        while self.t and self.t[0] < tmin:
            self.t.pop(0); self.rep.pop(0); self.laz.pop(0)
            self.dth_t.pop(0); self.dph_t.pop(0); self.dth_e.pop(0); self.dph_e.pop(0)

    def _update(self, _):
        s = self.bus.latest()
        if s is None: return self.im1, self.im2
        self.im1.set_data(s['img_left'])
        self.im2.set_data(np.zeros_like(s['img_left']) if s['disp'] is None else s['disp'])

        self.t.append(s['t']); self.rep.append(s['reproj_err_px'])
        self.laz.append(0.0 if s['laser_residual_px'] is None else s['laser_residual_px'])
        self.dth_t.append(s['delta_theta_true']); self.dph_t.append(s['delta_phi_true'])
        self.dth_e.append(s['delta_theta_est']);  self.dph_e.append(s['delta_phi_est'])
        self._trim()

        self.line_rep.set_data(self.t, self.rep);   self.ax_rep.relim();   self.ax_rep.autoscale_view()
        self.line_laser.set_data(self.t, self.laz); self.ax_laser.relim(); self.ax_laser.autoscale_view()
        self.line_dth_t.set_data(self.t, self.dth_t); self.line_dph_t.set_data(self.t, self.dph_t)
        self.line_dth_e.set_data(self.t, self.dth_e); self.line_dph_e.set_data(self.t, self.dph_e)
        self.ax_off.relim(); self.ax_off.autoscale_view()

        self.ax_stat.cla()
        self.ax_stat.text(0.02,0.8,f"mode: proposed")
        self.ax_stat.text(0.02,0.6,f"θ̂={s['theta_est']:.3f}, φ̂={s['phi_est']:.3f}")
        self.ax_stat.text(0.02,0.4,f"fps(target): ~{int(1.0/self.dt)}")
        self.ax_stat.axis('off')
        return self.im1, self.im2

    def run(self):
        from matplotlib.animation import FuncAnimation
        # Store animation in self.anim to prevent garbage collection
        self.anim = FuncAnimation(self.fig, self._update, interval=int(1000*self.dt), blit=False, cache_frame_data=False)
        import matplotlib.pyplot as plt
        plt.show()
