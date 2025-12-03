# src/stereo/sgm.py
import cv2
import numpy as np

class StereoSGBM:
    def __init__(self, params):
        # Unpack + derive
        p = params
        self.scale = float(p.get("downsample", 0.5))
        self.every_n = int(p.get("every_n_frames", 2))

        minDisp = int(p.get("min_disparity", 0))
        numDisp = int(p.get("num_disparities", 128))
        blk = int(p.get("block_size", 5))
        P1 = int(p.get("p1", 8)) * blk * blk
        P2 = int(p.get("p2", 32)) * blk * blk

        self.sgbm_l = cv2.StereoSGBM_create(
            minDisparity=minDisp,
            numDisparities=numDisp,
            blockSize=blk,
            P1=P1, P2=P2,
            uniquenessRatio=int(p.get("uniqueness_ratio", 10)),
            disp12MaxDiff=int(p.get("disp12_max_diff", 1)),
            speckleWindowSize=int(p.get("speckle_window_size", 50)),
            speckleRange=int(p.get("speckle_range", 2)),
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )
        # For L-R check we need a reversed matcher
        self.sgbm_r = cv2.StereoSGBM_create(
            minDisparity=-minDisp - numDisp,
            numDisparities=numDisp,
            blockSize=blk,
            P1=P1, P2=P2,
            uniquenessRatio=int(p.get("uniqueness_ratio", 10)),
            disp12MaxDiff=int(p.get("disp12_max_diff", 1)),
            speckleWindowSize=int(p.get("speckle_window_size", 50)),
            speckleRange=int(p.get("speckle_range", 2)),
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )

    def _prep(self, img):
        if self.scale != 1.0:
            img = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img

    def compute(self, imgL, imgR):
        L = self._prep(imgL)
        R = self._prep(imgR)

        # SGBM returns fixed-point disparity in 16X format
        dispL = self.sgbm_l.compute(L, R).astype(np.int16)
        dispR = self.sgbm_r.compute(R, L).astype(np.int16)

        dispL_f = dispL.astype(np.float32) / 16.0
        dispR_f = dispR.astype(np.float32) / 16.0

        # left-right consistency mask
        h, w = dispL_f.shape
        xx = np.tile(np.arange(w, dtype=np.float32), (h,1))
        xR = (xx - dispL_f).round().astype(np.int32)
        xR = np.clip(xR, 0, w-1)
        lr_ok = np.abs(dispL_f + dispR_f[np.arange(h)[:,None], xR]) <= 1.0

        dispL_f[~lr_ok] = 0.0
        return dispL_f, lr_ok
