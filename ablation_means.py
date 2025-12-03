#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("simulation_log.csv")
means = {
    "Rigid": df["reproj_rigid"].mean(),
    "IMU-only": df["reproj_imu"].mean(),
    "Laser-only": df["reproj_laser"].mean(),
    "Proposed": df["reproj_prop"].mean(),
}
print(means)

plt.figure(figsize=(6,4))
plt.bar(list(means.keys()), list(means.values()))
plt.ylabel("Mean reprojection error (px)")
plt.title("Ablation: mean reprojection error")
plt.tight_layout()
plt.savefig("ablation_mean_reproj.png", dpi=160)
print("Saved: ablation_mean_reproj.png")
