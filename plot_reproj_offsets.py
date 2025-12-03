#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("simulation_log.csv")

plt.figure(figsize=(8,4))
plt.plot(df["t"], df["reproj_rigid"], label="Rigid")
plt.plot(df["t"], df["reproj_imu"],   label="IMU-only")
plt.plot(df["t"], df["reproj_laser"], label="Laser-only")
plt.plot(df["t"], df["reproj_prop"],  label="Proposed (IMU+Laser)")
plt.xlabel("Time (s)"); plt.ylabel("Reprojection error (px)")
plt.title("Reprojection error vs time")
plt.legend(); plt.tight_layout()
plt.savefig("reproj_vs_time.png", dpi=160)

plt.figure(figsize=(8,4))
plt.plot(df["t"], df["delta_theta_true"], label="δθ true")
plt.plot(df["t"], df["delta_phi_true"],   label="δφ true")
plt.plot(df["t"], df["offset_err_prop_theta"], label="|δθ̂−δθ|")
plt.plot(df["t"], df["offset_err_prop_phi"],   label="|δφ̂−δφ|")
plt.xlabel("Time (s)"); plt.ylabel("Radians / Absolute error")
plt.title("Offset tracking (proposed)")
plt.legend(); plt.tight_layout()
plt.savefig("offsets_vs_time.png", dpi=160)

print("Saved: reproj_vs_time.png, offsets_vs_time.png")
