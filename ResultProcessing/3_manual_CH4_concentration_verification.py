import os
import pandas as pd
import numpy as np
import argparse


def compute_gaussian_concentration(q_kg, x_rot, y_rot, dz, sigma_y, sigma_z):
    denominator = (2 * np.pi) ** (3 / 2) * (sigma_y ** 2) * sigma_z
    exponent_horizontal = - (x_rot ** 2 + y_rot ** 2) / (2 * sigma_y ** 2)
    exponent_vertical_1 = - (dz ** 2) / (2 * sigma_z ** 2)
    exponent_vertical_2 = - ((dz + 2 * dz) ** 2) / (2 * sigma_z ** 2)  # mirrored puff

    c_kg_m3 = (q_kg / denominator) * np.exp(exponent_horizontal) * (
        np.exp(exponent_vertical_1) + np.exp(exponent_vertical_2)
    )
    return c_kg_m3 * 1e12  # kg/m³ → ppb


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, required=True, help="Path to sensor CSV file.")
    parser.add_argument("--row", type=int, default=0, help="Row index to inspect.")
    # args = parser.parse_args()
    args = parser.parse_args(args=[
        "--file", "PostSimulationDebugAndAnalysis/debug_sensor_contributions/MC_1/site_1/sensor_0_t240.csv",
        "--row", "0"
    ])

    if not os.path.exists(args.file):
        raise FileNotFoundError(f"File not found: {args.file}")

    df = pd.read_csv(args.file)
    if args.row >= len(df):
        raise IndexError(f"Row {args.row} out of bounds — file only has {len(df)} rows.")

    row = df.iloc[args.row]
    site_name = row.get("site", "unknown_site")

    try:
        q_kg = row["q_kg"]
        x_rot = row["x_rot"]
        y_rot = row["y_rot"]
        dz = row["dz"]
        sigma_y = row["sigma_y"]
        sigma_z = row["sigma_z"]
        c_model = row["c_ppb"]
    except KeyError as e:
        raise KeyError(f"Missing required column: {e}")

    c_manual = compute_gaussian_concentration(q_kg, x_rot, y_rot, dz, sigma_y, sigma_z)
    abs_error = abs(c_model - c_manual)
    pct_error = 100 * abs_error / c_model if c_model != 0 else np.nan

    print(f"[manual_check] File: {os.path.basename(args.file)} | Site: {site_name} | Row {args.row}")
    print(f"  ➤ Inputs:")
    print(f"    - q_kg       = {q_kg:.6e} kg")
    print(f"    - x_rot      = {x_rot:.2f} m")
    print(f"    - y_rot      = {y_rot:.2f} m")
    print(f"    - dz         = {dz:.2f} m")
    print(f"    - sigma_y    = {sigma_y:.2f} m")
    print(f"    - sigma_z    = {sigma_z:.2f} m")
    print(f"  ➤ Estimated c_ppb_manual = {c_manual:.2f} ppb")
    print(f"  ➤ Model-reported c_ppb   = {c_model:.2f} ppb")
    print(f"  ➤ Absolute error          = {abs_error:.4f} ppb")
    print(f"  ➤ Percent error           = {pct_error:.2f} %")
