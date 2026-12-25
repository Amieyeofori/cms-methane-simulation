# methane_gas_dispersion.py

import math
import torch
import logging
import numpy as np

logger = logging.getLogger(__name__)

logger.debug("[gaussian_puff_concentration] About to print puff concentration details")

""" This works for path length sensors"""
def gaussian_puff_concentration_torch_path_length(puffs, sensors, current_time, return_sigmas=False):
    """
    Batched path-length version of gaussian_puff_concentration_torch.
    Args:
        puffs: dict of puff parameters (x0, y0, z0, t0, q, wind_speed, wind_direction)
        sensors: dict with 'x', 'y', 'z' as 1D tensors for segment midpoints
        current_time: current time in seconds
    Returns:
        c_ppb: (num_segments, num_puffs) torch.FloatTensor
    """
    logger.critical(f"[DEBUG_SENSOR_KEYS] sensors keys: {list(sensors.keys())}")
    if "beam_id" in sensors:
        logger.critical(f"[DEBUG_BEAM_ID_SAMPLE] beam_id sample: {sensors['beam_id'][:10]}")
    else:
        logger.critical("[DEBUG_BEAM_ID] No beam_id found in sensors dict!")

    # --- Puff data ---
    x0, y0, z0 = puffs["x0"], puffs["y0"], puffs["z0"]
    t0, q = puffs["t0"], puffs["q"]
    wind_speed, wind_dir_deg = puffs["wind_speed"], puffs["wind_direction"]

    # Time since release
    t_elapsed_s = current_time - t0
    t_elapsed_hr = t_elapsed_s / 3600.0

    # Wind direction in radians
    theta_rad = wind_dir_deg * (math.pi / 180.0)

    # Broadcast segment positions vs puff centers
    dx = sensors["x"].unsqueeze(1) - (x0 + wind_speed * t_elapsed_s * torch.cos(theta_rad))
    dy = sensors["y"].unsqueeze(1) - (y0 + wind_speed * t_elapsed_s * torch.sin(theta_rad))
    dz = sensors["z"].unsqueeze(1) - z0

    # Distance
    distance = torch.clamp(torch.sqrt(dx ** 2 + dy ** 2 + dz ** 2), min=2.0)
    distance_km = distance / 1000.0

    # Rotate coords to wind-aligned system
    x_rot = dx * torch.cos(theta_rad) + dy * torch.sin(theta_rad)
    y_rot = -dx * torch.sin(theta_rad) + dy * torch.cos(theta_rad)

    # Stability classes per puff
    stability_classes = determine_stability_class_vectorized_moderate_day(wind_speed)
    stab_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5}
    stab_tensor = torch.tensor([stab_map[c] for c in stability_classes],
                               dtype=torch.long, device=distance.device)

    # --- Near-field skip BEFORE concentration calc ---
    near_field_threshold_m = 75.0
    near_mask = distance < near_field_threshold_m
    valid_mask = ~near_mask

    if near_mask.any():
        logger.critical(
            f"[NEAR_FIELD_SKIP] Skipping {near_mask.sum().item()} "
            f"segment–puff pairs < {near_field_threshold_m} m"
        )

    # Prepare output arrays
    c_ppb = torch.zeros_like(distance, dtype=torch.float32, device=distance.device)
    sigma_y_vals = torch.zeros_like(distance, dtype=torch.float32, device=distance.device)
    sigma_z_vals = torch.zeros_like(distance, dtype=torch.float32, device=distance.device)

    if valid_mask.any():
        # Flatten only valid cells
        flat_dist_km = distance_km[valid_mask]
        flat_stab = stab_tensor.repeat(distance_km.shape[0])[valid_mask.flatten()]

        # Compute sigmas
        sigma_y_flat = compute_sigma_y_vectorized(torch.clamp(flat_dist_km, min=0.05), flat_stab)
        sigma_z_flat = compute_sigma_z_vectorized(torch.clamp(flat_dist_km, min=0.05), flat_stab)

        # Place back into full arrays
        sigma_y_vals[valid_mask] = sigma_y_flat
        sigma_z_vals[valid_mask] = sigma_z_flat

        # Time scaling
        # time_factor = torch.clamp(torch.sqrt(t_elapsed_hr) / 2.0, max=1.0)
        # sigma_y_vals *= (1.0 + time_factor)
        # sigma_z_vals *= (1.0 + time_factor)

        # Time scaling factor per puff → broadcast to (num_sensors, num_puffs)
        time_factor = torch.clamp(torch.sqrt(t_elapsed_hr) / 2.0, max=1.0).view(1, -1)
        sigma_y_vals *= (1.0 + time_factor)
        sigma_z_vals *= (1.0 + time_factor)

        # Minimum clamp
        sigma_y_vals = torch.clamp(sigma_y_vals, min=1.0)
        sigma_z_vals = torch.clamp(sigma_z_vals, min=0.5)

        logger.critical(
            f"[SIGMA_FINAL] min_y={sigma_y_vals[sigma_y_vals>0].min().item():.6f}, "
            f"max_y={sigma_y_vals.max().item():.6f}, "
            f"min_z={sigma_z_vals[sigma_z_vals>0].min().item():.6f}, "
            f"max_z={sigma_z_vals.max().item():.6f}"
        )

        # Concentration (only valid)
        denom = (math.pow(2 * math.pi, 1.5)) * sigma_y_vals**2 * sigma_z_vals
        exp_xy = torch.exp(-(x_rot**2 + y_rot**2) / (2 * sigma_y_vals**2))
        exp_z = torch.exp(-(dz**2) / (2 * sigma_z_vals**2))
        c_kg_m3 = q * exp_xy * exp_z / denom

        # Convert to ppb
        T, R, MW_CH4 = 288.15, 8.314, 16.04
        mol_m3 = (c_kg_m3 * 1e6) / MW_CH4
        c_ppb_valid = mol_m3 * (R * T / 101325) * 1e9

        # Fill only valid cells
        c_ppb[valid_mask] = c_ppb_valid[valid_mask]

        # Debug: log max conc
        max_val = c_ppb.max().item()
        if max_val > 0:
            logger.critical(f"[MAX_CONC] Highest concentration = {max_val:.2f} ppb")

    if return_sigmas:
        return c_ppb, sigma_y_vals, sigma_z_vals
    else:
        return c_ppb


# def gaussian_puff_concentration_torch_path_length(puffs, sensors, current_time, return_sigmas=False):
#     """
#     Batched path-length version of gaussian_puff_concentration_torch.
#     Args:
#         puffs: dict of puff parameters (x0, y0, z0, t0, q, wind_speed, wind_direction)
#         sensors: dict with 'x', 'y', 'z' as 1D tensors for segment midpoints
#         current_time: current time in seconds
#     Returns:
#         c_ppb: (num_segments, num_puffs) torch.FloatTensor
#     """
#     logger.critical(f"[DEBUG_SENSOR_KEYS] sensors keys: {list(sensors.keys())}")
#     if "beam_id" in sensors:
#         logger.critical(f"[DEBUG_BEAM_ID_SAMPLE] beam_id sample: {sensors['beam_id'][:10]}")
#     else:
#         logger.critical("[DEBUG_BEAM_ID] No beam_id found in sensors dict!")
#
#     # Extract puff data
#     x0, y0, z0 = puffs["x0"], puffs["y0"], puffs["z0"]
#     t0, q = puffs["t0"], puffs["q"]
#     wind_speed, wind_dir_deg = puffs["wind_speed"], puffs["wind_direction"]
#
#     # Time since release
#     t_elapsed_s = current_time - t0
#     t_elapsed_hr = t_elapsed_s / 3600.0
#
#     # Wind direction in radians
#     theta_rad = wind_dir_deg * (math.pi / 180.0)
#
#     # Broadcast segment positions against all puffs
#     dx = sensors["x"].unsqueeze(1) - (x0 + wind_speed * t_elapsed_s * torch.cos(theta_rad))
#     dy = sensors["y"].unsqueeze(1) - (y0 + wind_speed * t_elapsed_s * torch.sin(theta_rad))
#     dz = sensors["z"].unsqueeze(1) - z0
#
#     # 3D distance (floor at 2 m to avoid div-by-zero)
#     distance = torch.clamp(torch.sqrt(dx ** 2 + dy ** 2 + dz ** 2), min=2.0)
#
#     # Convert to km for dispersion calculations
#     distance_km = distance / 1000.0
#
#     # Rotate coords to wind-aligned system
#     x_rot = dx * torch.cos(theta_rad) + dy * torch.sin(theta_rad)
#     y_rot = -dx * torch.sin(theta_rad) + dy * torch.cos(theta_rad)
#
#     # Stability classes per puff
#     stability_classes = determine_stability_class_vectorized_moderate_day(wind_speed)
#
#     # Map stability class letters to integer codes
#     stab_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5}
#     stab_tensor = torch.tensor([stab_map[c] for c in stability_classes], dtype=torch.long)
#
#     # Flatten distances for vectorized sigma computation
#     flat_dist_km = distance_km.flatten()
#     flat_stab = stab_tensor.repeat(distance_km.shape[0])
#
#     # Near-field floor for PG curve validity
#     min_valid_km = 0.05  # 50 m
#     effective_dist_km = torch.clamp(flat_dist_km, min=min_valid_km)
#
#     # Compute sigma_y, sigma_z
#     sigma_y_flat = compute_sigma_y_vectorized(effective_dist_km, flat_stab)
#     sigma_z_flat = compute_sigma_z_vectorized(effective_dist_km, flat_stab)
#
#     sigma_y_vals = sigma_y_flat.view(distance_km.shape)
#     sigma_z_vals = sigma_z_flat.view(distance_km.shape)
#
#     # Apply time scaling
#     time_factor = torch.clamp(torch.sqrt(t_elapsed_hr) / 2.0, max=1.0)
#     sigma_y_vals *= (1.0 + time_factor)
#     sigma_z_vals *= (1.0 + time_factor)
#
#     # Final clamp (minimums)
#     sigma_y_vals = torch.clamp(sigma_y_vals, min=1.0)   # meters
#     sigma_z_vals = torch.clamp(sigma_z_vals, min=0.5)   # meters
#
#     logger.critical(
#         f"[SIGMA_FINAL] min_y={sigma_y_vals.min().item():.6f}, max_y={sigma_y_vals.max().item():.6f}, "
#         f"min_z={sigma_z_vals.min().item():.6f}, max_z={sigma_z_vals.max().item():.6f}"
#     )
#
#     # # Special-case very short distances
#     # near_field_threshold_m = 20.0
#     # near_mask = distance < near_field_threshold_m
#     # num_near = near_mask.sum().item()
#     # if num_near > 0:
#     #     logger.critical(f"[NEAR_FIELD] Found {num_near} segment–puff pairs within {near_field_threshold_m} m")
#     #     sigma_y_vals[near_mask] = torch.clamp(sigma_y_vals[near_mask], min=5.0)
#     #     sigma_z_vals[near_mask] = torch.clamp(sigma_z_vals[near_mask], min=2.0)
#
#     # Gaussian puff concentration
#     denom = (math.pow(2 * math.pi, 1.5)) * sigma_y_vals**2 * sigma_z_vals
#     exp_xy = torch.exp(-(x_rot**2 + y_rot**2) / (2 * sigma_y_vals**2))
#     exp_z = torch.exp(-(dz**2) / (2 * sigma_z_vals**2))
#     c_kg_m3 = q * exp_xy * exp_z / denom
#
#     # Convert to ppb
#     T, R, MW_CH4 = 288.15, 8.314, 16.04
#     mol_m3 = (c_kg_m3 * 1e6) / MW_CH4
#     c_ppb = mol_m3 * (R * T / 101325) * 1e9
#
#
#     # # --- Adaptive scaling for extreme concentrations ---
#     # MAX_PPB = 5e4  # 50,000 ppb target cap
#     # max_val = c_ppb.max().item()
#     # if max_val > MAX_PPB:
#     #     scale_factor = MAX_PPB / max_val
#     #     logger.critical(
#     #         f"[ADAPTIVE_SCALING] Max conc={max_val:.2f} ppb > {MAX_PPB} ppb. "
#     #         f"Scaling all values by factor {scale_factor:.6f}"
#     #     )
#     #     c_ppb = c_ppb * scale_factor
#
#     max_val = c_ppb.max().item()
#     if max_val > 5e4:
#         logger.warning(f"[PHYSICS_WARNING] Unusually high concentration: {max_val:.2f} ppb")
#
#     # Debug spike trace
#     c_ppb_flat = c_ppb.flatten()
#     spike_idx = torch.argmax(c_ppb_flat)
#     seg_idx, puff_idx = np.unravel_index(spike_idx.item(), c_ppb.shape)
#     logger.critical(
#         "[SPIKE_TRACE] seg_idx=%d, puff_idx=%d, c_ppb=%.3e, q=%.3e, sigma_y=%.6f, sigma_z=%.6f, "
#         "denom=%.3e, exp_xy=%.3e, exp_z=%.3e, distance_m=%.3f" % (
#             seg_idx,
#             puff_idx,
#             c_ppb[seg_idx, puff_idx].item(),
#             q[puff_idx].item(),
#             sigma_y_vals[seg_idx, puff_idx].item(),
#             sigma_z_vals[seg_idx, puff_idx].item(),
#             denom[seg_idx, puff_idx].item(),
#             exp_xy[seg_idx, puff_idx].item(),
#             exp_z[seg_idx, puff_idx].item(),
#             distance[seg_idx, puff_idx].item()
#         )
#     )
#
#     # --- Near-field masking to avoid unrealistic Gaussian puff values ---
#     near_field_threshold_m = 20.0
#     near_mask = distance < near_field_threshold_m
#     if near_mask.any():
#         logger.critical(
#             f"[NEAR_FIELD_MASK] Masking {near_mask.sum().item()} segment–puff pairs < {near_field_threshold_m} m")
#         c_ppb[near_mask] = 0.0  # or torch.nan if you want to ignore instead of zero
#
#     if return_sigmas:
#         return c_ppb, sigma_y_vals, sigma_z_vals
#     else:
#         return c_ppb


def compute_sigma_y_vectorized(x_km_tensor, stab_code_tensor):
    """
    Vectorized computation of sigma_y using numeric stability class codes.
    """
    # Stability parameters for sigma_y (converted to tensors for vectorized lookup)
    stability_params_sigma_y = [
        {"c": 24.167, "d": 2.5334},  # A
        {"c": 18.333, "d": 1.8096},  # B
        {"c": 12.5,   "d": 1.0857},  # C
        {"c": 8.333,  "d": 0.72382}, # D
        {"c": 6.25,   "d": 0.54287}, # E
        {"c": 4.1667, "d": 0.36191}  # F
    ]
    c_vals = torch.tensor([stability_params_sigma_y[i]["c"] for i in stab_code_tensor], dtype=torch.float32)
    d_vals = torch.tensor([stability_params_sigma_y[i]["d"] for i in stab_code_tensor], dtype=torch.float32)

    theta_deg = c_vals - d_vals * torch.log(x_km_tensor)
    theta_rad = torch.deg2rad(theta_deg)
    return 465.11628 * x_km_tensor * torch.tan(theta_rad)


def compute_sigma_z_vectorized(x_km_tensor, stab_code_tensor):
    """
    Vectorized computation of sigma_z using numeric stability class codes.
    """
    # Define lookup tables per stability class
    stability_params_sigma_z = {
        0: [(0.10, 122.800, 0.94470), (0.15, 158.080, 1.05420), (0.20, 170.220, 1.09320),
            (0.25, 179.520, 1.12620), (0.30, 217.410, 1.26440), (0.40, 258.890, 1.40940),
            (0.50, 346.750, 1.72830), (3.11, 453.850, 2.11660)],
        1: [(0.20, 90.673, 0.93198), (0.21, 98.483, 0.98332), (0.40, 109.300, 1.09710),
            (10.0, 109.300, 1.09710)],
        2: [(100, 61.141, 0.91465)],
        3: [(0.30, 34.459, 0.86974), (1.00, 32.093, 0.81066), (3.00, 32.093, 0.64403),
            (10.00, 33.504, 0.60486), (30.00, 36.650, 0.56589), (100, 44.053, 0.51179)],
        4: [(0.10, 24.260, 0.83660), (0.30, 23.331, 0.81956), (1.00, 21.628, 0.75660),
            (2.00, 22.534, 0.57154), (4.00, 22.534, 0.57154), (10.00, 24.703, 0.50527),
            (20.00, 26.970, 0.46713), (40.00, 35.420, 0.37615), (100, 47.618, 0.29592)],
        5: [(0.20, 15.209, 0.81558), (0.21, 14.457, 0.78407), (0.70, 13.953, 0.68465),
            (1.00, 13.953, 0.63227), (2.00, 14.823, 0.54503), (3.00, 16.187, 0.46490),
            (7.00, 17.836, 0.41507), (15.00, 22.651, 0.32681), (30.00, 27.074, 0.27436),
            (60.00, 34.219, 0.21716)]
    }

    sigma_z_vals = torch.empty_like(x_km_tensor)
    for stab_code in range(6):  # Loop only over classes, not all data
        mask = stab_code_tensor == stab_code
        if mask.any():
            params = stability_params_sigma_z[stab_code]
            x_vals = x_km_tensor[mask]
            result = torch.empty_like(x_vals)
            for x_range, a, b in params:
                range_mask = x_vals <= x_range
                result[range_mask] = a * (x_vals[range_mask] ** b)
            sigma_z_vals[mask] = result
    return sigma_z_vals


""" This works perfectly for point sensors"""
def gaussian_puff_concentration_torch_point_batch(puffs, sensors, current_time, return_sigmas=False):
    """
    Batched Gaussian puff dispersion for POINT sensors (optimized).
    Args:
        puffs: dict with puff parameters (x0, y0, z0, t0, q, wind_speed, wind_direction, stab_idx)
        sensors: dict with 'x','y','z' as 1D tensors (num_sensors,)
        current_time: scalar (seconds)
    Returns:
        c_ppb: (num_sensors, num_puffs) torch.FloatTensor
        meta: dict of intermediate values (same shape)
        valid_mask: boolean mask of valid puff contributions (num_sensors, num_puffs)
    """

    # === Puff data ===
    x0 = puffs["x0"].view(1, -1)
    y0 = puffs["y0"].view(1, -1)
    z0 = puffs["z0"].view(1, -1)
    t0 = puffs["t0"].view(1, -1)
    q = puffs["q"].view(1, -1)

    wind_speed = puffs["wind_speed"].view(1, -1)
    theta_rad = (puffs["wind_direction"] * math.pi / 180.0).view(1, -1)

    # === Sensor coordinates ===
    sx = sensors["x"].view(-1, 1)
    sy = sensors["y"].view(-1, 1)
    sz = sensors["z"].view(-1, 1)

    # === Time since release ===
    t_elapsed_s = current_time - t0
    t_elapsed_hr = t_elapsed_s / 3600.0

    # === Puff centers advected with wind ===
    x_disp = x0 + wind_speed * t_elapsed_s * torch.cos(theta_rad)
    y_disp = y0 + wind_speed * t_elapsed_s * torch.sin(theta_rad)
    z_disp = z0

    # === Distances ===
    dx = sx - x_disp
    dy = sy - y_disp
    dz = sz - z_disp

    distance = torch.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
    distance = torch.clamp(distance, min=2.0)  # ✅ minimum distance clamp
    distance_km = distance / 1000.0

    # === Rotate coords to wind frame ===
    x_rot = dx * torch.cos(theta_rad) + dy * torch.sin(theta_rad)
    y_rot = -dx * torch.sin(theta_rad) + dy * torch.cos(theta_rad)

    # === Stability index (precomputed at puff creation) ===
    # puffs["stab_idx"] should be a 1D torch tensor of shape (num_puffs,)
    stab_tensor = puffs["stab_idx"].view(1, -1)

    # === Masks ===
    # near_field_threshold_m = 75.0
    near_field_threshold_m = 10.0
    valid_mask = distance >= near_field_threshold_m

    # === Compute sigmas ===
    sigma_y_vals = torch.zeros_like(distance, dtype=torch.float32)
    sigma_z_vals = torch.zeros_like(distance, dtype=torch.float32)

    if valid_mask.any():
        flat_dist_km = distance_km[valid_mask]
        flat_stab = stab_tensor.expand_as(distance_km)[valid_mask]

        sigma_y_flat = compute_sigma_y_vectorized(torch.clamp(flat_dist_km, min=0.05), flat_stab)
        sigma_z_flat = compute_sigma_z_vectorized(torch.clamp(flat_dist_km, min=0.05), flat_stab)

        sigma_y_vals[valid_mask] = sigma_y_flat
        sigma_z_vals[valid_mask] = sigma_z_flat

        # Apply time scaling
        time_factor = torch.clamp(torch.sqrt(t_elapsed_hr), max=1.0)
        sigma_y_vals *= (1.0 + time_factor)
        sigma_z_vals *= (1.0 + time_factor)

        # Minimum clamps
        sigma_y_vals = torch.clamp(sigma_y_vals, min=1.0)
        sigma_z_vals = torch.clamp(sigma_z_vals, min=0.5)

    # === Concentration (fused exponentials) ===
    denom = (math.pow(2 * math.pi, 1.5)) * sigma_y_vals ** 2 * sigma_z_vals
    exp_term = torch.exp(
        -(x_rot ** 2 + y_rot ** 2) / (2 * sigma_y_vals ** 2)
        - (dz ** 2) / (2 * sigma_z_vals ** 2)
    )
    c_kg_m3 = q * exp_term / denom

    ######################################
    # === Convert to ppb ===
    T, R, MW_CH4 = 288.15, 8.314, 16.04
    mol_m3 = (c_kg_m3 * 1000.0) / MW_CH4
    c_ppb = mol_m3 * (R * T / 101325) * 1e9

    # === Apply mask elementwise (per sensor & puff) ===
    c_ppb = c_ppb * valid_mask  # zero out invalid contributions

    # === Metadata dict ===
    meta = {
        "distance_3d_m": distance,
        "x_rot": x_rot,
        "y_rot": y_rot,
        "dz": dz,
        "sigma_y": sigma_y_vals,
        "sigma_z": sigma_z_vals,
        "wind_speed": wind_speed,
        "t_elapsed_hr": t_elapsed_hr,
        "stability_class": stab_tensor,
    }
    logger.critical(
        f"[DEBUG_MASK] sensors={sx.shape[0]}, puffs={x0.shape[1]}, valid_contribs={valid_mask.sum().item()}")

    if return_sigmas:
        return c_ppb, meta, valid_mask, sigma_y_vals, sigma_z_vals
    else:
        return c_ppb, meta, valid_mask

    # # === Convert to ppb ===
    # T, R, MW_CH4 = 288.15, 8.314, 16.04
    # mol_m3 = (c_kg_m3 * 1000.0) / MW_CH4
    # c_ppb = mol_m3 * (R * T / 101325) * 1e9
    #
    # # === Metadata dict ===
    # meta = {
    #     "distance_3d_m": distance,
    #     "x_rot": x_rot,
    #     "y_rot": y_rot,
    #     "dz": dz,
    #     "sigma_y": sigma_y_vals,
    #     "sigma_z": sigma_z_vals,
    #     "wind_speed": wind_speed,
    #     "t_elapsed_hr": t_elapsed_hr,
    #     "stability_class": stab_tensor,
    # }
    #
    # if return_sigmas:
    #     return c_ppb, meta, valid_mask, sigma_y_vals, sigma_z_vals
    # else:
    #     return c_ppb, meta, valid_mask


# Commented 08/28/2025 AT 6:45PM. This works but it is slow.
# def gaussian_puff_concentration_torch_point_batch(puffs, sensors, current_time, return_sigmas=False):
#     """
#     Batched Gaussian puff dispersion for POINT sensors.
#     Args:
#         puffs: dict with puff parameters (x0, y0, z0, t0, q, wind_speed, wind_direction)
#         sensors: dict with 'x','y','z' as 1D tensors (num_sensors,)
#         current_time: scalar (seconds)
#     Returns:
#         c_ppb: (num_sensors, num_puffs) torch.FloatTensor
#         meta: dict of intermediate values (same shape)
#         valid_mask: boolean mask of valid puff contributions (num_sensors, num_puffs)
#     """
#
#     # === Puff data ===
#     x0 = puffs["x0"].view(1, -1)
#     y0 = puffs["y0"].view(1, -1)
#     z0 = puffs["z0"].view(1, -1)
#     t0 = puffs["t0"].view(1, -1)
#     # Debugging only
#     # print("Puffs dictionary keys:", list(puffs.keys()))
#     # print("Puffs dictionary sample:", puffs)
#     # Debugging only
#
#     q = puffs["q"].view(1, -1)
#
#     wind_speed = puffs["wind_speed"].view(1, -1)
#     theta_rad = (puffs["wind_direction"] * math.pi / 180.0).view(1, -1)
#
#     # === Sensor coordinates ===
#     sx = sensors["x"].view(-1, 1)
#     sy = sensors["y"].view(-1, 1)
#     sz = sensors["z"].view(-1, 1)
#
#     # === Time since release ===
#     t_elapsed_s = current_time - t0
#     t_elapsed_hr = t_elapsed_s / 3600.0
#
#     # === Puff centers advected with wind ===
#     x_disp = x0 + wind_speed * t_elapsed_s * torch.cos(theta_rad)
#     y_disp = y0 + wind_speed * t_elapsed_s * torch.sin(theta_rad)
#     z_disp = z0
#
#     # === Distances ===
#     dx = sx - x_disp
#     dy = sy - y_disp
#     dz = sz - z_disp
#
#     distance = torch.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
#     distance = torch.clamp(distance, min=2.0)  # ✅ minimum distance clamp
#     distance_km = distance / 1000.0
#
#     # === Rotate coords to wind frame ===
#     x_rot = dx * torch.cos(theta_rad) + dy * torch.sin(theta_rad)
#     y_rot = -dx * torch.sin(theta_rad) + dy * torch.cos(theta_rad)
#
#     # === Stability classes per puff ===
#     stab_classes = determine_stability_class_vectorized_moderate_day(wind_speed.flatten())
#     stab_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5}
#     stab_tensor = torch.tensor([stab_map[c] for c in stab_classes],
#                                dtype=torch.long, device=distance.device).view(1, -1)
#
#     # === Masks ===
#     near_field_threshold_m = 75.0
#     valid_mask = distance >= near_field_threshold_m
#
#     # === Compute sigmas ===
#     sigma_y_vals = torch.zeros_like(distance, dtype=torch.float32)
#     sigma_z_vals = torch.zeros_like(distance, dtype=torch.float32)
#
#     if valid_mask.any():
#         flat_dist_km = distance_km[valid_mask]
#         flat_stab = stab_tensor.expand(distance_km.shape)[valid_mask]
#
#         sigma_y_flat = compute_sigma_y_vectorized(torch.clamp(flat_dist_km, min=0.05), flat_stab)
#         sigma_z_flat = compute_sigma_z_vectorized(torch.clamp(flat_dist_km, min=0.05), flat_stab)
#
#         sigma_y_vals[valid_mask] = sigma_y_flat
#         sigma_z_vals[valid_mask] = sigma_z_flat
#
#         # Apply time scaling
#         time_factor = torch.clamp(torch.sqrt(t_elapsed_hr), max=1.0)
#         sigma_y_vals *= (1.0 + time_factor)
#         sigma_z_vals *= (1.0 + time_factor)
#
#         # Minimum clamps
#         sigma_y_vals = torch.clamp(sigma_y_vals, min=1.0)
#         sigma_z_vals = torch.clamp(sigma_z_vals, min=0.5)
#
#     # === Concentration ===
#     denom = (math.pow(2 * math.pi, 1.5)) * sigma_y_vals ** 2 * sigma_z_vals
#     exp_xy = torch.exp(-(x_rot ** 2 + y_rot ** 2) / (2 * sigma_y_vals ** 2))
#     exp_z = torch.exp(-(dz ** 2) / (2 * sigma_z_vals ** 2))
#     c_kg_m3 = q * exp_xy * exp_z / denom
#
#     # Convert to ppb
#     T, R, MW_CH4 = 288.15, 8.314, 16.04
#     # mol_m3 = (c_kg_m3 * 1e6) / MW_CH4
#     mol_m3 = (c_kg_m3 * 1000.0) / MW_CH4
#
#     c_ppb = mol_m3 * (R * T / 101325) * 1e9
#
#     # === Metadata dict ===
#     meta = {
#         "distance_3d_m": distance,
#         "x_rot": x_rot,
#         "y_rot": y_rot,
#         "dz": dz,
#         "sigma_y": sigma_y_vals,
#         "sigma_z": sigma_z_vals,
#         "wind_speed": wind_speed,
#         "t_elapsed_hr": t_elapsed_hr,
#         "stability_class": stab_tensor
#     }
#
#     if return_sigmas:
#         return c_ppb, meta, valid_mask, sigma_y_vals, sigma_z_vals
#     else:
#         return c_ppb, meta, valid_mask


# ✅ Safe scalar extractor for logging/export
def safe_item(x):
    """Convert tensor → float safely (mean if multi-element)."""
    if isinstance(x, torch.Tensor):
        if x.numel() == 1:
            return x.item()
        else:
            return float(x.mean().item())  # or x.flatten()[0].item() if you want first element
    return float(x)



# def gaussian_puff_concentration_torch(puffs, sensor, current_time):  # Commented 08/22/2025 12:41PM
#     """
#     Calculate methane concentrations at a sensor from multiple puffs using Gaussian dispersion.
#
#     Args:
#         puffs: Dictionary with puff data (x0, y0, z0, t0, q, wind_speed, wind_direction)
#         sensor: Dictionary with sensor position (x, y, z)
#         current_time: Current time in seconds
#
#     Returns:
#         c_ppb: Methane concentrations in ppb
#         meta: Metadata dictionary with calculation details
#         valid_mask: Boolean mask of which puffs contributed
#     """
#     # Extract puff data
#     x0, y0, z0 = puffs["x0"], puffs["y0"], puffs["z0"]
#     t0, q = puffs["t0"], puffs["q"]
#     wind_speed, wind_dir_deg = puffs["wind_speed"], puffs["wind_direction"]
#
#     # Calculate puff ages and positions
#     t_elapsed_s = current_time - t0
#     t_elapsed_hr = t_elapsed_s / 3600.0
#
#     # Convert wind direction to radians
#     theta_rad = wind_dir_deg * (math.pi / 180.0)
#
#     # Calculate current puff positions
#     x_disp = x0 + wind_speed * t_elapsed_s * torch.cos(theta_rad)
#     y_disp = y0 + wind_speed * t_elapsed_s * torch.sin(theta_rad)
#     z_disp = z0
#
#     # Calculate distances and coordinate transforms
#     dx = sensor["x"] - x_disp
#     dy = sensor["y"] - y_disp
#     dz = sensor["z"] - z_disp
#
#     # # DEBUGGING STARTS HERE
#     # for i in range(len(dz)):
#     #     if abs(dz[i].item()) > 5.0:  # Large height difference
#     #         logger.critical(
#     #             f"🔍 HEIGHT DEBUG: sensor_z={sensor['z']:.1f}m, source_z={z_disp[i]:.1f}m, "
#     #             f"dz={dz[i]:.1f}m, distance_3d={torch.sqrt(dx[i] ** 2 + dy[i] ** 2 + dz[i] ** 2):.1f}m"
#     #         )
#     #         # DEBUGGING STOPS HERE
#
#     distance = torch.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
#
#     # Rotate coordinates to wind-aligned system
#     x_rot = dx * torch.cos(theta_rad) + dy * torch.sin(theta_rad)
#     y_rot = -dx * torch.sin(theta_rad) + dy * torch.cos(theta_rad)
#
#     # Filter valid puffs (age >= 0 only)
#     valid_mask = (t_elapsed_s >= 0)
#
#     # Apply filter to all variables
#     x_rot, y_rot, dz = x_rot[valid_mask], y_rot[valid_mask], dz[valid_mask]
#     distance, wind_speed = distance[valid_mask], wind_speed[valid_mask]
#     t_elapsed_hr, q = t_elapsed_hr[valid_mask], q[valid_mask]
#
#     # Calculate stability classes
#     stability_classes = determine_stability_class_vectorized_moderate_day(wind_speed)
#
#     # Calculate dispersion parameters
#     distance_km = distance / 1000.0
#     sigma_y_vals, sigma_z_vals = [], []
#
#     for i, dist_km in enumerate(distance_km):
#         stability_class = stability_classes[i]
#         sigma_y = compute_sigma_y(dist_km.item(), stability_class)
#         sigma_z = compute_sigma_z(dist_km.item(), stability_class)
#         sigma_y_vals.append(sigma_y)
#         sigma_z_vals.append(sigma_z)
#
#     # Convert to tensors
#     sigma_y = torch.tensor(sigma_y_vals, dtype=torch.float32)
#     sigma_z = torch.tensor(sigma_z_vals, dtype=torch.float32)
#
#     # Apply time scaling for puff spreading
#     time_factor = torch.clamp(torch.sqrt(t_elapsed_hr) / 2.0, max=1.0)
#     sigma_y *= (1.0 + time_factor)
#     sigma_z *= (1.0 + time_factor)
#
#     # Calculate Gaussian concentration
#     denom = (math.pow(2 * math.pi, 1.5)) * sigma_y ** 2 * sigma_z
#     exp_xy = torch.exp(-(x_rot ** 2 + y_rot ** 2) / (2 * sigma_y ** 2))
#     exp_z = torch.exp(-(dz ** 2) / (2 * sigma_z ** 2))
#     c_kg_m3 = q * exp_xy * exp_z / denom
#
#     # # ADD THIS DEBUG:
#     # for i in range(len(dz)):
#     #     if abs(dz[i].item()) > 5.0:
#     #         logger.critical(
#     #             f"📊 CONCENTRATION DEBUG: dz={dz[i]:.1f}m, sigma_z={sigma_z[i]:.1f}m, "
#     #             f"exp_z={exp_z[i]:.6f}, q={q[i]:.6f}kg, c_kg_m3={c_kg_m3[i]:.2e}"
#     #         )
#     #         # DEBUG ENDS HERE
#
#     # Convert to ppb (parts per billion)
#     T, R, MW_CH4 = 288.15, 8.314, 16.04  # Temperature (K), gas constant, methane MW
#     mol_m3 = (c_kg_m3 * 1e6) / MW_CH4
#     c_ppb = mol_m3 * (R * T / 101325) * 1e9
#
#     # Build metadata
#     meta = {
#         "distance_3d_m": distance, "x_rot": x_rot, "y_rot": y_rot, "dz": dz,
#         "sigma_y": sigma_y, "sigma_z": sigma_z, "wind_speed": wind_speed,
#         "t_elapsed_hr": t_elapsed_hr, "stability_class": stability_classes
#     }
#
#     return c_ppb, meta, valid_mask


def determine_stability_class(wind_speed, solar_radiation="Moderate", time_of_day="Day"):
    """
    Determines the Pasquill-Gifford stability class based on wind speed and solar radiation.

    :param wind_speed: Wind speed in m/s
    :param solar_radiation: One of {"Strong", "Moderate", "Slight", "None"}
    :param time_of_day: Either "Day" or "Night"
    :return: Stability class letter (A-F)
    """
    if time_of_day == "Night":
        # Nighttime conditions
        if wind_speed < 2:
            return "F"  # Very stable
        elif 2 <= wind_speed < 3:
            return "E"  # Stable
        else:
            return "D"  # Neutral

    # Daytime conditions based on solar radiation
    if solar_radiation == "Strong":
        if wind_speed < 2:
            return "A"  # Very unstable
        elif 2 <= wind_speed < 3:
            return "A"  # Very unstable
        elif 3 <= wind_speed < 5:
            return "B"  # Moderately unstable
        else:
            return "C"  # Slightly unstable
    elif solar_radiation == "Moderate":
        if wind_speed < 2:
            return "A"  # Very unstable
        elif 2 <= wind_speed < 3:
            return "B"  # Moderately unstable
        elif 3 <= wind_speed < 5:
            return "B"  # Moderately unstable
        else:
            return "C"  # Slightly unstable
    elif solar_radiation == "Slight":
        if wind_speed < 2:
            return "B"  # Moderately unstable
        elif 2 <= wind_speed < 5:
            return "C"  # Slightly unstable
        else:
            return "D"  # Neutral
    else:  # No solar radiation (overcast)
        return "D"  # Neutral


def determine_stability_class_vectorized_moderate_day(wind_speeds):
    """
    Vectorized version of determine_stability_class for Moderate solar radiation and Day time.
    Produces identical results to the original function but much faster.

    Logic for Moderate + Day:
    - wind_speed < 2 → "A" (Very unstable)
    - 2 <= wind_speed < 3 → "B" (Moderately unstable)
    - 3 <= wind_speed < 5 → "B" (Moderately unstable)
    - wind_speed >= 5 → "C" (Slightly unstable)
    """
    # Convert to numpy if it's a tensor
    if torch.is_tensor(wind_speeds):
        ws_np = wind_speeds.cpu().numpy()
    else:
        ws_np = np.array(wind_speeds)

    # Apply the exact same logic as the original function
    stability_classes = np.where(
        ws_np < 2, 'A',
        np.where(ws_np < 5, 'B', 'C') # 2-5 range returns 'B'
    )

    return stability_classes.tolist()


""" Stability class parameters from EPA for sigma_y"""
stability_params_sigma_y = {
    'A': {'c': 24.1670, 'd': 2.5334},
    'B': {'c': 18.3330, 'd': 1.8096},
    'C': {'c': 12.5000, 'd': 1.0857},
    'D': {'c': 8.3330, 'd': 0.72382},
    'E': {'c': 6.2500, 'd': 0.54287},
    'F': {'c': 4.1667, 'd': 0.36191},
}


def compute_sigma_y(x_km, stability_class):
    """
    Computes horizontal dispersion coefficient (σ_y) based on EPA guidelines.

    :param x_km: Downwind distance in kilometers
    :param stability_class: Stability class letter (A-F)
    :return: Horizontal dispersion coefficient in meters
    """
    params = stability_params_sigma_y[stability_class]
    c, d = params["c"], params["d"]

    theta_deg = c - d * math.log(x_km)
    theta_rad = math.radians(theta_deg)
    tan_theta = math.tan(theta_rad)
    sigma_y = 465.11628 * x_km * tan_theta

    return sigma_y


""" Stability class parameters from EPA for sigma_z"""
stability_params_sigma_z = {
    'A': [(0.10, 122.800, 0.94470), (0.15, 158.080, 1.05420), (0.20, 170.220, 1.09320),
          (0.25, 179.520, 1.12620), (0.30, 217.410, 1.26440), (0.40, 258.890, 1.40940),
          (0.50, 346.750, 1.72830), (3.11, 453.850, 2.11660)],

    'B': [(0.20, 90.673, 0.93198), (0.21, 98.483, 0.98332), (0.40, 109.300, 1.09710),
          (10.0, 109.300, 1.09710)],

    'C': [(100, 61.141, 0.91465)],  # Single value for all x in this class

    'D': [(0.30, 34.459, 0.86974), (1.00, 32.093, 0.81066), (3.00, 32.093, 0.64403),
          (10.00, 33.504, 0.60486), (30.00, 36.650, 0.56589), (100, 44.053, 0.51179)],

    'E': [(0.10, 24.260, 0.83660), (0.30, 23.331, 0.81956), (1.00, 21.628, 0.75660),
          (2.00, 22.534, 0.57154), (4.00, 22.534, 0.57154), (10.00, 24.703, 0.50527),
          (20.00, 26.970, 0.46713), (40.00, 35.420, 0.37615), (100, 47.618, 0.29592)],

    'F': [(0.20, 15.209, 0.81558), (0.21, 14.457, 0.78407), (0.70, 13.953, 0.68465),
          (1.00, 13.953, 0.63227), (2.00, 14.823, 0.54503), (3.00, 16.187, 0.46490),
          (7.00, 17.836, 0.41507), (15.00, 22.651, 0.32681), (30.00, 27.074, 0.27436),
          (60.00, 34.219, 0.21716)]
}


def compute_sigma_z(x_km, stability_class):
    """
    Computes vertical dispersion coefficient (σ_z) based on EPA guidelines.

    :param x_km: Downwind distance in kilometers
    :param stability_class: Stability class letter (A-F)
    :return: Vertical dispersion coefficient in meters
    """
    params = stability_params_sigma_z[stability_class]

    for x_range, a, b in params:
        if x_km <= x_range:
            sigma_z = a * (x_km ** b)
            return sigma_z

    # Use the last set if x_km exceeds all known ranges
    a, b = params[-1][1], params[-1][2]
    sigma_z = a * (x_km ** b)
    return sigma_z







