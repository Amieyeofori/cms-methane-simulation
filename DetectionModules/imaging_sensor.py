


#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Custom Configuration Error
class ConfigurationError(Exception):
    """Raised when there's a critical configuration issue preventing simulation."""
    def __init__(self, message):
        self.message = message
        super().__init__(self.message)

    def __str__(self):
        return f"Configuration Error: {self.message}"
# For Diagnostic Purposes Only!

"""
imaging_sensor.py

Enhanced imaging sensor implementation with comprehensive post-simulation analysis
matching the point sensor's debugging and analysis capabilities.

"""

import os
import time
import math
import logging
import numpy as np
import pandas as pd
from collections import Counter

from collections import defaultdict, deque
from scipy import ndimage
from skimage import measure, filters
import torch

from EmissionSimModules.methane_gas_dispersion import gaussian_puff_concentration_torch_point_batch
from DetectionModules.abstract_detection_method import DetectionMethod
from DetectionModules.site_monitor_utils import Sensor

logger = logging.getLogger(__name__)


def create_attribution_deque():
    """
    Standalone function to create attribution deque.
    Moved outside the class to be picklable.
    """
    return deque(maxlen=15)


def create_equipment_deque():
    """
    Standalone function to create equipment deque.
    Moved outside the class to be picklable.
    """
    return deque(maxlen=30)



class ImagingSensorView:
    def __init__(self, position, orientation_deg, fov_deg, resolution, pixel_size_m, site):
        """
        Represents a single imaging sensor (camera) that projects a 2D field of view into the 3D space.

        Args:
            position (tuple): Camera position (x, y, z) in meters.
            orientation_deg (float): Camera orientation (yaw angle in degrees, 0° = x-axis).
            fov_deg (float): Field of view angle in degrees (assumes symmetric square FOV).
            resolution (tuple): Resolution of the image (height, width).
            pixel_size_m (float): Physical size of each pixel (in meters).
            site (str): Site name this camera belongs to.
        """
        self.position = position
        self.orientation_deg = orientation_deg
        self.fov_deg = fov_deg
        self.resolution = resolution
        self.pixel_size_m = pixel_size_m
        self.site = site

        self.camera_id = f"{site}_camera_{round(orientation_deg):03d}"
        self.image_height, self.image_width = resolution

        # Calculate focal length based on FOV
        self.focal_length = (self.image_width * pixel_size_m) / (2 * math.tan(math.radians(fov_deg) / 2))

        # Generate pixel ray directions in global coordinates
        self.pixel_rays = self._compute_pixel_rays()

    def _compute_pixel_rays(self):
        """
        Compute unit direction vectors for each pixel, rotated by camera orientation.

        Returns:
            np.ndarray: Array of shape (H, W, 3) representing ray directions for each pixel.
        """
        H, W = self.image_height, self.image_width
        rays = np.zeros((H, W, 3), dtype=np.float32)

        # Build camera intrinsic grid
        x_range = (np.arange(W) - W / 2 + 0.5) * self.pixel_size_m
        y_range = (np.arange(H) - H / 2 + 0.5) * self.pixel_size_m
        xv, yv = np.meshgrid(x_range, y_range)

        # Rays in camera space (forward is +z)
        zv = np.full_like(xv, self.focal_length)
        directions = np.stack([xv, yv, zv], axis=-1)  # shape (H, W, 3)

        # Normalize
        norms = np.linalg.norm(directions, axis=-1, keepdims=True)
        directions /= norms

        # Rotate by orientation_deg around Z axis
        angle_rad = np.radians(self.orientation_deg)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        Rz = np.array([
            [cos_a, -sin_a, 0],
            [sin_a,  cos_a, 0],
            [0,      0,     1]
        ])

        directions_rotated = directions @ Rz.T  # shape (H, W, 3)

        return directions_rotated  # shape (H, W, 3)

    def get_pixel_rays(self):
        """
        Return pixel ray directions (unit vectors) in global coordinates.

        Returns:
            np.ndarray: (H, W, 3) array of ray directions.
        """
        return self.pixel_rays

    def get_camera_position(self):
        """
        Return the camera's global position.

        Returns:
            tuple: (x, y, z) position of the camera.
        """
        return self.position


class ImagingSensor(DetectionMethod):
    def __init__(self, time, parameters, gas_field, sitedict, dispatch_object,
                 mc_num=None, program_name=None, tech_params=None,
                 persistence_window_seconds=5):
        """
        Initialize the ImagingSensor detection method for continuous 2D imaging-based monitoring.
        """
        # --- Validate critical parameters ---
        required_keys = [
            "camera_count",
            "camera_positions",
            "camera_orientations_deg",
            "fov_deg",
            "image_resolution",
            "pixel_size_m",
            "detection_threshold_ppb",
            "ophrs",
            "op_envelope"
        ]
        for key in required_keys:
            if key not in parameters:
                raise ValueError(f"[ImagingSensor.__init__] Missing required parameter: '{key}'")

        # --- Extract key parameters ---
        detection_threshold_ppb = float(parameters["detection_threshold_ppb"])

        super().__init__(time=time)

        # Core attributes
        self.time = time
        self.parameters = parameters
        self.gas_field = gas_field
        self.sitedict = sitedict
        self.site_met_data = gas_field.site_met_data
        self.dispatch_object = dispatch_object
        self.mc_num = mc_num
        self.program_name = program_name
        self.tech_params = tech_params

        if self.tech_params is None:
            raise ValueError("[ImagingSensor.__init__] ❌ Missing required argument: 'tech_params'")

        self.time_unit = self.time.time_resolution
        self.detection_threshold_ppb = detection_threshold_ppb

        # Sensor configuration
        self.camera_count = int(parameters["camera_count"])
        self.camera_positions = parameters["camera_positions"]
        self.camera_orientations = parameters["camera_orientations_deg"]
        self.fov_deg = float(parameters["fov_deg"])
        self.image_resolution = tuple(parameters["image_resolution"])
        self.pixel_size_m = float(parameters["pixel_size_m"])

        if "slice_height_m" not in parameters:
            raise ConfigurationError("[ImagingSensor] Missing required parameter: 'slice_height_m'")
        self.slice_height_m = float(parameters["slice_height_m"])

        if "rendering_method" not in parameters:
            raise ConfigurationError("[ImagingSensor] Missing required parameter: 'rendering_method'")
        self.rendering_method = parameters["rendering_method"]

        # Operational parameters
        self.operating_hours = {
            "begin": int(parameters["ophrs"]["begin"]),
            "end": int(parameters["ophrs"]["end"])
        }
        self.operating_envelope = parameters["op_envelope"]

        # Validate dispatch and program
        if dispatch_object is None:
            raise ValueError("[ImagingSensor.__init__] ❌ 'dispatch_object' is None")
        if program_name is None:
            raise ValueError("[ImagingSensor.__init__] ❌ Missing 'program_name'")

        # Initialize imaging sensors per site
        self.sensor_views = self._initialize_sensor_views()

        # Total sensor tracking
        self.simulation_total_sensors = int(parameters.get("simulation_total_sensors", self.camera_count))
        self.deployed_sensors = self.camera_count

        # Rolling window configuration
        time_unit_multipliers = {
            "second": {"window": 10, "background": 5},
            "minute": {"window": 30, "background": 5},
            "hour": {"window": 30, "background": 5}
        }
        config = time_unit_multipliers.get(self.time_unit, time_unit_multipliers["hour"])
        self.rolling_window_size = config["window"]
        self.background_min_history = config["background"]

        # Puff and emission tracking
        self.active_puffs = {site: [] for site in self.sitedict}
        self.active_emission_indices = {site: {} for site in self.sitedict}

        # Detection tracking structures
        self.attribution_history = defaultdict(create_attribution_deque)
        self.equipment_attribution_history = defaultdict(create_equipment_deque)
        self.equipment_persistent_timestep = {}

        self.detection_timesteps = []
        self.repair_dispatches = []
        self.detection_episodes = []
        self.current_episodes = {}
        self.site_detection_tracker = {}

        # Signal history
        self.image_signal_history = {site: deque(maxlen=self.background_min_history) for site in self.sitedict}

        # Imaging episode tracking
        self.image_episodes = {site: {} for site in self.sitedict}
        self.completed_image_episodes = []

        # Temporal coverage and diagnostics
        self.camera_activation_counts = Counter()
        self._site_coverage_records = []
        self._coverage_records = []
        self.image_contribution_log = []

        # Persistence settings
        self.persistence_window_seconds = persistence_window_seconds
        self.episode_threshold_timesteps = max(1, int(persistence_window_seconds / self.time.delta_t))

        # Log init
        logger.info(
            f"[ImagingSensor] Initialized with {self.camera_count} cameras, "
            f"detection threshold: {self.detection_threshold_ppb} ppb, "
            f"image resolution: {self.image_resolution}, FOV: {self.fov_deg}°"
        )

        # Optimize torch
        torch.set_num_threads(4)

    def _initialize_sensor_views(self):
        """
        Initialize the ImagingSensorView objects for each site and each camera.

        Returns:
            dict: site_name → list of ImagingSensorView objects
        """
        site_views = {}

        for site_name in self.sitedict:
            site_views[site_name] = []

            for i in range(self.camera_count):
                try:
                    position = tuple(self.camera_positions[i])
                    orientation = float(self.camera_orientations[i])
                except IndexError:
                    raise ConfigurationError(
                        f"[ImagingSensor] camera_count={self.camera_count}, but fewer than {self.camera_count} "
                        f"positions or orientations were provided"
                    )

                # Create camera view instance
                camera_view = ImagingSensorView(
                    position=position,
                    orientation_deg=orientation,
                    fov_deg=self.fov_deg,
                    resolution=self.image_resolution,
                    pixel_size_m=self.pixel_size_m,
                    site=site_name
                )

                site_views[site_name].append(camera_view)

        return site_views

    def _initialize_imaging_configuration(self):
        """
        Configure imaging sensors based on site layout.
        Builds camera views and logs their projection configuration.
        """
        imaging_configurations = {}

        for site_name, site_data in self.sitedict.items():
            site_dims = site_data.get("site_dimensions")
            if not site_dims or len(site_dims) != 2:
                raise ConfigurationError(f"Invalid site dimensions for {site_name}: {site_dims}")

            site_width, site_height = site_dims

            # Validate that sensor_views exist
            if site_name not in self.sensor_views:
                raise ConfigurationError(f"No imaging views initialized for site {site_name}")

            site_views = self.sensor_views[site_name]
            imaging_configurations[site_name] = site_views

            logger.info(
                f"[_initialize_imaging_configuration] Site {site_name}:\n"
                f"  Site Dimensions: {site_width} x {site_height} m\n"
                f"  Number of Cameras: {len(site_views)}\n"
                f"  Image Resolution: {self.image_resolution}\n"
                f"  FOV: {self.fov_deg}°, Slice Height: {self.slice_height_m} m"
            )

        return imaging_configurations


    def find_all_active_components_for_equipment(self, equipment_name, current_time_step):
        """Find ALL active, repairable components for an equipment (not just detected ones)"""
        all_components = []

        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]
            site_df = site_obj.emissions_df

            # Filter for this equipment's components that are:
            # 1. From this equipment
            # 2. Currently active (started but not ended)
            # 3. Not already repaired
            # 4. Repairable
            equipment_emissions = site_df[
                (site_df["equipment_name"] == equipment_name) &
                (site_df["start_time"] <= current_time_step) &
                (site_df["end_time"] > current_time_step) &
                (site_df["repaired"] == False) &
                (site_df["reparable"] == True)
                ]

            for idx, row in equipment_emissions.iterrows():
                all_components.append({
                    'comp_key': row["comp_key"],
                    'site_name': site_name,
                    'emission_idx': idx,
                    'row': row
                })

        return all_components

    def _expire_old_puffs(self, site_name, current_time, max_distance_m=50):
        """
        Marks puffs as expired if they exceed a travel distance threshold from origin.

        Args:
            site_name (str): Name of the site
            current_time (float): Current time in native time units
            max_distance_m (float): Maximum allowed puff travel distance (meters)
        """
        active = self.active_puffs.get(site_name, [])
        if not active:
            return

        logger.debug(f"[_expire_old_puffs] Evaluating {len(active)} puffs for site '{site_name}'")

        for puff in active:
            t_elapsed = current_time - puff["t0"]
            if abs(t_elapsed - round(t_elapsed)) > 0.001:  # Only log fractional ages
                logger.critical(
                    f"[DEBUG_FRACTIONAL] puff_id={puff['puff_id']}, t0={puff['t0']}, current_time={current_time}, t_elapsed={t_elapsed}")

            # Convert elapsed time to seconds for physics calculations
            if self.time.time_resolution == "second":
                t_elapsed_s = t_elapsed
            elif self.time.time_resolution == "minute":
                t_elapsed_s = t_elapsed * 60
            else:  # hour
                t_elapsed_s = t_elapsed * 3600

            logger.critical(f"[DEBUG_PUFF_AGE] t_elapsed = {t_elapsed} (type: {type(t_elapsed)})")
            puff["puff_age_seconds"] = t_elapsed  # Store in native units

            # Puff not released yet — do not expire or simulate
            if t_elapsed < 0:
                puff["expired"] = False
                logger.debug(
                    f"[_expire_old_puffs] Puff {puff['puff_id']} not yet released (age={t_elapsed:.2f} {self.time_unit}) — skipping expiration"
                )
                continue

            # Calculate puff position and distance using seconds
            wind_speed = puff["wind_speed"]
            wind_dir_rad = np.deg2rad(puff["wind_direction"])

            x_disp = puff["x0"] + wind_speed * t_elapsed_s * np.cos(wind_dir_rad)
            y_disp = puff["y0"] + wind_speed * t_elapsed_s * np.sin(wind_dir_rad)
            z_disp = puff["z0"]

            dx, dy, dz = x_disp - puff["x0"], y_disp - puff["y0"], z_disp - puff["z0"]
            distance = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

            puff["puff_distance_m"] = distance
            puff["expired"] = wind_speed == 0 or distance > max_distance_m

            logger.debug(
                f"[_expire_old_puffs] Puff {puff['puff_id']} — age={t_elapsed:.2f} {self.time_unit}, "
                f"distance={distance:.2f} m, expired={puff['expired']}"
            )

        # Drop expired puffs
        self.active_puffs[site_name] = [p for p in active if not p.get("expired", False)]

    def _compute_imaging_equipment_signal_matrix(self, site_name, current_time, debug_mode=False):
        """
        Compute per-equipment methane signal for all pixels in each camera view (imaging sensor).

        Returns:
            view_eq_signal: dict {camera_id: {equipment_name: avg_pixel_ppb,
                                              "_total_image": total_avg_ppb}}
            pixel_contribution_records: list of debug records (if debug_mode=True)
        """
        view_eq_signal = defaultdict(lambda: defaultdict(float))
        pixel_contribution_records = []

        active_puffs = self.active_puffs.get(site_name, [])
        camera_views = self.site_views.get(site_name, [])

        if not active_puffs or not camera_views:
            logger.debug(f"[IESM_IMAGE] No puffs ({len(active_puffs)}) or views ({len(camera_views)}) for {site_name}")
            return view_eq_signal, pixel_contribution_records

        # Convert puffs to tensors
        puff_tensor_dict = {
            k: torch.tensor([puff[k] for puff in active_puffs], dtype=torch.float32)
            for k in ["x0", "y0", "z0", "t0", "q", "wind_speed", "wind_direction"]
        }
        equipment_list = [puff["equipment_name"] for puff in active_puffs]

        # Age filtering (avoid fresh puff spikes)
        age = current_time - puff_tensor_dict["t0"]
        min_age = 5  # seconds
        valid_mask = (age >= min_age)
        if valid_mask.sum().item() == 0:
            return view_eq_signal, pixel_contribution_records

        filtered_puff_dict = {k: v[valid_mask] for k, v in puff_tensor_dict.items()}
        filtered_equipment = [equip for i, equip in enumerate(equipment_list) if valid_mask[i]]

        # Render per camera view
        for view in camera_views:
            pixel_sample_points = view.get_pixel_sample_points(num_samples=1, max_distance=10.0)  # (H, W, 1, 3)
            sample_coords = pixel_sample_points[:, :, 0, :]  # shape (H, W, 3)

            H, W = sample_coords.shape[:2]
            flat_x = torch.tensor(sample_coords[:, :, 0].reshape(-1), dtype=torch.float32)
            flat_y = torch.tensor(sample_coords[:, :, 1].reshape(-1), dtype=torch.float32)
            flat_z = torch.full_like(flat_x, self.slice_height_m)  # force to imaging plane height

            seg_tensor = {"x": flat_x, "y": flat_y, "z": flat_z}

            # Use 2D slice renderer (this must exist in your codebase)
            c_ppb_tensor = gaussian_puff_concentration_torch_point_batch(
                filtered_puff_dict, seg_tensor, current_time
            )  # shape (num_pixels, num_puffs)

            # c_ppb_tensor = gaussian_puff_concentration_torch_slice( # Uncomment this
            #     filtered_puff_dict, seg_tensor, current_time
            # )  # shape (num_pixels, num_puffs)

            c_ppb = c_ppb_tensor.numpy().reshape(H, W, -1)  # shape (H, W, num_puffs)

            # Total image signal per pixel
            pixel_totals = np.sum(c_ppb, axis=-1)  # shape (H, W)
            avg_ppb = np.mean(pixel_totals)

            # Attribution to equipment
            equipment_totals = defaultdict(float)
            for puff_idx, equip_name in enumerate(filtered_equipment):
                equipment_totals[equip_name] += np.sum(c_ppb[:, :, puff_idx])

                if debug_mode:
                    for i in range(H):
                        for j in range(W):
                            pixel_contribution_records.append({
                                "timestep": int(current_time),
                                "site_name": site_name,
                                "camera_id": view.camera_id,
                                "pixel_row": i,
                                "pixel_col": j,
                                "equipment_name": equip_name,
                                "pixel_contribution_ppb": c_ppb[i, j, puff_idx]
                            })

            # Normalize equipment contributions
            for equip_name, total_ppb in equipment_totals.items():
                view_eq_signal[view.camera_id][equip_name] = total_ppb / (H * W)

            view_eq_signal[view.camera_id]["_total_image"] = avg_ppb

            if debug_mode:
                logger.debug(
                    f"[IESM_DEBUG] Camera {view.camera_id}: mean={np.mean(pixel_totals):.2f}, "
                    f"max_pixel_ppb={np.max(pixel_totals):.2f}"
                )

        return view_eq_signal, pixel_contribution_records

    def save_image_equipment_signals(self, output_dir, timestep_min):
        """
        Save per-pixel equipment methane readings to CSV for debugging.

        Args:
            output_dir (str): Directory where the CSV files will be stored
            timestep_min (float): Current simulation time (used in filename)
        """
        df = pd.DataFrame(self.image_contribution_log)

        if df.empty:
            logger.warning("[save_image_equipment_signals] ⚠️ No image-equipment readings to save.")
            return

        # Ensure directory exists
        os.makedirs(output_dir, exist_ok=True)

        # Filepath for this timestep
        filename = f"image_equipment_signals_t{int(timestep_min)}.csv"
        filepath = os.path.join(output_dir, filename)

        # Save to CSV
        df.to_csv(filepath, index=False)
        logger.info(f"[save_image_equipment_signals] ✅ Saved image-equipment readings to {filepath}")

        # Consolidated file for all timesteps
        consolidated_filepath = os.path.join(output_dir, "consolidated_image_equipment_signals.csv")
        if not os.path.exists(consolidated_filepath):
            df.to_csv(consolidated_filepath, index=False, mode='w')
        else:
            df.to_csv(consolidated_filepath, index=False, mode='a', header=False)

        logger.info(
            f"[save_image_equipment_signals] Consolidated file updated: {consolidated_filepath}\n"
            f"  Records in this timestep: {len(df)}"
        )


    def compute_dmin_across_sites(self):
        """
        Compute the minimum horizontal (2D) distance between any beam segment
        and any component across all sites.

        Returns:
            float: Minimum source-beam distance (d_min) in meters
        """
        min_distance = float('inf')

        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]
            components = site_obj.comp_dict.values()
            beams = self.site_beams.get(site_name, [])

            for comp in components:
                comp_pos = comp.get("position")
                if comp_pos is None:
                    continue
                cx, cy = comp_pos[:2]

                for beam in beams:
                    # Check distance to beam start, end, and all segments
                    beam_positions = [beam.start[:2], beam.end[:2]] + [seg[:2] for seg in beam.get_segments()]

                    for beam_point in beam_positions:
                        bx, by = beam_point
                        dx = bx - cx
                        dy = by - cy
                        dist = (dx ** 2 + dy ** 2) ** 0.5

                        if dist < min_distance:
                            min_distance = dist
                            logger.debug(
                                f"[compute_dmin_across_sites] New minimum distance: "
                                f"{min_distance:.2f} m between component at {comp_pos} "
                                f"and beam point {beam_point}"
                            )

        logger.info(f"[compute_dmin_across_sites] ✅ Minimum source-beam distance: d_min = {min_distance:.2f} m")
        return min_distance

    def compute_dmin_across_sites(self):
        """
        Compute the minimum 2D distance between any imaging sensor's pixel footprint
        and any component across all sites.

        Returns:
            float: Minimum source-pixel-ray distance (d_min) in meters
        """
        min_distance = float('inf')

        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]
            components = site_obj.comp_dict.values()
            views = self.site_views.get(site_name, [])

            for comp in components:
                comp_pos = comp.get("position")
                if comp_pos is None:
                    continue
                cx, cy = comp_pos[:2]

                for view in views:
                    try:
                        pixel_samples = view.get_pixel_sample_points(num_samples=1, max_distance=10.0)
                        pixel_2d = pixel_samples[:, :, 0, :2].reshape(-1, 2)  # Only use (x, y)
                    except Exception as e:
                        logger.warning(f"[compute_dmin] View {view.camera_id} failed sample extraction: {e}")
                        continue

                    for px, py in pixel_2d:
                        dx, dy = px - cx, py - cy
                        dist = (dx ** 2 + dy ** 2) ** 0.5
                        if dist < min_distance:
                            min_distance = dist
                            logger.debug(
                                f"[compute_dmin_across_sites] New d_min={min_distance:.2f} m "
                                f"from component {comp_pos} to pixel ({px:.2f}, {py:.2f})"
                            )

        logger.info(f"[compute_dmin_across_sites] ✅ Minimum source-pixel distance: d_min = {min_distance:.2f} m")
        return min_distance

    def _create_puffs_from_emissions(self, site_name, site_obj, current_time):
        """
        Generate new Gaussian puffs for all active emissions at a given site and timestep.
        Ensures meteorological data and types are in correct format for downstream vectorization.
        """
        logger.info(f"[_create_puffs_from_emissions] 🏭 Site: {site_name} — t = {current_time:.2f} {self.time_unit}")

        new_puffs = []
        skip_reason = None

        # --- Get emissions data ---
        emissions_df = site_obj.emissions_df
        if emissions_df.empty:
            skip_reason = "no emissions data available"
        else:
            logger.debug(f"[_create_puffs_from_emissions] Found {len(emissions_df)} total emissions, "
                         f"checking for active at t={current_time}")

        # --- Get meteorological data ---
        if not skip_reason:
            met_data = site_obj.site_met_data

            # Convert to torch tensors early (guarantees .repeat works later)
            wind_speed_arr = torch.as_tensor(met_data["wind_speed"], dtype=torch.float32)
            wind_dir_arr = torch.as_tensor(met_data["wind_direction"], dtype=torch.float32)

            met_data_len = wind_speed_arr.shape[0]
            time_idx = int(current_time) % met_data_len

            wind_speed = wind_speed_arr[time_idx]
            wind_direction = wind_dir_arr[time_idx]

            logger.debug(f"[_create_puffs_from_emissions] Met conditions: "
                         f"wind_speed={wind_speed:.2f} m/s, wind_direction={wind_direction:.1f}°")

        # --- Check wind conditions ---
        if not skip_reason and wind_speed <= 0:
            skip_reason = f"wind speed is zero or negative ({wind_speed:.2f})"

        # --- Filter active emissions ---
        if not skip_reason:
            active_emissions = emissions_df[
                (emissions_df["start_time"] <= current_time) &
                (emissions_df["end_time"] > current_time) &
                (emissions_df["repaired"] == False)
                ]
            if active_emissions.empty:
                skip_reason = f"no active emissions at t={current_time}"

        # --- Puff timing parameters ---
        if not skip_reason:
            puff_dt = self.site_puff_dt.get(site_name)
            if puff_dt is None:
                skip_reason = f"missing puff_dt for site"
            elif puff_dt <= 0:
                skip_reason = f"invalid puff_dt: {puff_dt}"

        # --- Early exit ---
        if skip_reason:
            logger.warning(f"[_create_puffs_from_emissions] 🚫 Skipping puff creation for {site_name}: {skip_reason}")
            return

        # --- Create puffs ---
        logger.debug(f"[_create_puffs_from_emissions] Processing {len(active_emissions)} active emissions")

        for emission_idx in active_emissions.index:
            row = active_emissions.loc[emission_idx]

        # for _, row in active_emissions.iterrows():

            comp_key = row["comp_key"]
            flux = row["flux"]

            if comp_key not in site_obj.comp_dict:
                logger.error(f"[_create_puffs_from_emissions] Missing component: {comp_key}")
                continue

            ################
            pos = site_obj.comp_dict[comp_key]["position"]
            equip_name = site_obj.comp_dict[comp_key]["equipment_name"]
            comp_index = site_obj.comp_dict[comp_key]["parameters"].comp_index

            if pd.isna(equip_name) or equip_name is None:
                logger.critical(
                    f"[_create_puffs_from_emissions] Found nan equipment_name for comp_key={comp_key}, pos={pos}")
                continue

            if puff_dt is None or puff_dt <= 0:
                logger.error(
                    f"[_create_puffs_from_emissions] 💥 Invalid puff_dt ({puff_dt}) for site {site_name}, comp_key={comp_key} — skipping.")
                continue

            n_puffs = int(np.ceil(self.time.delta_t / puff_dt))
            if n_puffs == 0:
                logger.debug(
                    f"[_create_puffs_from_emissions] No puffs created - puff_dt ({puff_dt:.4f}s) > delta_t ({self.time.delta_t:.3f}s)")
                continue

            logger.info(f"[_create_puffs_from_emissions] 🔄 {comp_key} → {n_puffs} puffs (flux={flux} g/s)")

            for i in range(n_puffs):
                puff_t0 = current_time - i * puff_dt

                if abs(puff_t0 - round(puff_t0)) > 0.001:
                    logger.critical(
                        f"[DEBUG_FRACTIONAL_T0] ⚠️ FRACTIONAL t0 detected! current_time={current_time}, i={i}, puff_dt={puff_dt}")

                puff_id = f"{comp_key}__{int(round(current_time))}_{i}"
                if any(p["puff_id"] == puff_id for p in self.active_puffs.get(site_name, [])):
                    continue

                if self.time.time_resolution == "second":
                    q_kg = flux / 1000 * puff_dt
                else:
                    q_kg = flux / 1000 * puff_dt * 60

                puff = {
                    "x0": pos[0], "y0": pos[1], "z0": pos[2],
                    "q": q_kg, "q_kg": q_kg, "flux_g_s": flux,
                    # 🚀 Store wind as tensor-ready floats
                    "wind_speed": float(wind_speed),
                    "wind_direction": float(wind_direction),
                    "equipment_name": equip_name, "comp_key": comp_key,
                    "comp_index": comp_index,
                    "t0": puff_t0, "t0_sec": puff_t0, "puff_id": puff_id
                }

                # self.active_emission_indices[site_name][comp_key] = row.name
                self.active_emission_indices[site_name][comp_key] = emission_idx

                new_puffs.append(puff)

        self.active_puffs.setdefault(site_name, []).extend(new_puffs)

        if new_puffs:
            logger.critical(f"[_create_puffs_from_emissions] 🧪 Created {len(new_puffs)} puffs for {site_name}")
            logger.critical(f"[_create_puffs_from_emissions] Sample puff: {new_puffs[0]}")
        else:
            logger.critical(f"[_create_puffs_from_emissions] ❌ NO PUFFS CREATED for {site_name}")


    def _create_puffs_from_emissions(self, site_name, site_obj, current_time):
        """
        Generate new Gaussian puffs for all active emissions at a given site and timestep.
        Ensures meteorological data and types are in correct format for downstream vectorization.
        """
        logger.info(f"[_create_puffs_from_emissions] 🏭 Site: {site_name} — t = {current_time:.2f} {self.time_unit}")

        new_puffs = []
        skip_reason = None

        # --- Get emissions data ---
        emissions_df = site_obj.emissions_df
        if emissions_df.empty:
            skip_reason = "no emissions data available"
        else:
            logger.debug(f"[_create_puffs_from_emissions] Found {len(emissions_df)} total emissions, "
                         f"checking for active at t={current_time}")

        # --- Get meteorological data ---
        if not skip_reason:
            met_data = site_obj.site_met_data

            # Convert to torch tensors early (guarantees .repeat works later)
            wind_speed_arr = torch.as_tensor(met_data["wind_speed"], dtype=torch.float32)
            wind_dir_arr = torch.as_tensor(met_data["wind_direction"], dtype=torch.float32)

            met_data_len = wind_speed_arr.shape[0]
            time_idx = int(current_time) % met_data_len

            wind_speed = wind_speed_arr[time_idx]
            wind_direction = wind_dir_arr[time_idx]

            logger.debug(f"[_create_puffs_from_emissions] Met conditions: "
                         f"wind_speed={wind_speed:.2f} m/s, wind_direction={wind_direction:.1f}°")

        # --- Check wind conditions ---
        if not skip_reason and wind_speed <= 0:
            skip_reason = f"wind speed is zero or negative ({wind_speed:.2f})"

        # --- Filter active emissions ---
        if not skip_reason:
            active_emissions = emissions_df[
                (emissions_df["start_time"] <= current_time) &
                (emissions_df["end_time"] > current_time) &
                (emissions_df["repaired"] == False)
                ]
            if active_emissions.empty:
                skip_reason = f"no active emissions at t={current_time}"

        # --- Puff timing parameters ---
        if not skip_reason:
            puff_dt = self.site_puff_dt.get(site_name)
            if puff_dt is None:
                skip_reason = f"missing puff_dt for site"
            elif puff_dt <= 0:
                skip_reason = f"invalid puff_dt: {puff_dt}"

        # --- Early exit ---
        if skip_reason:
            logger.warning(f"[_create_puffs_from_emissions] 🚫 Skipping puff creation for {site_name}: {skip_reason}")
            return

        # --- Create puffs ---
        logger.debug(f"[_create_puffs_from_emissions] Processing {len(active_emissions)} active emissions")

        for emission_idx in active_emissions.index:
            row = active_emissions.loc[emission_idx]

        # for _, row in active_emissions.iterrows():

            comp_key = row["comp_key"]
            flux = row["flux"]

            if comp_key not in site_obj.comp_dict:
                logger.error(f"[_create_puffs_from_emissions] Missing component: {comp_key}")
                continue

            ################
            pos = site_obj.comp_dict[comp_key]["position"]
            equip_name = site_obj.comp_dict[comp_key]["equipment_name"]
            comp_index = site_obj.comp_dict[comp_key]["parameters"].comp_index

            if pd.isna(equip_name) or equip_name is None:
                logger.critical(
                    f"[_create_puffs_from_emissions] Found nan equipment_name for comp_key={comp_key}, pos={pos}")
                continue

            if puff_dt is None or puff_dt <= 0:
                logger.error(
                    f"[_create_puffs_from_emissions] 💥 Invalid puff_dt ({puff_dt}) for site {site_name}, comp_key={comp_key} — skipping.")
                continue

            n_puffs = int(np.ceil(self.time.delta_t / puff_dt))
            if n_puffs == 0:
                logger.debug(
                    f"[_create_puffs_from_emissions] No puffs created - puff_dt ({puff_dt:.4f}s) > delta_t ({self.time.delta_t:.3f}s)")
                continue

            logger.info(f"[_create_puffs_from_emissions] 🔄 {comp_key} → {n_puffs} puffs (flux={flux} g/s)")

            for i in range(n_puffs):
                puff_t0 = current_time - i * puff_dt

                if abs(puff_t0 - round(puff_t0)) > 0.001:
                    logger.critical(
                        f"[DEBUG_FRACTIONAL_T0] ⚠️ FRACTIONAL t0 detected! current_time={current_time}, i={i}, puff_dt={puff_dt}")

                puff_id = f"{comp_key}__{int(round(current_time))}_{i}"
                if any(p["puff_id"] == puff_id for p in self.active_puffs.get(site_name, [])):
                    continue

                if self.time.time_resolution == "second":
                    q_kg = flux / 1000 * puff_dt
                else:
                    q_kg = flux / 1000 * puff_dt * 60

                puff = {
                    "x0": pos[0], "y0": pos[1], "z0": pos[2],
                    "q": q_kg, "q_kg": q_kg, "flux_g_s": flux,
                    # 🚀 Store wind as tensor-ready floats
                    "wind_speed": float(wind_speed),
                    "wind_direction": float(wind_direction),
                    "equipment_name": equip_name, "comp_key": comp_key,
                    "comp_index": comp_index,
                    "t0": puff_t0, "t0_sec": puff_t0, "puff_id": puff_id
                }

                # self.active_emission_indices[site_name][comp_key] = row.name
                self.active_emission_indices[site_name][comp_key] = emission_idx

                new_puffs.append(puff)

        self.active_puffs.setdefault(site_name, []).extend(new_puffs)

        if new_puffs:
            logger.critical(f"[_create_puffs_from_emissions] 🧪 Created {len(new_puffs)} puffs for {site_name}")
            logger.critical(f"[_create_puffs_from_emissions] Sample puff: {new_puffs[0]}")
        else:
            logger.critical(f"[_create_puffs_from_emissions] ❌ NO PUFFS CREATED for {site_name}")

    def _get_active_emissions(self, time_step):
        """
        Get emissions that are active at the current timestep.

        Args:
            time_step (int): Current time step in the simulation

        Returns:
            pd.DataFrame: DataFrame of active emissions
        """
        all_emissions = None

        # Try different approaches to get emissions data
        if hasattr(self, 'emissions_df'):
            all_emissions = self.emissions_df
        elif hasattr(self, 'gas_field') and hasattr(self.gas_field, 'emissions'):
            if hasattr(self.gas_field.emissions, 'emissions'):
                all_emissions = self.gas_field.emissions.emissions

        if all_emissions is None:
            logger.error("[ImagingSensor._get_active_emissions] Could not find emissions data")
            return None

        # Create a mask for active emissions at the current time step
        active_mask = (
                (all_emissions['start_time'] <= time_step) & (
                (all_emissions['end_time'] > time_step) |
                (all_emissions['end_time'] == np.inf) |
                (all_emissions['end_time'].isnull())
        )
        )
        active_emissions = all_emissions[active_mask]

        logger.info(
            f"[ImagingSensor._get_active_emissions] Found {len(active_emissions)}/{len(all_emissions)} active emissions at time {time_step}"
        )

        return active_emissions

    def is_point_in_view(self, point):
        """
        Determines whether a 3D point is within the horizontal FOV of the camera.

        Args:
            point (tuple): (x, y, z) coordinates of the target

        Returns:
            bool: True if the point is within the camera's horizontal FOV
        """
        cx, cy, _ = self.position
        px, py, _ = point

        dx = px - cx
        dy = py - cy

        if dx == 0 and dy == 0:
            return False  # point is at the camera location

        # Angle from camera to point
        angle_to_point_rad = np.arctan2(dy, dx)
        angle_to_point_deg = np.rad2deg(angle_to_point_rad) % 360

        # Normalize camera orientation to [0, 360)
        cam_angle = self.orientation_deg % 360

        # Calculate angular difference (shortest distance around circle)
        angle_diff = (angle_to_point_deg - cam_angle + 180) % 360 - 180

        # Check if within half-FOV
        return abs(angle_diff) <= self.fov_deg / 2





#  Second Version
# #!/usr/bin/env python
# # -*- coding: utf-8 -*-
#
# """
# imaging_sensor.py
#
# Enhanced imaging sensor implementation with comprehensive post-simulation analysis
# matching the point sensor's debugging and analysis capabilities.
#
# """
#
# import os
# import time
# import numpy as np
# import pandas as pd
# import logging
# from collections import defaultdict, deque
# from scipy import ndimage
# from skimage import measure, filters
# import torch
#
# from EmissionSimModules.methane_gas_dispersion import gaussian_puff_concentration_torch
# from DetectionModules.abstract_detection_method import DetectionMethod
# from DetectionModules.site_monitor_utils import Sensor
#
# logger = logging.getLogger(__name__)
#
#
# class ImagingSensor(DetectionMethod):
#     def __init__(self, time, parameters, gas_field, sitedict, dispatch_object,
#                  mc_num=None, program_name=None, tech_params=None,
#                  persistence_window_seconds=5):
#         """
#         Initialize the ImagingSensor detection method for continuous methane monitoring.
#
#         Args:
#             time: Time object controlling simulation time tracking
#             parameters: Dictionary of sensor-specific settings from JSON configuration
#             gas_field: GasField object containing emissions and meteorological info
#             sitedict: Dictionary of all Site objects (site_name -> site_object)
#             dispatch_object: Repair dispatcher (required) for triggering repairs
#             mc_num: Monte Carlo iteration number (optional)
#             program_name: Name of this LDAR program (required)
#         """
#         super().__init__(time=time)
#         self.time = time
#         self.parameters = parameters
#         self.gas_field = gas_field
#         self.sitedict = sitedict
#         self.site_met_data = gas_field.site_met_data
#
#         if tech_params is None:
#             raise ValueError("[ImagingSensor.__init__] ❌ Missing required argument: 'tech_params'")
#         self.tech_params = tech_params
#
#         logger.info(
#             f"[ImagingSensor.__init__] Initialized for {len(self.sitedict)} sites "
#             f"with site_met_data keys: {list(self.site_met_data.keys())}"
#         )
#
#         # === Validate imaging sensor setup ===
#         required_keys = [
#             "sensor_count",
#             "sensor_detection_threshold_ppb",
#             "spatial_resolution_m",  # Imaging-specific parameter
#             "ophrs",
#             "op_envelope",
#             "sensor_positions"
#         ]
#         for key in required_keys:
#             if key not in self.parameters:
#                 raise ValueError(f"[ImagingSensor.__init__] Missing required parameter: '{key}'")
#
#         # === Core imaging detection parameters ===
#         self.sensor_count = int(self.parameters["sensor_count"])
#         logger.warning(f"[__init__] 📷 Imaging sensor count: {self.sensor_count}")
#
#         # Imaging-specific detection parameters
#         self.detection_threshold_ppb = float(self.parameters["sensor_detection_threshold_ppb"])
#         self.spatial_resolution_m = float(self.parameters["spatial_resolution_m"])
#
#         logger.critical(
#             f"[__init__] 🔍 Detection threshold: {self.detection_threshold_ppb:.2f} ppb, "
#             f"Spatial Resolution: {self.spatial_resolution_m:.2f} m"
#         )
#
#         # === Define sensor operation window ===
#         self.operating_hours = {
#             "begin": int(self.parameters["ophrs"]["begin"]),
#             "end": int(self.parameters["ophrs"]["end"])
#         }
#         self.operating_envelope = self.parameters["op_envelope"]
#
#         # === Dispatcher for triggering repairs (required) ===
#         self.dispatch_object = dispatch_object
#         if self.dispatch_object is None:
#             logger.error("[ImagingSensor.__init__] ❌ 'dispatch_object' is None — cannot schedule repairs")
#             raise ValueError("[ImagingSensor.__init__] Missing required argument: 'dispatch_object'")
#
#         # === Deploy sensors across each site ===
#         self.sensor_locations_list = self._initialize_sensor_locations(self.sensor_count)
#         self.sensor_locations = {site_name: self.sensor_locations_list for site_name in self.sitedict}
#
#         # Monte Carlo and program tracking
#         self.mc_num = mc_num
#         self.program_name = program_name
#
#         if self.program_name is None:
#             raise ValueError("[ImagingSensor.__init__] ❌ Missing 'program_name' — must be passed explicitly")
#
#         # === Initialize state tracking specific to imaging sensors ===
#         self.spatial_signal_history = {site: [] for site in self.sitedict}
#         self.spatial_background_estimates = {}
#
#         # Imaging-specific signal processing parameters
#         self.signal_reconstruction_algorithm = parameters.get(
#             "signal_reconstruction_algorithm",
#             "spatial_interpolation"
#         )
#
#         # Persistence and detection tracking
#         self.persistence_window_seconds = persistence_window_seconds
#         self.temporal_coverage_tracker = {}
#
#         # Spatial grid configuration
#         self.spatial_grid = {}  # Will store spatial concentration grid per site
#
#         # Optimization for computational efficiency
#         torch.set_num_threads(4)
#
#         # Tracking detection episodes
#         self.sensor_episodes = {}
#         self.completed_episodes = []
#
#         # Episode persistence threshold
#         self.episode_threshold_timesteps = 2
#
#         logger.info(
#             f"[ImagingSensor.__init__] 🖼️ Initialized with "
#             f"spatial resolution: {self.spatial_resolution_m}m, "
#             f"reconstruction algorithm: {self.signal_reconstruction_algorithm}"
#         )
#
#     def _initialize_sensor_locations(self, sensor_count):
#         """
#         Initializes sensor locations for imaging sensors from the JSON configuration file.
#         Expects a list of (x, y, z) tuples or strings in the format "x, y, z".
#
#         Returns:
#             list: List of Sensor objects with imaging-specific attributes
#
#         Raises:
#             ValueError: If sensor positions are missing or improperly defined
#         """
#         sensor_objects = []
#
#         # === Log site dimensions for reference ===
#         site_data = list(self.sitedict.values())[0]  # Assumes uniform site layout
#
#         site_dims = site_data["site_dimensions"]
#         assert isinstance(site_dims, tuple) and len(site_dims) == 2, \
#             f"[ImagingSensor] site_dimensions must be (width, height) tuple, got: {site_dims}"
#
#         site_width, site_height = site_dims  # ✅ unpack tuple
#
#         logger.info(
#             f"[ImagingSensor._initialize_sensor_locations] Site dimensions: width={site_width}, height={site_height}")
#
#         # === Load sensor positions from JSON ===
#         positions = self.parameters.get("sensor_positions", [])
#         if not positions or len(positions) < sensor_count:
#             raise ValueError(
#                 f"[ImagingSensor._initialize_sensor_locations] JSON must contain at least {sensor_count} sensor positions"
#             )
#
#         # Validate critical imaging sensor parameters
#         required_imaging_params = [
#             "field_of_view_deg",  # Field of view for imaging sensor
#             "spatial_resolution_m"  # Spatial resolution of imaging
#         ]
#         for param in required_imaging_params:
#             if param not in self.parameters:
#                 raise ValueError(
#                     f"[ImagingSensor._initialize_sensor_locations] Missing required imaging parameter: {param}")
#
#         logger.info(
#             f"[ImagingSensor._initialize_sensor_locations] Loading {sensor_count} imaging sensor positions from JSON")
#
#         for i, pos in enumerate(positions[:sensor_count]):
#             try:
#                 if isinstance(pos, (list, tuple)):
#                     x, y = float(pos[0]), float(pos[1])
#                     z = float(pos[2])  # REMOVED default, must be explicitly provided
#                 elif isinstance(pos, str) and ',' in pos:
#                     parts = [float(p.strip()) for p in pos.split(',')]
#                     x, y = parts[0], parts[1]
#                     z = parts[2]  # REMOVED default, must be explicitly provided
#                 else:
#                     raise ValueError(f"Invalid format for position: {pos}")
#
#                 # Imaging-specific Sensor creation
#                 sensor = Sensor(
#                     name=f"ImageSensor_{i + 1}",
#                     x_coord=x,
#                     y_coord=y,
#                     z_coord=z,
#                     sensor_type="imaging",
#                     detection_threshold_ppb=self.detection_threshold_ppb,
#                     spatial_resolution_m=self.parameters["spatial_resolution_m"],
#                     field_of_view_deg=self.parameters["field_of_view_deg"],
#                     reconstruction_algorithm=self.parameters.get("reconstruction_algorithm")  # Optional, can be None
#                 )
#
#                 sensor.site = None  # Will be set during deployment
#                 sensor_objects.append(sensor)
#
#             except Exception as e:
#                 raise ValueError(f"[ImagingSensor._initialize_sensor_locations] Failed to parse sensor {i + 1}: {e}")
#
#         # Validate sensor positioning
#         if len(sensor_objects) != sensor_count:
#             raise ValueError(
#                 f"[ImagingSensor._initialize_sensor_locations] Expected {sensor_count} sensors, "
#                 f"but only {len(sensor_objects)} were created"
#             )
#
#         # Log sensor positions for debugging
#         pos_list = [(s.x_coord, s.y_coord, s.z_coord) for s in sensor_objects]
#         logger.info(
#             f"[ImagingSensor._initialize_sensor_locations] Sensor positions: {pos_list}"
#         )
#
#         return sensor_objects
#
#     def find_all_active_components_for_equipment(self, equipment_name, current_time_step):
#         """
#         Find ALL active, repairable components for an equipment in imaging sensor context
#         (not just detected ones)
#         """
#         all_components = []
#
#         for site_name, site_data in self.sitedict.items():
#             site_obj = site_data["parameters"]
#             site_df = site_obj.emissions_df
#
#             # Filter for this equipment's components that are:
#             # 1. From this equipment
#             # 2. Currently active (started but not ended)
#             # 3. Not already repaired
#             # 4. Repairable
#             equipment_emissions = site_df[
#                 (site_df["equipment_name"] == equipment_name) &
#                 (site_df["start_time"] <= current_time_step) &
#                 (site_df["end_time"] > current_time_step) &
#                 (site_df["repaired"] == False) &
#                 (site_df["reparable"] == True)
#                 ]
#
#             for idx, row in equipment_emissions.iterrows():
#                 all_components.append({
#                     'comp_key': row["comp_key"],
#                     'site_name': site_name,
#                     'emission_idx': idx,
#                     'row': row
#                 })
#
#         return all_components
#
#     def _create_puffs_from_emissions(self, site_name, site_obj, current_time):
#         """
#         Generate spatial puffs for all active emissions at a given site and timestep
#         using imaging sensor's spatial reconstruction approach.
#
#         Args:
#             site_name (str): Name of the site
#             site_obj (Site): Site object with emissions and component data
#             current_time (float): Current simulation time in native time units
#         """
#         logger.info(
#             f"[_create_puffs_from_emissions] 🏭 Imaging Sensor Site: {site_name} — t = {current_time:.2f} {self.time_unit}")
#
#         new_puffs = []
#         skip_reason = None
#
#         # Get emissions data
#         emissions_df = site_obj.emissions_df
#         if emissions_df.empty:
#             skip_reason = "no emissions data available"
#         else:
#             logger.debug(
#                 f"[_create_puffs_from_emissions] Found {len(emissions_df)} total emissions, checking for active at t={current_time}")
#
#         # Get meteorological data with safe indexing
#         if not skip_reason:
#             met_data = site_obj.site_met_data
#             met_data_len = len(met_data["wind_speed"])
#             time_idx = int(current_time) % met_data_len
#
#             logger.debug(
#                 f"[_create_puffs_from_emissions] Time indexing: current_time={current_time}, "
#                 f"time_idx={time_idx}, met_data_len={met_data_len}")
#
#             wind_speed = met_data["wind_speed"][time_idx]
#             wind_direction = met_data["wind_direction"][time_idx]
#
#             logger.debug(
#                 f"[_create_puffs_from_emissions] Met conditions: wind_speed={wind_speed:.2f} m/s, wind_direction={wind_direction:.1f}°")
#
#         # Check wind conditions
#         if not skip_reason and wind_speed <= 0:
#             skip_reason = f"wind speed is zero or negative ({wind_speed:.2f})"
#
#         # Get active emissions
#         if not skip_reason:
#             active_emissions = emissions_df[
#                 (emissions_df["start_time"] <= current_time) &
#                 (emissions_df["end_time"] > current_time) &
#                 (emissions_df["repaired"] == False)
#                 ]
#
#             if active_emissions.empty:
#                 skip_reason = f"no active emissions at t={current_time}"
#
#         # Get puff timing parameters
#         if not skip_reason:
#             puff_dt = self.site_puff_dt.get(site_name)
#             if puff_dt is None:
#                 skip_reason = f"missing puff_dt for site"
#
#         # Exit early if any condition failed
#         if skip_reason:
#             logger.warning(f"[_create_puffs_from_emissions] 🚫 Skipping puff creation for {site_name}: {skip_reason}")
#             return
#
#         # Create puffs for each active emission
#         logger.debug(f"[_create_puffs_from_emissions] Processing {len(active_emissions)} active emissions")
#
#         for _, row in active_emissions.iterrows():
#             comp_key = row["comp_key"]
#             flux = row["flux"]
#
#             if comp_key not in site_obj.comp_dict:
#                 logger.error(f"[_create_puffs_from_emissions] Missing component: {comp_key}")
#                 continue
#
#             pos = site_obj.comp_dict[comp_key]["position"]
#             equip_name = site_obj.comp_dict[comp_key]["equipment_name"]
#             comp_index = site_obj.comp_dict[comp_key]["parameters"].comp_index
#
#             # Check for invalid equipment names
#             if pd.isna(equip_name) or equip_name is None:
#                 logger.critical(
#                     f"[_create_puffs_from_emissions] Found nan equipment_name for comp_key={comp_key}, pos={pos}")
#                 continue
#
#             # Calculate number of puffs needed
#             n_puffs = int(np.ceil(self.time.delta_t / puff_dt))
#
#             if n_puffs == 0:
#                 logger.debug(
#                     f"[_create_puffs_from_emissions] No puffs created - puff_dt ({puff_dt:.4f}s) > delta_t ({self.time.delta_t:.3f}s)")
#                 continue
#
#             logger.info(f"[_create_puffs_from_emissions] 🔄 {comp_key} → {n_puffs} puffs (flux={flux} g/s)")
#
#             # Create individual puffs
#             for i in range(n_puffs):
#                 puff_t0 = current_time - i * puff_dt
#                 puff_id = f"{comp_key}__{int(round(current_time))}_{i}"
#
#                 # Skip if puff already exists
#                 if any(p["puff_id"] == puff_id for p in self.active_puffs.get(site_name, [])):
#                     continue
#
#                 # Calculate puff mass based on time resolution
#                 if self.time.time_resolution == "second":
#                     q_kg = flux / 1000 * puff_dt  # g/s → kg emitted over puff_dt seconds
#                 else:
#                     q_kg = flux / 1000 * puff_dt * 60  # g/s → kg emitted over puff_dt minutes
#
#                 puff = {
#                     "x0": pos[0], "y0": pos[1], "z0": pos[2],
#                     "q": q_kg, "q_kg": q_kg, "flux_g_s": flux,
#                     "wind_speed": wind_speed, "wind_direction": wind_direction,
#                     "equipment_name": equip_name, "comp_key": comp_key,
#                     "comp_index": comp_index,
#                     "t0": puff_t0, "t0_sec": puff_t0, "puff_id": puff_id,
#                     # Imaging-specific metadata (optional)
#                     "spatial_resolution": self.spatial_resolution_m
#                 }
#
#                 self.active_emission_indices[site_name][comp_key] = row.name
#                 new_puffs.append(puff)
#
#         # Single exit point
#         self.active_puffs.setdefault(site_name, []).extend(new_puffs)
#
#         # Diagnostic logging
#         if new_puffs:
#             logger.critical(
#                 f"[_create_puffs_from_emissions] 🧪 DIAGNOSTIC: Created {len(new_puffs)} puffs for {site_name}")
#             sample_puff = new_puffs[0]
#             logger.critical(f"[_create_puffs_from_emissions] 🧪 Sample puff: comp_key={sample_puff['comp_key']}, "
#                             f"flux={sample_puff['flux_g_s']}, q_kg={sample_puff['q_kg']:.6f}, "
#                             f"wind_speed={sample_puff['wind_speed']:.2f}")
#         else:
#             logger.critical(f"[_create_puffs_from_emissions] ❌ DIAGNOSTIC: NO PUFFS CREATED for {site_name}")
#             logger.critical(f"[_create_puffs_from_emissions] ❌ Skip reason was: {skip_reason}")
#
#         logger.info(f"[_create_puffs_from_emissions] ✅ Added {len(new_puffs)} puffs to site '{site_name}'")
#
#     def _expire_old_puffs(self, site_name, current_time, max_distance_m=250):
#         """
#         Marks puffs as expired if they exceed a travel distance threshold from origin.
#
#         Args:
#             site_name (str): Name of the site
#             current_time (float): Current time in native time units
#             max_distance_m (float): Maximum allowed puff travel distance (meters)
#         """
#         active = self.active_puffs.get(site_name, [])
#         if not active:
#             return
#
#         logger.debug(f"[_expire_old_puffs] Evaluating {len(active)} puffs for site '{site_name}'")
#
#         for puff in active:
#             t_elapsed = current_time - puff["t0"]
#             if abs(t_elapsed - round(t_elapsed)) > 0.001:  # Only log fractional ages
#                 logger.critical(
#                     f"[DEBUG_FRACTIONAL] puff_id={puff['puff_id']}, t0={puff['t0']}, current_time={current_time}, t_elapsed={t_elapsed}")
#
#             # Convert elapsed time to seconds for physics calculations
#             if self.time.time_resolution == "second":
#                 t_elapsed_s = t_elapsed
#             elif self.time.time_resolution == "minute":
#                 t_elapsed_s = t_elapsed * 60
#             else:  # hour
#                 t_elapsed_s = t_elapsed * 3600
#
#             logger.critical(f"[DEBUG_PUFF_AGE] t_elapsed = {t_elapsed} (type: {type(t_elapsed)})")
#             puff["puff_age_seconds"] = t_elapsed  # Store in native units
#
#             # Puff not released yet — do not expire or simulate
#             if t_elapsed < 0:
#                 puff["expired"] = False
#                 logger.debug(
#                     f"[_expire_old_puffs] Puff {puff['puff_id']} not yet released (age={t_elapsed:.2f} {self.time_unit}) — skipping expiration"
#                 )
#                 continue
#
#             # Calculate puff position and distance using seconds
#             wind_speed = puff["wind_speed"]
#             wind_dir_rad = np.deg2rad(puff["wind_direction"])
#
#             x_disp = puff["x0"] + wind_speed * t_elapsed_s * np.cos(wind_dir_rad)
#             y_disp = puff["y0"] + wind_speed * t_elapsed_s * np.sin(wind_dir_rad)
#             z_disp = puff["z0"]
#
#             dx, dy, dz = x_disp - puff["x0"], y_disp - puff["y0"], z_disp - puff["z0"]
#             distance = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
#
#             puff["puff_distance_m"] = distance
#             puff["expired"] = wind_speed == 0 or distance > max_distance_m
#
#             logger.debug(
#                 f"[_expire_old_puffs] Puff {puff['puff_id']} — age={t_elapsed:.2f} {self.time_unit}, "
#                 f"distance={distance:.2f} m, expired={puff['expired']}"
#             )
#
#         # Drop expired puffs
#         self.active_puffs[site_name] = [p for p in active if not p.get("expired", False)]
#
#     def _compute_sensor_equipment_signal_matrix(self, site_name, current_time):
#         """
#         Compute methane signal contributions per sensor–equipment pair at a site
#         using imaging sensor's spatial reconstruction approach.
#
#         Args:
#             site_name (str): Name of the site
#             current_time (float): Current simulation time in native time units
#
#         Returns:
#             dict: Nested dictionary {sensor_id: {equipment_name: total_c_ppb}}
#         """
#         sensor_eq_signal = defaultdict(lambda: defaultdict(float))
#         active_puffs = self.active_puffs.get(site_name, [])
#         sensors = self.sensor_locations.get(site_name, [])
#
#         if not active_puffs or not sensors:
#             logger.debug(
#                 f"[_compute_sensor_equipment_signal_matrix] No puffs ({len(active_puffs)}) or sensors ({len(sensors)}) for {site_name}")
#             return sensor_eq_signal
#
#         logger.debug(
#             f"[_compute_sensor_equipment_signal_matrix] Processing {len(active_puffs)} puffs for {len(sensors)} sensors at {site_name}")
#
#         # Convert active puffs to tensors
#         puff_tensor_dict = {}
#         for key in ["x0", "y0", "z0", "t0", "q", "wind_speed", "wind_direction"]:
#             puff_tensor_dict[key] = torch.tensor([puff[key] for puff in active_puffs], dtype=torch.float32)
#
#         equipment_list = [puff["equipment_name"] for puff in active_puffs]
#
#         # Filter puffs that are old enough for stable dispersion calculations
#         age = current_time - puff_tensor_dict["t0"]
#         min_age = 1  # Skip puffs younger than 1 timestep for numerical stability
#         valid_mask = (age >= min_age)
#
#         if valid_mask.sum().item() == 0:
#             logger.debug(
#                 f"[_compute_sensor_equipment_signal_matrix] No valid puffs (age >= {min_age} {self.time_unit}) at t={current_time:.0f}")
#             return sensor_eq_signal
#
#         # Apply filter to get mature puffs only
#         filtered_puff_dict = {k: v[valid_mask] for k, v in puff_tensor_dict.items()}
#         filtered_equipment = [equip for i, equip in enumerate(equipment_list) if valid_mask[i]]
#
#         # Check for invalid equipment names
#         for i, equip_name in enumerate(filtered_equipment):
#             if pd.isna(equip_name) or str(equip_name) == 'nan':
#                 logger.critical(f"[_compute_sensor_equipment_signal_matrix] Invalid equipment_name found: {equip_name}")
#
#         logger.debug(
#             f"[_compute_sensor_equipment_signal_matrix] {len(filtered_equipment)} mature puffs ready for dispersion calculations")
#
#         # Calculate concentrations for each sensor
#         for sensor_idx, sensor in enumerate(sensors):
#             sensor_id = f"S{sensor_idx + 1}"
#             sensor_tensor = {
#                 "x": torch.tensor(sensor.x_coord, dtype=torch.float32),
#                 "y": torch.tensor(sensor.y_coord, dtype=torch.float32),
#                 "z": torch.tensor(sensor.z_coord, dtype=torch.float32)
#             }
#
#             logger.debug(
#                 f"[_compute_sensor_equipment_signal_matrix] Processing {sensor_id} at t={current_time:.0f} {self.time_unit}, "
#                 f"wind_speed={filtered_puff_dict['wind_speed'][0].item():.2f} m/s"
#             )
#
#             # Calculate concentrations using dispersion model
#             c_ppb_tensor, meta_dict, dispersion_valid_mask = gaussian_puff_concentration_torch(
#                 filtered_puff_dict, sensor_tensor, current_time
#             )
#
#             if c_ppb_tensor.numel() == 0:
#                 logger.debug(f"[_compute_sensor_equipment_signal_matrix] No valid concentrations for {sensor_id}")
#                 continue
#
#             # Get equipment names for puffs that produced valid concentrations
#             final_equipment = [equip for i, equip in enumerate(filtered_equipment) if dispersion_valid_mask[i].item()]
#             c_ppb_values = c_ppb_tensor.numpy()
#
#             # Accumulate concentrations by equipment
#             for i, equipment_name in enumerate(final_equipment):
#                 sensor_eq_signal[sensor_id][equipment_name] += c_ppb_values[i]
#
#             # Record total signal for temporal coverage
#             total_signal = sum(sensor_eq_signal[sensor_id].values())
#             sensor_eq_signal[sensor_id]["_total_methane"] = total_signal
#
#             # Additional logging for imaging sensor (optional)
#             logger.debug(
#                 f"[_compute_sensor_equipment_signal_matrix] {sensor_id}: Spatial resolution = {self.spatial_resolution_m}m, "
#                 f"total_signal={total_signal:.4f} ppb from all sources"
#             )
#
#         logger.debug(f"[_compute_sensor_equipment_signal_matrix] ✅ Completed signal matrix for {site_name}")
#         return sensor_eq_signal
#
#     def save_sensor_equipment_signals(self, output_dir, timestep_min):
#         """
#         Save per-sensor methane readings to CSV for debugging in imaging sensor context.
#
#         Args:
#             output_dir (str): Path to folder where CSV will be saved
#             timestep_min (float): Current simulation time (used for file naming)
#         """
#
#         df = pd.DataFrame(self.sensor_equipment_signals)
#
#         if df.empty:
#             logger.warning("[save_sensor_equipment_signals] ⚠️ No sensor-equipment readings to save.")
#             return
#
#         os.makedirs(output_dir, exist_ok=True)
#
#         filename = f"imaging_sensor_equipment_signals_t{int(timestep_min)}.csv"
#         filepath = os.path.join(output_dir, filename)
#
#         df.to_csv(filepath, index=False)
#         logger.info(f"[save_sensor_equipment_signals] ✅ Saved imaging sensor-equipment readings to {filepath}")
#
#     def save_sensor_equipment_signals(self, output_dir, timestep_min):
#         """
#         Save per-sensor methane readings to CSV for debugging in imaging sensor context.
#
#         Args:
#             output_dir (str): Path to folder where CSV will be saved
#             timestep_min (float): Current simulation time (used for file naming)
#         """
#
#         df = pd.DataFrame(self.sensor_equipment_signals)
#
#         if df.empty:
#             logger.warning("[save_sensor_equipment_signals] ⚠️ No sensor-equipment readings to save.")
#             return
#
#         os.makedirs(output_dir, exist_ok=True)
#
#         filename = f"imaging_sensor_equipment_signals_t{int(timestep_min)}.csv"
#         filepath = os.path.join(output_dir, filename)
#
#         df.to_csv(filepath, index=False)
#         logger.info(f"[save_sensor_equipment_signals] ✅ Saved imaging sensor-equipment readings to {filepath}")
#
#     def compute_dmin_across_sites(self):
#         """
#         Compute the minimum horizontal (2D) distance between any imaging sensor
#         and any component across all sites.
#
#         Returns:
#             float: Minimum source-sensor distance (d_min) in meters
#         """
#         min_distance = float('inf')
#
#         for site_name, site_data in self.sitedict.items():
#             site_obj = site_data["parameters"]
#             components = site_obj.comp_dict.values()
#             sensors = self.sensor_locations.get(site_name, [])
#
#             for comp in components:
#                 comp_pos = comp.get("position")
#                 if comp_pos is None:
#                     continue
#                 cx, cy = comp_pos[:2]
#
#                 for sensor in sensors:
#                     dx = sensor.x_coord - cx
#                     dy = sensor.y_coord - cy
#                     dist = (dx ** 2 + dy ** 2) ** 0.5
#                     if dist < min_distance:
#                         min_distance = dist
#
#         logger.info(
#             f"[compute_dmin_across_sites] ✅ Minimum imaging sensor source-sensor distance: d_min = {min_distance:.2f} m")
#         return min_distance
#
#     def compute_dmin_per_site(self, site_obj, site_name):
#         """
#         Compute the minimum imaging sensor-to-component distance for a single site.
#
#         Args:
#             site_obj (Site): Site object containing comp_dict and metadata
#             site_name (str): Name of the site for logging
#
#         Returns:
#             float: Minimum source-sensor distance for the site in meters
#         """
#         min_distance = float("inf")
#         sensors = self.sensor_locations.get(site_name, [])
#         components = site_obj.comp_dict.values()
#
#         for comp in components:
#             comp_pos = comp.get("position")
#             if comp_pos is None:
#                 continue
#             cx, cy = comp_pos[:2]
#
#             for sensor in sensors:
#                 dx = sensor.x_coord - cx
#                 dy = sensor.y_coord - cy
#                 dist = (dx ** 2 + dy ** 2) ** 0.5
#                 if dist < min_distance:
#                     min_distance = dist
#
#         logger.info(f"[compute_dmin_per_site] 📷 Imaging Sensor Site '{site_name}' → d_min = {min_distance:.2f} m")
#         return min_distance
#
#     def _get_active_emissions(self, time_step):
#         """
#         Get emissions that are active at the current timestep for imaging sensor.
#
#         Args:
#             time_step (int): Current time step in the simulation
#
#         Returns:
#             pd.DataFrame: DataFrame of active emissions
#         """
#         all_emissions = None
#
#         # Try different approaches to get emissions data
#         if hasattr(self, 'emissions_df'):
#             all_emissions = self.emissions_df
#         elif hasattr(self, 'gas_field') and hasattr(self.gas_field, 'emissions'):
#             if hasattr(self.gas_field.emissions, 'emissions'):
#                 all_emissions = self.gas_field.emissions.emissions
#
#         if all_emissions is None:
#             logger.error("[ImagingSensor._get_active_emissions] Could not find emissions data")
#             return None
#
#         # Create a mask for active emissions at the current time step
#         active_mask = (all_emissions['start_time'] <= time_step) & (
#                 (all_emissions['end_time'] > time_step) |
#                 (all_emissions['end_time'] == np.inf) |
#                 (all_emissions['end_time'].isnull())
#         )
#         active_emissions = all_emissions[active_mask]
#
#         logger.info(
#             f"[ImagingSensor._get_active_emissions] Found {len(active_emissions)}/{len(all_emissions)} active emissions at time {time_step}")
#
#         return active_emissions
#
#     def _deploy_sensors(self):
#         """
#         Deploy imaging sensors to each site in the sitedict based on the configured sensor_locations_list.
#         Each sensor is cloned for every site and renamed using the site name and sensor index.
#
#         Raises:
#             ValueError: If sensor_locations_list is missing or empty.
#         """
#         if not hasattr(self, 'sensor_locations_list') or not self.sensor_locations_list:
#             raise ValueError("[ImagingSensor._deploy_sensors] sensor_locations_list is missing or empty")
#
#         logger.info("[ImagingSensor._deploy_sensors] 🚀 Deploying imaging sensors using preloaded configuration")
#
#         for site_name in self.sitedict:
#             sensor_clones = []
#
#             for i, sensor in enumerate(self.sensor_locations_list):
#                 cloned_sensor = Sensor(
#                     name=f"{site_name}_IS{i + 1}",  # IS for Imaging Sensor
#                     x_coord=sensor.x_coord,
#                     y_coord=sensor.y_coord,
#                     z_coord=sensor.z_coord,
#                     sensor_type="imaging",
#                     detection_threshold_ppb=self.detection_threshold_ppb,
#                     spatial_resolution_m=self.spatial_resolution_m  # Imaging-specific parameter
#                 )
#
#                 cloned_sensor.site = site_name
#                 sensor_clones.append(cloned_sensor)
#
#                 # 📊 Initialize rolling signal history per sensor
#                 self.signal_history.setdefault(site_name, {})[cloned_sensor.name] = []
#
#                 logger.debug(
#                     f"[ImagingSensor._deploy_sensors] ✅ Created imaging sensor '{cloned_sensor.name}' at ({cloned_sensor.x_coord:.2f}, "
#                     f"{cloned_sensor.y_coord:.2f}, {cloned_sensor.z_coord:.2f})"
#                 )
#
#             self.sensors[site_name] = sensor_clones
#             logger.info(
#                 f"[ImagingSensor._deploy_sensors] 📷 Deployed {len(sensor_clones)} imaging sensors to site '{site_name}'"
#             )
#
#     def _locate_probable_equipment(
#             self,
#             site_name,
#             site_obj,
#             rounded_time_min,
#             sensor_eq_signal,
#             site_signal_ppb,
#             background_ppb
#     ):
#         """
#         Locate probable equipment sources using imaging sensor's proximity and wind direction criteria.
#
#         Criteria:
#         1. Signal Contribution: Equipment must have contributed >0 ppb signal
#         2. Proximity: Equipment close to sensors (especially max signal sensor)
#         3. Wind Direction: Equipment upwind of sensors
#
#         Returns:
#             log_rows (list): CSV-formatted rows per equipment
#             detected_comp_keys (list): component keys to repair
#             equipment_sensor_coverage (dict): coverage data for temporal coverage
#         """
#         logger = logging.getLogger(__name__)
#         logger.info(
#             f"[ImagingProbableEquipment] Site '{site_name}' detected — attributing equipment using imaging sensor signal + proximity + wind criteria")
#
#         # =============================================================================
#         # STEP 0: FILTER BY SIGNAL CONTRIBUTION
#         # =============================================================================
#
#         # Only consider equipment that actually contributed signal
#         equipment_with_signal = set()
#         for sensor_id, eq_signals in sensor_eq_signal.items():
#             for equipment_name, signal_ppb in eq_signals.items():
#                 if equipment_name != "_total_methane" and signal_ppb > 0:
#                     equipment_with_signal.add(equipment_name)
#
#         logger.info(f"[ImagingProbableEquipment] Equipment with signal contributions: {equipment_with_signal}")
#
#         if not equipment_with_signal:
#             logger.warning(
#                 f"[ImagingProbableEquipment] No equipment contributed signal at {site_name} - no attribution possible")
#             return [], [], defaultdict(set)
#
#         # =============================================================================
#         # CONFIGURATION OPTIONS FOR IMAGING SENSOR
#         # =============================================================================
#
#         # Imaging-specific proximity and wind parameters
#         proximity_threshold_m = 50  # Close proximity
#         wind_sector_degrees = 30  # ±30° upwind sector
#         sensor_method = "max_signal"  # Use sensor with maximum signal
#         candidate_method = "all"  # Select all qualifying equipment
#
#         # =============================================================================
#         # Get current wind direction and sensor positions
#         # =============================================================================
#
#         wind_direction = self._get_current_wind_direction(site_name, rounded_time_min)
#         if wind_direction is None:
#             logger.warning(f"[ImagingProbableEquipment] No wind data for {site_name} at t={rounded_time_min}")
#             return [], [], defaultdict(set)
#
#         # Get sensor positions and select target sensors
#         target_sensors = self._select_target_sensors(
#             site_name, sensor_eq_signal, background_ppb, sensor_method
#         )
#
#         if not target_sensors:
#             logger.warning(f"[ImagingProbableEquipment] No target sensors found for {site_name}")
#             return [], [], defaultdict(set)
#
#         logger.info(
#             f"[ImagingProbableEquipment] Using {len(target_sensors)} target sensors: {list(target_sensors.keys())}")
#
#         # =============================================================================
#         # Get equipment positions (FILTERED BY SIGNAL)
#         # =============================================================================
#
#         equipment_positions = self._get_equipment_positions(site_name, site_obj)
#         if not equipment_positions:
#             logger.warning(f"[ImagingProbableEquipment] No equipment found for {site_name}")
#             return [], [], defaultdict(set)
#
#         # Filter equipment that contributed signal
#         equipment_positions = {
#             name: pos for name, pos in equipment_positions.items()
#             if name in equipment_with_signal
#         }
#
#         if not equipment_positions:
#             logger.warning(f"[ImagingProbableEquipment] No signal-contributing equipment found for {site_name}")
#             return [], [], defaultdict(set)
#
#         # =============================================================================
#         # Apply proximity and wind direction criteria
#         # =============================================================================
#
#         candidate_equipment = []
#
#         for equipment_name, equip_pos in equipment_positions.items():
#             equip_scores = []
#
#             # Check criteria against each target sensor
#             for sensor_id, sensor_pos in target_sensors.items():
#                 # Proximity check
#                 distance = self._calculate_distance(equip_pos, sensor_pos)
#                 proximity_ok = distance <= proximity_threshold_m
#
#                 # Wind direction check
#                 wind_ok = self._is_upwind(equip_pos, sensor_pos, wind_direction, wind_sector_degrees)
#
#                 # Combined criteria
#                 if proximity_ok and wind_ok:
#                     score = self._calculate_equipment_score(distance, wind_direction, equip_pos, sensor_pos)
#                     equip_scores.append({
#                         'sensor_id': sensor_id,
#                         'distance': distance,
#                         'score': score,
#                         'proximity_ok': proximity_ok,
#                         'wind_ok': wind_ok
#                     })
#
#             # If equipment passes criteria for any sensor, add as candidate
#             if equip_scores:
#                 best_score = max(equip_scores, key=lambda x: x['score'])
#                 candidate_equipment.append({
#                     'equipment_name': equipment_name,
#                     'position': equip_pos,
#                     'best_score': best_score['score'],
#                     'min_distance': min(s['distance'] for s in equip_scores),
#                     'sensor_matches': len(equip_scores),
#                     'details': equip_scores
#                 })
#
#         # Select final equipment
#         if candidate_method == "all":
#             selected_equipment = [c['equipment_name'] for c in candidate_equipment]
#         elif candidate_method == "closest":
#             selected_equipment = [min(candidate_equipment, key=lambda x: x['min_distance'])[
#                                       'equipment_name']] if candidate_equipment else []
#         elif candidate_method == "top3":
#             sorted_candidates = sorted(candidate_equipment, key=lambda x: x['best_score'], reverse=True)
#             selected_equipment = [c['equipment_name'] for c in sorted_candidates[:3]]
#
#         logger.info(f"[ImagingProbableEquipment] Selected equipment: {selected_equipment}")
#
#         # =============================================================================
#         # Build output data structures
#         # =============================================================================
#
#         log_rows = []
#         equipment_sensor_coverage = defaultdict(set)
#         detected_comp_keys = []
#
#         # Create log entries for ALL equipment in site
#         all_site_equipment = set(self._get_equipment_positions(site_name, site_obj).keys())
#
#         for equipment_name in all_site_equipment:
#             is_selected = equipment_name in selected_equipment
#             contributed_signal = equipment_name in equipment_with_signal
#
#             # Find candidate info if available
#             candidate_info = next((c for c in candidate_equipment if c['equipment_name'] == equipment_name), None)
#
#             if candidate_info:
#                 min_distance = candidate_info['min_distance']
#                 sensor_matches = candidate_info['sensor_matches']
#                 best_score = candidate_info['best_score']
#             else:
#                 min_distance = float('inf')
#                 sensor_matches = 0
#                 best_score = 0.0
#
#             # Calculate total signal contribution for this equipment
#             total_signal_contribution = 0.0
#             for sensor_id, eq_signals in sensor_eq_signal.items():
#                 total_signal_contribution += eq_signals.get(equipment_name, 0.0)
#
#             log_rows.append({
#                 "site": site_name,
#                 "time_min": rounded_time_min,
#                 "equipment": equipment_name,
#                 "selected": int(is_selected),
#                 "contributed_signal": int(contributed_signal),
#                 # "total_signal_contribution_ppb": round(total_signal_contribution, 4),
#                 "total_signal_contribution_ppb": total_signal_contribution,  # No rounding, no fallback
#                 "proximity_threshold_m": proximity_threshold_m,
#                 "wind_sector_degrees": wind_sector_degrees,
#                 "sensor_method": sensor_method,
#                 "candidate_method": candidate_method,
#                 "min_distance_m": min_distance if min_distance != float('inf') else None,
#                 "sensor_matches": sensor_matches,
#                 "combined_score": best_score,
#                 "wind_direction": wind_direction,
#                 "sensor_fraction": sensor_matches / len(target_sensors) if target_sensors else 0.0,
#                 "sensor_id": "ALL_SENSORS",
#                 "signal_ppb": total_signal_contribution,
#                 "site_signal_ppb": site_signal_ppb,
#                 "z_score": None
#             })
#
#             # Add to coverage data if selected
#             if is_selected:
#                 for sensor_id in target_sensors:
#                     equipment_sensor_coverage[equipment_name].add(sensor_id)
#
#         # Map selected equipment to component keys
#         for equipment_name in selected_equipment:
#             comp_keys = self._get_component_keys_for_equipment(site_obj, equipment_name, rounded_time_min)
#             detected_comp_keys.extend(comp_keys)
#
#         logger.info(f"[ImagingProbableEquipment] Final component keys: {detected_comp_keys}")
#         logger.info(
#             f"[ImagingProbableEquipment] Signal filter eliminated {len(all_site_equipment) - len(equipment_with_signal)} non-contributing equipment")
#
#         return log_rows, detected_comp_keys, equipment_sensor_coverage
#
#     def _locate_probable_equipment_adaptive(
#             self,
#             site_name,
#             site_obj,
#             rounded_time_min,
#             sensor_eq_signal,
#             site_signal_ppb,
#             background_ppb,
#             persistent_sensors,
#             temporal_coverage
#     ):
#         """
#         PHASE 3: Adaptive attribution for imaging sensor using site-specific parameters.
#         """
#         logger.info(
#             f"[PHASE3_IMAGING] Adaptive attribution: {len(persistent_sensors)} persistent sensors, coverage={temporal_coverage:.3f}")
#
#         # 1. Proximity bounds from actual sensor-equipment distances
#         min_proximity = self.compute_dmin_per_site(site_obj, site_name)
#
#         # Maximum proximity = furthest sensor-equipment distance at this site
#         max_distance = 0
#         sensors = self.sensor_locations.get(site_name, [])
#         for comp in site_obj.comp_dict.values():
#             comp_pos = comp.get("position")
#             if comp_pos is None:
#                 continue
#             cx, cy = comp_pos[:2]
#
#             for sensor in sensors:
#                 distance = ((sensor.x_coord - cx) ** 2 + (sensor.y_coord - cy) ** 2) ** 0.5
#                 if distance > max_distance:
#                     max_distance = distance
#
#         max_proximity = max_distance
#
#         # 2. Wind sector bounds from site geometry
#         site_dims = self.sitedict[site_name]["site_dimensions"]
#         site_width, site_height = site_dims
#
#         # Minimum wind sector = narrowest angle needed to cover site width from furthest sensor
#         min_wind_sector = np.degrees(np.arctan(min(site_width, site_height) / max_distance))
#
#         # Maximum wind sector = widest angle needed to cover full site from closest sensor
#         max_wind_sector = np.degrees(np.arctan(max(site_width, site_height) / min_proximity))
#
#         # Linear scaling based on temporal coverage
#         proximity_threshold_m = min_proximity + (temporal_coverage * (max_proximity - min_proximity))
#         wind_sector_degrees = min_wind_sector + (temporal_coverage * (max_wind_sector - min_wind_sector))
#
#         logger.critical(
#             f"[PHASE3_IMAGING] Site: {site_width}×{site_height}m, distances: {min_proximity:.1f}-{max_proximity:.1f}m")
#         logger.critical(
#             f"[PHASE3_IMAGING] Calculated parameters: proximity={proximity_threshold_m:.1f}m, wind_sector={wind_sector_degrees:.1f}°")
#
#         # Identify equipment with signal contributions
#         equipment_with_signal = set()
#         for sensor_id, eq_signals in sensor_eq_signal.items():
#             for equipment_name, signal_ppb in eq_signals.items():
#                 if equipment_name != "_total_methane" and signal_ppb > 0:
#                     equipment_with_signal.add(equipment_name)
#
#         if not equipment_with_signal:
#             logger.warning(f"[PHASE3_IMAGING] No equipment contributed signal at {site_name}")
#             return [], [], defaultdict(set)
#
#         # Get wind direction
#         wind_direction = self._get_current_wind_direction(site_name, rounded_time_min)
#         if wind_direction is None:
#             logger.warning(f"[PHASE3_IMAGING] No wind data for {site_name}")
#             return [], [], defaultdict(set)
#
#         # Use only persistent sensors for attribution
#         target_sensors = {}
#         for sensor_id in persistent_sensors:
#             sensor_pos = self._get_sensor_position(site_name, sensor_id)
#             if sensor_pos:
#                 target_sensors[sensor_id] = sensor_pos
#
#         # Get equipment positions
#         equipment_positions = self._get_equipment_positions(site_name, site_obj)
#         equipment_positions = {
#             name: pos for name, pos in equipment_positions.items()
#             if name in equipment_with_signal
#         }
#
#         # Apply proximity and wind criteria with CALCULATED parameters
#         candidate_equipment = []
#         for equipment_name, equip_pos in equipment_positions.items():
#             for sensor_id, sensor_pos in target_sensors.items():
#                 distance = self._calculate_distance(equip_pos, sensor_pos)
#                 proximity_ok = distance <= proximity_threshold_m
#                 wind_ok = self._is_upwind(equip_pos, sensor_pos, wind_direction, wind_sector_degrees)
#
#                 if proximity_ok and wind_ok:
#                     candidate_equipment.append(equipment_name)
#                     break
#
#         selected_equipment = list(set(candidate_equipment))
#         logger.critical(f"[PHASE3_IMAGING] Selected with calculated parameters: {selected_equipment}")
#
#         # Map to component keys
#         detected_comp_keys = []
#         for equipment_name in selected_equipment:
#             comp_keys = self._get_component_keys_for_equipment(site_obj, equipment_name, rounded_time_min)
#             detected_comp_keys.extend(comp_keys)
#
#         # Build return data
#         equipment_sensor_coverage = defaultdict(set)
#         for equipment_name in selected_equipment:
#             for sensor_id in target_sensors:
#                 equipment_sensor_coverage[equipment_name].add(sensor_id)
#
#         return [], detected_comp_keys, equipment_sensor_coverage
#
#     def _get_current_wind_direction(self, site_name, current_time):
#         """
#         Get wind direction for site at current timestep using imaging sensor context.
#
#         Args:
#             site_name (str): Name of the site
#             current_time (float): Current simulation time
#
#         Returns:
#             float or None: Wind direction at the current timestep, or None if unavailable
#         """
#         try:
#             site_met_data = self.site_met_data.get(site_name, {})
#             wind_dir_data = site_met_data.get("wind_direction", [])
#
#             if not wind_dir_data:
#                 return None
#
#             # Use cyclic indexing for wind data
#             time_idx = int(current_time) % len(wind_dir_data)
#             return wind_dir_data[time_idx]
#
#         except Exception as e:
#             logger.error(f"[ImagingSensor._get_current_wind_direction] Error getting wind data: {e}")
#             return None
#
#     def _select_target_sensors(self, site_name, sensor_eq_signal, background_ppb, method):
#         """
#         Select which imaging sensors to use for attribution based on method.
#
#         Args:
#             site_name (str): Name of the site
#             sensor_eq_signal (dict): Sensor-equipment signal matrix
#             background_ppb (float): Background concentration threshold
#             method (str): Method for sensor selection
#
#         Returns:
#             dict: Selected target sensors with their positions
#         """
#         target_sensors = {}
#
#         if method == "max_signal":
#             # Find sensor with maximum total signal
#             sensor_totals = {sid: sum(vals.values()) for sid, vals in sensor_eq_signal.items()}
#             if sensor_totals:
#                 max_sensor_id = max(sensor_totals, key=sensor_totals.get)
#                 sensor_pos = self._get_sensor_position(site_name, max_sensor_id)
#                 if sensor_pos:
#                     target_sensors[max_sensor_id] = sensor_pos
#
#         elif method == "all_above_bg":
#             # Use all sensors with signal above background
#             for sid, eq_sigs in sensor_eq_signal.items():
#                 total_signal = sum(eq_sigs.values())
#                 if total_signal > background_ppb:
#                     sensor_pos = self._get_sensor_position(site_name, sid)
#                     if sensor_pos:
#                         target_sensors[sid] = sensor_pos
#
#         elif method == "all_sensors":
#             # Use all sensors regardless of signal level
#             for sid in sensor_eq_signal.keys():
#                 sensor_pos = self._get_sensor_position(site_name, sid)
#                 if sensor_pos:
#                     target_sensors[sid] = sensor_pos
#
#         return target_sensors
#
#     def _get_sensor_position(self, site_name, sensor_id):
#         """
#         Get position of specific imaging sensor.
#
#         Args:
#             site_name (str): Name of the site
#             sensor_id (str): Sensor identifier (e.g., 'IS1')
#
#         Returns:
#             tuple or None: (x, y, z) coordinates of the sensor, or None if not found
#         """
#         try:
#             sensors = self.sensor_locations.get(site_name, [])
#             # Convert 'IS1' to index 0 (IS for Imaging Sensor)
#             sensor_idx = int(sensor_id.replace('IS', '')) - 1
#
#             if 0 <= sensor_idx < len(sensors):
#                 sensor = sensors[sensor_idx]
#                 return (sensor.x_coord, sensor.y_coord, sensor.z_coord)
#             return None
#
#         except Exception as e:
#             logger.error(f"[ImagingSensor._get_sensor_position] Error getting imaging sensor position: {e}")
#             return None
#
#     def _get_equipment_positions(self, site_name, site_obj):
#         """
#         Get positions of all equipment at the site for imaging sensor.
#
#         Args:
#             site_name (str): Name of the site
#             site_obj (Site): Site object containing equipment information
#
#         Returns:
#             dict: Dictionary of equipment names and their positions
#         """
#         equipment_positions = {}
#
#         try:
#             for comp_key, comp_data in site_obj.comp_dict.items():
#                 equipment_name = comp_data.get("equipment_name")
#                 position = comp_data.get("position")
#
#                 if equipment_name and position:
#                     equipment_positions[equipment_name] = position
#
#         except Exception as e:
#             logger.error(f"[ImagingSensor._get_equipment_positions] Error getting equipment positions: {e}")
#
#         return equipment_positions
#
#     def _calculate_distance(self, pos1, pos2):
#         """
#         Calculate 2D distance between two positions for imaging sensor.
#
#         Args:
#             pos1 (tuple): First position coordinates (x1, y1, ...)
#             pos2 (tuple): Second position coordinates (x2, y2, ...)
#
#         Returns:
#             float: 2D Euclidean distance between the two positions
#         """
#         dx = pos1[0] - pos2[0]
#         dy = pos1[1] - pos2[1]
#         return (dx ** 2 + dy ** 2) ** 0.5
#
#     def _is_upwind(self, equipment_pos, sensor_pos, wind_direction, sector_degrees):
#         """
#         Check if equipment is upwind of sensor within a specified sector for imaging sensor.
#
#         Args:
#             equipment_pos (tuple): Position of the equipment
#             sensor_pos (tuple): Position of the sensor
#             wind_direction (float): Current wind direction in degrees
#             sector_degrees (float): Width of the upwind sector
#
#         Returns:
#             bool: True if equipment is upwind of sensor, False otherwise
#         """
#         # Calculate angle from equipment to sensor
#         dx = sensor_pos[0] - equipment_pos[0]
#         dy = sensor_pos[1] - equipment_pos[1]
#
#         equipment_to_sensor_angle = (np.degrees(np.arctan2(dy, dx)) + 360) % 360
#
#         # Check if wind direction aligns with equipment-to-sensor direction
#         angle_diff = abs(equipment_to_sensor_angle - wind_direction)
#         angle_diff = min(angle_diff, 360 - angle_diff)  # Handle wrap-around
#
#         return angle_diff <= sector_degrees
#
#     def _calculate_equipment_score(self, distance, wind_direction, equipment_pos, sensor_pos):
#         """
#         Calculate combined score for equipment for imaging sensor (higher = better candidate).
#
#         Args:
#             distance (float): Distance between equipment and sensor
#             wind_direction (float): Current wind direction in degrees
#             equipment_pos (tuple): Position of the equipment
#             sensor_pos (tuple): Position of the sensor
#
#         Returns:
#             float: Combined score indicating equipment's likelihood of being the source
#         """
#         # Proximity score (closer = higher score)
#         proximity_score = 1000 / (distance + 1)  # Avoid division by zero
#
#         # Wind alignment score (better alignment = higher score)
#         dx = sensor_pos[0] - equipment_pos[0]
#         dy = sensor_pos[1] - equipment_pos[1]
#         equipment_to_sensor_angle = (np.degrees(np.arctan2(dy, dx)) + 360) % 360
#
#         angle_diff = abs(equipment_to_sensor_angle - wind_direction)
#         angle_diff = min(angle_diff, 360 - angle_diff)
#
#         wind_score = 90 - angle_diff  # Perfect alignment = 90, perpendicular = 0
#
#         # Combined score
#         return proximity_score + wind_score
#
#     def _get_component_keys_for_equipment(self, site_obj, equipment_name, current_time):
#         """
#         Get active component keys for specific equipment in imaging sensor context.
#
#         Args:
#             site_obj (Site): Site object containing component and emissions data
#             equipment_name (str): Name of the equipment
#             current_time (float): Current simulation time
#
#         Returns:
#             list: List of active component keys for the specified equipment
#         """
#         comp_keys = []
#
#         for comp_key, comp_data in site_obj.comp_dict.items():
#             if comp_data.get("equipment_name") == equipment_name:
#                 # Check if component has active emission
#                 active_emission = site_obj.emissions_df[
#                     (site_obj.emissions_df["comp_key"] == comp_key) &
#                     (site_obj.emissions_df["start_time"] <= current_time) &
#                     (site_obj.emissions_df["end_time"] > current_time) &
#                     (site_obj.emissions_df["repaired"] == False)
#                     ]
#
#                 if not active_emission.empty:
#                     comp_keys.append(comp_key)
#
#         return comp_keys
#
#     def write_equipment_coverage_csv(self, current_time_min, coverage_records):
#         """
#         Save per-sensor equipment coverage at the current timestep to a CSV file for imaging sensor.
#         Only writes the file if coverage_records is not empty.
#
#         Args:
#             current_time_min (float): Current simulation time in minutes
#             coverage_records (list): List of equipment coverage records
#         """
#         if not coverage_records:
#             logger.warning(f"[write_equipment_coverage_csv] ⛔ No equipment coverage at t={current_time_min}")
#             return
#
#         logger.info(
#             f"[write_equipment_coverage_csv] Saving imaging sensor equipment coverage for program_name={self.program_name}, MC={self.mc_num}, timestep={current_time_min}"
#         )
#
#         df = pd.DataFrame(coverage_records)
#         output_dir = os.path.join(
#             "PostSimulationDebugAndAnalysis",
#             "equipment_coverage_summary",
#             self.program_name,
#             f"MC_{self.mc_num}"
#         )
#         os.makedirs(output_dir, exist_ok=True)
#
#         filename = f"imaging_sensor_equipment_level_temporal_coverage_t{int(current_time_min)}.csv"
#         filepath = os.path.join(output_dir, filename)
#         df.to_csv(filepath, index=False)
#
#         logger.info(
#             f"[write_equipment_coverage_csv] ✅ Saved imaging sensor coverage summary with {len(df)} rows → {filepath}")
#
#     def _deploy_sensors_at_site(self, site_name):
#         """
#         Deploy imaging sensors at a specific site using configuration or algorithmic placement.
#
#         Args:
#             site_name (str): Name of the site to deploy sensors at
#         """
#         # Initialize the sensor list for this site
#         self.sensors[site_name] = []
#
#         # Determine number of sensors to place
#         sensor_count = self.num_sensors_per_site
#         if sensor_count == 0:
#             logger.warning(f"[ImagingSensor._deploy_sensors_at_site] No sensors to position for site {site_name}")
#             return
#
#         # Create sensor objects using the initialize function
#         sensor_objects = self._initialize_sensor_locations(sensor_count)
#
#         # Rename sensors to include site name for clarity
#         for i, sensor in enumerate(sensor_objects):
#             sensor.name = f"{site_name}_IS{i + 1}"  # IS for Imaging Sensor
#
#             sensor.site = site_name
#
#         # Assign to this site
#         self.sensors[site_name] = sensor_objects
#
#         logger.info(
#             f"[ImagingSensor._deploy_sensors_at_site] Deployed {len(sensor_objects)} imaging sensors at site {site_name}")
#
#     def reset_signal_processing(self):
#         """
#         Reset signal processing state to initial values for imaging sensor.
#         Clears all dynamic signal processing data structures.
#         """
#         logger.info("[reset_signal_processing] Resetting imaging sensor background estimates and signal processors")
#         self.active_puffs = {site: [] for site in self.sitedict}
#         self.active_emission_indices = {site: {} for site in self.sitedict}
#
#         self.puff_history = {}
#         self.background_estimate = {}
#         self.signal_smoother = {}
#
#     def _export_puff_snapshot(self, df_debug, site_name, current_time_min, rounded_time_min):
#         """
#         Saves the current snapshot of all active puffs at a site to CSV for imaging sensor.
#
#         Args:
#             df_debug (pd.DataFrame): DataFrame containing puff debug information
#             site_name (str): Name of the site
#             current_time_min (float): Current simulation time in minutes
#             rounded_time_min (float): Rounded current simulation time in minutes
#         """
#         logger.debug(
#             f"[export_puff_snapshot] Writing imaging sensor puff snapshot for site={site_name} at t={current_time_min} min")
#
#         df_debug["snapshot_time_min"] = current_time_min + 1
#         df_debug["puff_age_sec"] = df_debug.get("puff_age_seconds", np.nan)
#         df_debug["site"] = site_name
#         df_debug.drop(columns=["puff_age_seconds"], inplace=True, errors="ignore")
#         df_debug["puff_start_time"] = df_debug.get("t0", np.nan)
#         df_debug.sort_values(by="puff_start_time", inplace=True)
#
#         debug_dir = f"PostSimulationDebugAndAnalysis/debug_puffs/{self.program_name}/MC_{self.mc_num}"
#         os.makedirs(debug_dir, exist_ok=True)
#
#         file_path = f"{debug_dir}/imaging_sensor_debug_puffs_t{rounded_time_min + 1}_{site_name}.csv"
#
#         df_debug.to_csv(file_path, index=False)
#
#         logger.info(f"[export_puff_snapshot] 🖼️ Exported {len(df_debug)} imaging sensor puffs to: {file_path}")
#
#     def _export_site_temporal_coverage(self, site_name, current_time_min, sensor_totals, background_ppb):
#         """
#         PHASE 1: Export site-level temporal coverage for imaging sensor with proper sensor activation counting.
#         - Count how many sensors had total signal > background
#         - Track these counts globally for temporal coverage calculation
#
#         Args:
#             site_name (str): Name of the site
#             current_time_min (float): Current simulation time in minutes
#             sensor_totals (dict): Dictionary of sensor total signals
#             background_ppb (float): Background concentration threshold
#         """
#         logger.debug(f"[PHASE1_COVERAGE_IMAGING] Processing site: {site_name} at t={current_time_min}")
#
#         # Count sensors above background
#         sensor_ids_above_bg = [sid for sid, val in sensor_totals.items() if val > background_ppb]
#         num_above_bg = len(sensor_ids_above_bg)
#
#         logger.critical(
#             f"[DEBUG_ACTIVATION_IMAGING] t={current_time_min}, site={site_name}, num_above_bg={num_above_bg}, before_update={dict(self.sensor_activation_counts)}")
#
#         # Track sensor activation counts globally
#         self.sensor_activation_counts[num_above_bg] += 1
#
#         logger.critical(f"[DEBUG_ACTIVATION_IMAGING] after_update={dict(self.sensor_activation_counts)}")
#
#         logger.debug(
#             f"[PHASE1_COVERAGE_IMAGING] t={current_time_min}: {num_above_bg} sensors above background, running total: {dict(self.sensor_activation_counts)}")
#
#         # Skip further processing if no sensors above background
#         if num_above_bg == 0:
#             logger.debug(
#                 f"[PHASE1_COVERAGE_IMAGING] No sensors above background at t={current_time_min} for {site_name}")
#             return
#
#         total_sensors = self.simulation_total_sensors
#         fraction = round(num_above_bg / total_sensors, 4) if total_sensors > 0 else 0.0
#
#         record = {
#             "timestep_min": int(current_time_min),
#             "site_name": site_name,
#             "sensors_above_background": num_above_bg,
#             "total_sensors": total_sensors,
#             "fraction": fraction,
#             "sensor_ids_above_background": ",".join(sensor_ids_above_bg),
#             "sensor_ids_total": ",".join(sensor_totals.keys())
#         }
#
#         # Export per-timestep file
#         output_dir = os.path.join(
#             "PostSimulationDebugAndAnalysis",
#             "site_temporal_coverage",
#             self.program_name,
#             f"MC_{self.mc_num}"
#         )
#         os.makedirs(output_dir, exist_ok=True)
#
#         out_path = os.path.join(output_dir, f"imaging_sensor_site_level_temporal_coverage_t{int(current_time_min)}.csv")
#         pd.DataFrame([record]).to_csv(out_path, index=False)
#
#         logger.debug(f"[PHASE1_COVERAGE_IMAGING] ✅ Saved to {out_path}")
#
#     def _export_detection_log(self, detection_log, current_time_min):
#         """
#         Saves site-level detection diagnostics at a timestep to CSV for imaging sensor.
#         Each row represents one equipment at a site with aggregate sensor data.
#
#         Args:
#             detection_log (list): List of detection log entries
#             current_time_min (float): Current simulation time in minutes
#         """
#         logger.debug(
#             f"[export_detection_log] Saving imaging sensor site-level detection log at t={current_time_min} min")
#
#         if not detection_log:
#             logger.warning(f"[export_detection_log] No detections to log at t={current_time_min}")
#             return
#
#         log_dir = os.path.join(
#             "PostSimulationDebugAndAnalysis",
#             "equipment_detection_diagnostics",
#             f"{self.program_name}_threshold_{int(self.detection_threshold_ppb)}ppb",
#             f"MC_{self.mc_num}"
#         )
#         os.makedirs(log_dir, exist_ok=True)
#
#         out_path = os.path.join(log_dir, f"imaging_sensor_detection_log_t{int(current_time_min + 1)}.csv")
#
#         df = pd.DataFrame(detection_log)
#         if "sensor_fraction" in df.columns:
#             df["sensor_fraction"] = df["sensor_fraction"].round(3)
#         else:
#             logger.warning(
#                 f"[export_detection_log] ⚠️ 'sensor_fraction' column not found in detection_log at t={current_time_min}")
#
#         df.to_csv(out_path, index=False)
#
#         logger.info(f"[export_detection_log] 🖼️ Imaging sensor site-level detection log exported: {out_path}")
#
#         for row in detection_log:
#             debug_msg = f"[export_detection_log] Site={row.get('site_name')}, Equipment={row.get('equipment_name')}, "
#
#             if "sensors_above_background" in row and "sensor_count" in row:
#                 debug_msg += f"Sensors={row['sensors_above_background']} / {row['sensor_count']}, "
#
#             if "total_signal_ppb" in row:
#                 debug_msg += f"Signal={row['total_signal_ppb']:.2f}, "
#
#             if "net_enhancement_ppb" in row:
#                 debug_msg += f"Enhancement={row['net_enhancement_ppb']:.2f}, "
#
#             debug_msg += f"→ Detected={row.get('detected')}"
#
#             logger.debug(debug_msg)
#
#     def _export_site_detection_summary(self, detected_sites, current_time_min):
#         """
#         Saves a summary CSV listing which sites had detections at the given timestep for imaging sensor.
#
#         Args:
#             detected_sites (list): List of sites detected at current timestep
#             current_time_min (float): Current simulation time in minutes
#         """
#         logger.debug(
#             f"[ImagingSensor._export_site_detection_summary] Logging site detections at t={current_time_min} sec"
#         )
#
#         if not detected_sites:
#             logger.info(
#                 f"[ImagingSensor._export_site_detection_summary] Skipping CSV at t={current_time_min} — no site detections"
#             )
#             return  # ⛔ Skip empty export
#
#         output_dir = os.path.join(
#             "PostSimulationDebugAndAnalysis",
#             "site_detection_summary",
#             f"{self.program_name}_threshold_{int(self.detection_threshold_ppb)}ppb",
#             f"MC_{self.mc_num}"
#         )
#         os.makedirs(output_dir, exist_ok=True)
#
#         df = pd.DataFrame({
#             "timestep_sec": [current_time_min] * len(detected_sites),
#             "site_name": detected_sites
#         })
#
#         out_path = os.path.join(output_dir, f"imaging_sensor_site_detection_t{int(current_time_min)}.csv")
#         df.to_csv(out_path, index=False)
#
#         logger.info(
#             f"[ImagingSensor._export_site_detection_summary] 🖼️ Saved imaging sensor site detection summary to {out_path}")
#
#     def save_site_detection_summary(self, total_timesteps):
#         """
#         Summarize how often each site was detected across all timesteps for imaging sensor.
#         Output is a CSV with one row per site showing its temporal coverage.
#
#         Args:
#             total_timesteps (int): Total number of timesteps in the simulation
#         """
#         logger.info(
#             "[ImagingSensor.save_site_detection_summary] 🖼️ Computing imaging sensor site-level temporal coverage summary")
#
#         site_counts = defaultdict(int)
#
#         # Count how many times each site was detected
#         for timestep, site_list in self.site_detection_tracker.items():
#             for site in site_list:
#                 site_counts[site] += 1
#
#         rows = []
#         for site, count in site_counts.items():
#             fraction = count / total_timesteps
#             rows.append({
#                 "site_name": site,
#                 "detection_count": count,
#                 "total_timesteps": total_timesteps,
#                 "temporal_coverage": round(fraction, 4)
#             })
#
#         if not rows:
#             logger.warning("[ImagingSensor.save_site_detection_summary] ⚠️ No site detections were recorded")
#             return
#
#         output_dir = os.path.join(
#             "PostSimulationDebugAndAnalysis",
#             "site_temporal_coverage",
#             self.program_name,
#             f"MC_{self.mc_num}"
#         )
#         os.makedirs(output_dir, exist_ok=True)
#
#         out_path = os.path.join(output_dir, "imaging_sensor_site_detection_summary.csv")
#         pd.DataFrame(rows).to_csv(out_path, index=False)
#
#         logger.info(
#             f"[ImagingSensor.save_site_detection_summary] ✅ Imaging sensor site detection summary saved to: {out_path}")
#
#     def save_equipment_sensor_positions(self):
#         """
#         Export equipment and sensor positions to CSV for spatial analysis and plotting
#         using imaging sensor spatial context.
#         Creates a comprehensive mapping of all equipment and sensor locations within each site.
#         """
#         logger.info(
#             f"[save_equipment_sensor_positions] Exporting imaging sensor spatial layout for program '{self.program_name}', MC {self.mc_num}"
#         )
#
#         position_records = []
#
#         for site_name, site_data in self.sitedict.items():
#             site_obj = site_data["parameters"]
#
#             # Validate and unpack site dimensions (no fallback)
#             site_dims = site_data["site_dimensions"]
#             assert isinstance(site_dims, tuple) and len(site_dims) == 2, \
#                 f"[save_equipment_sensor_positions] site_dimensions must be a (width, height) tuple, got: {site_dims}"
#             site_width, site_height = site_dims
#
#             # Export equipment positions
#             if hasattr(site_obj, 'comp_dict') and site_obj.comp_dict:
#                 for comp_key, comp_data in site_obj.comp_dict.items():
#                     position = comp_data.get("position", [0, 0, 0])
#                     equipment_name = comp_data.get("equipment_name", "unknown")
#                     comp_type = comp_data.get("type", "unknown")
#
#                     position_records.append({
#                         "site_name": site_name,
#                         "site_width": site_width,
#                         "site_height": site_height,
#                         "object_type": "equipment",
#                         "object_name": equipment_name,
#                         "component_key": comp_key,
#                         "component_type": comp_type,
#                         "x_coord": position[0],
#                         "y_coord": position[1],
#                         "z_coord": position[2],
#                         "sensor_id": None,
#                         "detection_threshold_ppb": None
#                     })
#
#             # Export sensor positions
#             sensors = self.sensor_locations.get(site_name, [])
#             for sensor_idx, sensor in enumerate(sensors):
#                 sensor_id = f"IS{sensor_idx + 1}"  # IS for Imaging Sensor
#
#                 position_records.append({
#                     "site_name": site_name,
#                     "site_width": site_width,
#                     "site_height": site_height,
#                     "object_type": "sensor",
#                     "object_name": f"{site_name}_{sensor_id}",
#                     "component_key": None,
#                     "component_type": "imaging_sensor",
#                     "x_coord": sensor.x_coord,
#                     "y_coord": sensor.y_coord,
#                     "z_coord": sensor.z_coord,
#                     "sensor_id": sensor_id,
#                     "detection_threshold_ppb": self.detection_threshold_ppb
#                 })
#
#             # Create output directory with MC number in the folder name
#             output_dir = os.path.join(
#                 "PostSimulationDebugAndAnalysis",
#                 "spatial_layout",
#                 f"{self.program_name}_MC_{self.mc_num}"
#             )
#             os.makedirs(output_dir, exist_ok=True)
#
#             # Save to CSV with unique filename
#             df = pd.DataFrame(position_records)
#             filename = f"imaging_sensor_equipment_positions_MC_{self.mc_num}.csv"
#             filepath = os.path.join(output_dir, filename)
#             df.to_csv(filepath, index=False)
#
#             logger.info(
#                 f"[save_equipment_sensor_positions] ✅ Saved {len(position_records)} imaging sensor position records to {filepath}")
#
#             # Log summary statistics
#             equipment_names = df[df["object_type"] == "equipment"]["object_name"].unique()
#             equipment_count = len(equipment_names)
#             sensor_count = len(df[df["object_type"] == "sensor"])
#             logger.info(
#                 f"[save_equipment_sensor_positions] Imaging Sensor Summary: {equipment_count} equipment, {sensor_count} sensors across {len(self.sitedict)} sites"
#             )
#
#     def save_sensor_contributions(self, current_time_min):
#         """
#         For each imaging sensor at each site, estimate methane concentration from each active puff.
#         Save debug CSVs with detailed puff-to-sensor contributions for inspection.
#         """
#         logger.warning(f"[save_sensor_contributions] Received current_time_sec={current_time_min:.2f} (unit: ?)")
#         start = time.perf_counter()
#         tf_times = []
#
#         logger.debug(f"[save_sensor_contributions] ▶ Start timing for t={current_time_min}")
#
#         output_dir = os.path.join(
#             "PostSimulationDebugAndAnalysis",
#             "debug_sensor_contributions",
#             self.program_name,
#             f"MC_{self.mc_num}"
#         )
#
#         os.makedirs(output_dir, exist_ok=True)
#
#         for site_name, site_data in self.sitedict.items():
#             active_puffs = self.active_puffs.get(site_name, [])
#             if not active_puffs:
#                 logger.warning(
#                     f"[save_sensor_contributions] ⛔ No active puffs for site={site_name} at t={current_time_min}")
#                 continue
#
#             sensors = self.sensor_locations.get(site_name, [])
#             logger.info(f"[save_sensor_contributions] ➕ Found {len(sensors)} imaging sensors for site={site_name}")
#
#             for sensor_idx, sensor_xyz in enumerate(sensors):
#                 logger.debug(
#                     f"[save_sensor_contributions] Imaging Sensor index={sensor_idx} at position="
#                     f"({sensor_xyz.x_coord:.2f}, {sensor_xyz.y_coord:.2f}, {sensor_xyz.z_coord:.2f}) for site={site_name}"
#                 )
#
#                 sensor_dict = {
#                     "x": sensor_xyz.x_coord,
#                     "y": sensor_xyz.y_coord,
#                     "z": sensor_xyz.z_coord
#                 }
#
#                 rows = []
#
#                 # === Step 1: Convert all puffs to tensors for this site ===
#                 puff_tensor_dict = {
#                     key: torch.tensor([puff[key] for puff in active_puffs], dtype=torch.float32)
#                     for key in ["x0", "y0", "z0", "t0", "q", "wind_speed", "wind_direction"]
#                 }
#
#                 # === Step 2: Prepare sensor tensor (position) ===
#                 sensor_tf = {
#                     "x": torch.tensor(sensor_dict["x"], dtype=torch.float32),
#                     "y": torch.tensor(sensor_dict["y"], dtype=torch.float32),
#                     "z": torch.tensor(sensor_dict["z"], dtype=torch.float32)
#                 }
#
#                 logger.debug(
#                     f"[save_sensor_contributions] Computing concentrations for {len(active_puffs)} puffs "
#                     f"→ Imaging Sensor=({sensor_tf['x']:.2f}, {sensor_tf['y']:.2f}, {sensor_tf['z']:.2f})"
#                 )
#
#                 # === Step 3: Run dispersion with rotation internally handled ===
#                 start_tf = time.perf_counter()
#
#                 c_ppb_tensor, meta_dict, valid_mask = gaussian_puff_concentration_torch(
#                     puff_tensor_dict, sensor_tf, current_time_min
#                 )
#
#                 end_tf = time.perf_counter()
#
#                 # Guard clause: skip sensor export if no valid puffs remain
#                 if c_ppb_tensor.numel() == 0:
#                     logger.warning(
#                         f"[save_sensor_contributions] ⚠️ No valid puffs returned from dispersion at t={current_time_min:.2f} for imaging sensor={sensor_idx} at site={site_name}"
#                     )
#                     continue
#
#                 logger.debug(
#                     f"[save_sensor_contributions] ⏱ Dispersion + rotation took {end_tf - start_tf:.4f} sec "
#                     f"→ Max c_ppb = {c_ppb_tensor.max().item():.2f}, Mean = {c_ppb_tensor.mean().item():.2f}"
#                 )
#
#                 end_tf = time.perf_counter()
#
#                 tf_duration = end_tf - start_tf
#                 tf_times.append(tf_duration)
#
#                 logger.debug(f"[save_sensor_contributions] ⏱ PyTorch concentration batch = {tf_duration:.4f} sec")
#
#                 # === Step 3: Back to numpy for logging/export ===
#                 c_ppb_vals = c_ppb_tensor.numpy()
#
#                 # === Step 4: Merge back into CSV-friendly row format ===
#                 valid_puffs = [p for i, p in enumerate(active_puffs) if valid_mask[i].item()]
#                 for i, puff in enumerate(valid_puffs):
#                     c_ppb = c_ppb_vals[i]
#
#                     dx = sensor_dict["x"] - puff["x0"]
#                     dy = sensor_dict["y"] - puff["y0"]
#                     angle_to_sensor = (np.degrees(np.arctan2(dy, dx)) + 360) % 360
#
#                     if dx >= 0 and dy >= 0:
#                         sensor_quadrant = 1  # NE
#                     elif dx >= 0 and dy < 0:
#                         sensor_quadrant = 2  # SE
#                     elif dx < 0 and dy < 0:
#                         sensor_quadrant = 3  # SW
#                     else:
#                         sensor_quadrant = 4  # NW
#
#                     wind_direction = puff.get("wind_direction", 0)
#                     alignment = (angle_to_sensor - wind_direction + 360) % 360
#                     wind_sector_alignment = min(alignment, 360 - alignment)
#
#                     row = {
#                         "timestep_sec": current_time_min + 1,
#                         "sensor_id": f"IS{sensor_idx + 1}",  # IS for Imaging Sensor
#                         "site": site_name,
#                         "puff_id": puff.get("puff_id"),
#                         "comp_key": puff.get("comp_key"),
#                         "q_kg": puff.get("q_kg"),
#                         "flux_g_s": puff.get("flux_g_s"),
#                         "sensor_x": sensor_dict["x"],
#                         "sensor_y": sensor_dict["y"],
#                         "sensor_z": sensor_dict["z"],
#                         "source_x": puff.get("x0"),
#                         "source_y": puff.get("y0"),
#                         "source_z": puff.get("z0"),
#                         "c_ppb": c_ppb,
#                         "sensor_quadrant": sensor_quadrant,
#                         "wind_sector_alignment": wind_sector_alignment,
#
#                         "distance_m": meta_dict["distance_3d_m"][i].item(),
#                         "x_rot": meta_dict["x_rot"][i].item(),
#                         "y_rot": meta_dict["y_rot"][i].item(),
#                         "dz": meta_dict["dz"][i].item(),
#                         "sigma_y": meta_dict["sigma_y"][i].item(),
#                         "sigma_z": meta_dict["sigma_z"][i].item(),
#                         "wind_speed": meta_dict["wind_speed"][i].item(),
#                         "t_elapsed_hr": meta_dict["t_elapsed_hr"][i].item(),
#                         "puff_age_sec": current_time_min + 1 - puff.get("t0", 0),
#                         "puff_start_time_sec": puff.get("t0_sec") + 1 if puff.get("t0_sec") is not None else None,
#                         "wind_direction": wind_direction,
#                         "episode_duration": self.sensor_episodes.get(site_name, {}).get(f"IS{sensor_idx + 1}", {}).get(
#                             'duration', 0)
#                     }
#
#                     rows.append(row)
#
#                 if rows:
#                     site_folder = os.path.join(output_dir, site_name)
#                     os.makedirs(site_folder, exist_ok=True)
#                     file_path = os.path.join(site_folder,
#                                              f"imaging_sensor_{sensor_idx + 1}_t{int(current_time_min)}.csv")
#
#                     logger.info(
#                         f"[save_sensor_contributions] 📁 Writing CSV file for imaging sensor={sensor_idx} at: {file_path}")
#                     pd.DataFrame(rows).to_csv(file_path, index=False)
#                     logger.info(f"[save_sensor_contributions] ✅ Saved {len(rows)} rows to {file_path}")
#
#                 end = time.perf_counter()
#                 logger.info(f"[save_sensor_contributions] ⏱ Total time = {end - start:.4f} seconds")
#
#     def detect_emissions(self, current_time, repair=None):
#         """
#         Main detection routine executed each timestep for Imaging Sensor.
#         - Builds puffs from active emissions
#         - Tracks puff aging and expiration
#         - Computes site-level concentration using sensor-equipment signal matrix
#         - Applies detection based on site signal enhancement over background
#         - Logs and returns detection results
#
#         Args:
#             current_time (float): Current simulation time in native time units
#             repair (object, optional): Repair dispatcher object
#         """
#         # Imaging sensor-specific initial logging
#         logger.critical(
#             f"[IMAGING_SENSOR_DETECT] detect_emissions() called at t={current_time}, repair={repair is not None}")
#         logger.critical(f"[TIMESTEP_COUNT_DEBUG] t={current_time}, rounded={int(round(current_time))}")
#
#         logger.info(
#             f"[detect_emissions] Running imaging sensor site-level detection at t={current_time:.2f} {self.time.time_unit}")
#         start = time.perf_counter()
#
#         # Initialize all return variables at the start to avoid scope issues
#         detected_sites = []
#         detected_components = {}
#         detected_equipment = {}
#
#         # ========================================================================================
#         # STEP 1: Initialize simulation parameters on first timestep
#         # ========================================================================================
#         if int(current_time) == 0:
#             self.site_puff_dt = {}
#             # Use the background_min_history we set in __init__ for consistency
#             self.site_signal_history = {site_name: deque(maxlen=self.background_min_history) for site_name in
#                                         self.sitedict}
#
#             logger.info(
#                 f"[detect_emissions] Initialized imaging sensor site signal history with maxlen={self.background_min_history} for {self.time.time_resolution} resolution")
#
#         # Compute puff timing parameters for each site
#         for site_name, site_data in self.sitedict.items():
#             site_obj = site_data["parameters"]
#
#             dmin = self.compute_dmin_per_site(site_obj, site_name)
#             wind_array = np.array(self.site_met_data[site_name]["wind_speed"])
#
#             # Research-based criteria from Jia et al. (2023)
#             cms_dt = self.time.delta_t  # Our simulation timestep resolution
#
#             # Geometric constraint (using 90th percentile for robustness)
#             u_90 = np.percentile(wind_array, 90)
#             geometric_dt = dmin / (2 * u_90)
#             logger.critical(
#                 f"[DEBUG_GEOMETRIC_IMAGING] dmin={dmin}, u_90={u_90}, geometric_dt = {dmin}/(2*{u_90}) = {geometric_dt}")
#
#             puff_dt = min(cms_dt, geometric_dt)
#
#             self.site_puff_dt[site_name] = puff_dt
#             logger.info(
#                 f"[detect_emissions] 🖼️ Imaging Sensor Site={site_name} → dmin={dmin:.2f} m, u_90={u_90:.2f} m/s → puff_dt={puff_dt:.4f} {self.time.time_unit}")
#
#         # ========================================================================================
#         # STEP 2: Prepare detection variables and loop initialization
#         # ========================================================================================
#         rounded_time = int(round(current_time))
#         self.active_emission_indices = {site: {} for site in self.sitedict}
#
#         # ========================================================================================
#         # STEP 3: Puff generation, aging, and management for each site
#         # ========================================================================================
#         for site_name, site_data in self.sitedict.items():
#             site_obj = site_data["parameters"]
#             self._create_puffs_from_emissions(site_name, site_obj, current_time)
#             logger.warning(
#                 f"[puff_debug_imaging] At t={current_time}, site={site_name}, #puffs created: {len(self.active_puffs[site_name])}")
#
#             self._expire_old_puffs(site_name, current_time)
#
#             df_debug = pd.DataFrame(self.active_puffs[site_name])
#             if "expired" not in df_debug.columns:
#                 df_debug["expired"] = False
#             df_debug["status"] = df_debug["expired"].apply(lambda x: "expired" if x else "active")
#
#             # Store puff data in memory instead of writing immediately
#             if not hasattr(self, '_puff_snapshots'):
#                 self._puff_snapshots = []
#             self._puff_snapshots.append({
#                 'timestep': rounded_time,
#                 'site': site_name,
#                 'data': df_debug.to_dict('records')
#             })
#
#             self.active_puffs[site_name] = [
#                 puff for puff in self.active_puffs[site_name]
#                 if not puff.get("expired", False)
#             ]
#
#         # ========================================================================================
#         # STEP 4: Compute sensor contributions for dispersion modeling
#         # ========================================================================================
#         self.save_sensor_contributions(current_time)
#
#         # ========================================================================================
#         # STEP 5: Site-level detection loop - process each site for detection
#         # ========================================================================================
#         detection_log = []
#         for site_name, site_data in self.sitedict.items():
#             site_obj = site_data["parameters"]
#             sensor_eq_signal = self._compute_sensor_equipment_signal_matrix(site_name, current_time)
#
#             sensor_totals = {
#                 sid: sum(vals.values())
#                 for sid, vals in sensor_eq_signal.items()
#             }
#             logger.critical(
#                 f"[IMAGING_SENSOR_STEP_4] t={current_time}, Site={site_name}, sensor_totals={sensor_totals}")
#             logger.critical(
#                 f"[IMAGING_SENSOR_CHECK] t={current_time:.1f}, Site={site_name}, sensor_totals={sensor_totals}")
#
#             if not sensor_totals:
#                 logger.warning(
#                     f"[detect_emissions] ⛔ No sensor signals for imaging sensor site '{site_name}' at t={current_time:.2f} — skipping detection")
#                 background_ppb = 0.0
#                 continue
#
#             # ========================================================================================
#             # STEP 6: Calculate site-level signal and background baseline
#             # ========================================================================================
#             site_max_signal = max(sensor_totals.values())  # For signal comparison (sensitive)
#             site_avg_signal = np.mean(list(sensor_totals.values()))  # For background (representative)
#
#             # Build background history using AVERAGE values (not max)
#             self.site_signal_history[site_name].append(site_avg_signal)
#
#             # Calculate background using time-resolution-aware history requirement
#             history_len = len(self.site_signal_history[site_name])
#             background_ppb = np.mean(
#                 self.site_signal_history[site_name]) if history_len >= self.background_min_history else 0.0
#
#             logger.critical(f"[IMAGING_BACKGROUND_DEBUG] Site={site_name}, History_len={history_len}, "
#                             f"Min_required={self.background_min_history}, Background={background_ppb:.2f}")
#             print(f"IMAGING DEBUG: t={current_time:.0f}, site={site_name}")
#             print(f"  sensor_totals={sensor_totals}")
#             print(f"  site_max_signal={site_max_signal:.2f}")
#             print(f"  site_avg_signal={site_avg_signal:.2f}")
#             print(f"  background_ppb={background_ppb:.2f}")
#             print(f"  temporal_coverage ={site_max_signal > background_ppb}")
#
#             # Call temporal coverage export
#             logger.critical(f"[DEBUG_CALLING_IMAGING] About to call _export_site_temporal_coverage for {site_name}")
#             self._export_site_temporal_coverage(site_name, rounded_time, sensor_totals, background_ppb)
#             logger.critical(f"[DEBUG_CALLING_IMAGING] Finished _export_site_temporal_coverage")
#
#             # Skip DETECTION logic if background is not ready, but continue with coverage tracking
#             if background_ppb == 0.0:
#                 logger.warning(
#                     f"[coverage_check_imaging] 🚫 Skipping DETECTION at t={rounded_time} — background is 0, but coverage was tracked")
#                 continue  # Skip to next site
#
#             # ========================================================================================
#             # STEP 7: Build temporal coverage data (site and equipment level)
#             # ========================================================================================
#             temporal_coverage = site_max_signal > background_ppb
#
#             # Count how many sensors were above background
#             sensor_ids_above_bg = [
#                 sid for sid, eq_signals in sensor_eq_signal.items()
#                 if eq_signals.get("_total_methane", 0) > background_ppb
#             ]
#             num_above_bg = len(sensor_ids_above_bg)
#
#             # Always record coverage data for complete temporal analysis
#             self._site_coverage_records.append({
#                 "timestep": int(current_time) + 1,  # Make it 1-based indexing
#                 "site_name": site_name,
#                 "site_max_signal_ppb": round(site_max_signal, 3),
#                 "site_avg_signal_ppb": round(site_avg_signal, 3),
#                 "background_ppb": round(background_ppb, 3),
#                 "temporal_coverage": temporal_coverage,
#                 "sensors_detecting_above_background": num_above_bg,
#                 "sensors_deployed": self.sensor_count,
#                 "network_total_sensors": self.simulation_total_sensors
#             })
#
#             # Build equipment coverage data
#             equipment_sensor_coverage = defaultdict(set)
#
#             if site_max_signal > background_ppb:
#                 for sid, eq_sigs in sensor_eq_signal.items():
#                     for equip_name, contrib_ppb in eq_sigs.items():
#                         if equip_name != "_total_methane" and contrib_ppb > 0:
#                             equipment_sensor_coverage[equip_name].add(sid)
#
#             coverage_records = []
#             for equip_name, sensors_set in equipment_sensor_coverage.items():
#                 if not isinstance(sensors_set, set):
#                     raise TypeError(
#                         f"[detect_emissions_imaging] ❌ sensors_set for equipment '{equip_name}' is not a set")
#
#                 fraction = len(sensors_set) / self.simulation_total_sensors
#
#                 coverage_records.append({
#                     "timestep": rounded_time,
#                     "site_name": site_name,
#                     "equipment_name": equip_name,
#                     "sensors_above_background": len(sensors_set),
#                     "total_sensors": len(self.sensor_locations[site_name]),
#                     "simulation_total_sensors": self.simulation_total_sensors,
#                     "fraction": round(fraction, 4),
#                     "sensor_ids_above_background": ",".join(sorted(sensors_set)),
#                     "sensor_ids_total": ",".join(sorted(sensor_eq_signal.keys())),
#                 })
#
#             # Store coverage data in memory
#             if not hasattr(self, '_coverage_records'):
#                 self._coverage_records = []
#             self._coverage_records.extend(coverage_records)
#
#             # ========================================================================================
#             # STEP 8: PHASE 2 - Per-Sensor Episode-based Detection
#             # ========================================================================================
#
#             # Initialize per-site sensor episode tracking if not exists
#             if site_name not in self.sensor_episodes:
#                 self.sensor_episodes[site_name] = {}
#
#             # Calculate enhancement per sensor and check detection threshold
#             detecting_sensors = {}
#             for sensor_id, eq_signals in sensor_eq_signal.items():
#                 total_signal = eq_signals.get("_total_methane", 0.0)
#                 enhancement = max(0.0, total_signal - background_ppb)
#
#                 if enhancement >= self.detection_threshold_ppb:
#                     detecting_sensors[sensor_id] = enhancement
#
#             logger.critical(
#                 f"[PHASE2_IMAGING] t={current_time}, Site={site_name}: {len(detecting_sensors)} sensors detecting")
#
#             # Track episodes for detecting sensors
#             for sensor_id, enhancement in detecting_sensors.items():
#                 if sensor_id not in self.sensor_episodes[site_name]:
#                     # Start new episode
#                     self.sensor_episodes[site_name][sensor_id] = {
#                         'start_timestep': current_time,
#                         'duration': 1,
#                         'max_enhancement': enhancement
#                     }
#                     logger.info(f"[PHASE2_IMAGING] Started new episode for {sensor_id} at t={current_time}")
#                 else:
#                     # Continue episode
#                     episode = self.sensor_episodes[site_name][sensor_id]
#                     episode['duration'] += 1
#                     episode['max_enhancement'] = max(episode['max_enhancement'], enhancement)
#                     logger.debug(f"[PHASE2_IMAGING] Continued episode for {sensor_id}, duration={episode['duration']}")
#
#             # End episodes for sensors no longer detecting
#             sensors_to_remove = []
#             for sensor_id in self.sensor_episodes[site_name]:
#                 if sensor_id not in detecting_sensors:
#                     # Complete this episode
#                     episode = self.sensor_episodes[site_name][sensor_id]
#                     self.completed_episodes.append({
#                         'site': site_name,
#                         'sensor_id': sensor_id,
#                         'start_timestep': episode['start_timestep'],
#                         'end_timestep': current_time - 1,
#                         'duration': episode['duration'],
#                         'max_enhancement': episode['max_enhancement'],
#                         'triggered_detection': episode['duration'] >= self.episode_threshold_timesteps
#                     })
#                     sensors_to_remove.append(sensor_id)
#                     logger.debug(f"[PHASE2_IMAGING] Ended episode for {sensor_id}: duration={episode['duration']}")
#
#             # Remove ended episodes
#             for sensor_id in sensors_to_remove:
#                 del self.sensor_episodes[site_name][sensor_id]
#
#             # Find persistent sensors
#             persistent_sensors = []
#             for sensor_id, episode in self.sensor_episodes[site_name].items():
#                 if episode['duration'] >= self.episode_threshold_timesteps:
#                     persistent_sensors.append(sensor_id)
#
#             # Site detection decision: at least 1 persistent sensor
#             detected = len(persistent_sensors) >= 1
#
#             logger.critical(
#                 f"[PHASE2_IMAGING] Final decision: {site_name} detected={detected}, persistent_sensors={persistent_sensors}")
#
#             # ========================================================================================
#             # STEP 9: Equipment attribution and repair scheduling (only if site detected)
#             # ========================================================================================
#             if detected:
#                 detected_sites.append(site_name)
#                 logger.critical(
#                     f"[IMAGING_STEP_3] t={current_time}, Site={site_name} DETECTED - signal={site_max_signal:.2f}, background={background_ppb:.2f}, enhancement={enhancement:.2f}")
#
#                 # Compute temporal coverage
#                 total_timesteps = sum(self.sensor_activation_counts.values())
#                 timesteps_with_coverage = sum(v for k, v in self.sensor_activation_counts.items() if k > 0)
#                 deployment_fraction = self.deployed_sensors / self.simulation_total_sensors if self.simulation_total_sensors > 0 else 0.0
#                 temporal_coverage = (
#                                             timesteps_with_coverage / total_timesteps) * deployment_fraction if total_timesteps > 0 else 0.0
#
#                 logger.critical(f"[PHASE3_IMAGING] t={current_time}, temporal_coverage={temporal_coverage:.3f}")
#
#                 # Filter out already repaired equipment BEFORE attribution
#                 for sensor_id in list(sensor_eq_signal.keys()):
#                     sensor_eq_signal[sensor_id] = {
#                         equip: sig for equip, sig in sensor_eq_signal[sensor_id].items()
#                         if site_obj.emissions_df.loc[
#                             site_obj.emissions_df["equipment_name"] == equip, "repaired"
#                         ].eq(False).any()
#                     }
#
#                 log_rows, detected_comp_keys, equipment_sensor_coverage = self._locate_probable_equipment_adaptive(
#                     site_name=site_name,
#                     site_obj=site_obj,
#                     rounded_time_min=rounded_time,
#                     sensor_eq_signal=sensor_eq_signal,
#                     site_signal_ppb=site_max_signal,
#                     background_ppb=background_ppb,
#                     persistent_sensors=persistent_sensors,
#                     temporal_coverage=temporal_coverage
#                 )
#
#                 # Mark attribution history
#                 for comp_key in detected_comp_keys:
#                     self.attribution_history[comp_key].append(True)
#
#                 site_obj = self.sitedict[site_name]["parameters"]
#                 for comp_key in site_obj.comp_dict:
#                     if comp_key not in detected_comp_keys:
#                         self.attribution_history[comp_key].append(False)
#
#                 # Track attribution persistence at the equipment level
#                 for equipment_name in equipment_sensor_coverage:
#                     self.equipment_attribution_history[equipment_name].append(True)
#                     logger.critical(f"[IMAGING_STEP_2] t={current_time}, Equipment={equipment_name} - DETECTED NOW")
#
#                     if equipment_name not in self.equipment_persistent_timestep:
#                         self.equipment_persistent_timestep[equipment_name] = rounded_time
#                         logger.critical(
#                             f"[NO_PERSISTENCE_IMAGING] Equipment '{equipment_name}' recorded for detection at t={rounded_time}")
#
#                 all_equipment_names = {
#                     comp["equipment_name"]
#                     for comp in site_obj.comp_dict.values()
#                 }
#
#                 for equipment_name in all_equipment_names:
#                     if equipment_name not in equipment_sensor_coverage:
#                         self.equipment_attribution_history[equipment_name].append(False)
#
#                 # Filter out already repaired components
#                 site_em_df = self.sitedict[site_name]["parameters"].emissions_df
#                 detected_comp_keys = [
#                     c for c in detected_comp_keys
#                     if site_em_df.loc[site_em_df["comp_key"] == c, "repaired"].eq(False).any()
#                 ]
#
#                 if detected_comp_keys:
#                     detected_components[site_name] = detected_comp_keys
#
#                     logger.critical(
#                         f"[IMAGING_STEP_7] About to call repair for {detected_comp_keys} - BYPASSING PERSISTENCE!")
#                     logger.critical(
#                         f"[IMAGING_STEP_1] t={current_time}, detected_comp_keys={detected_comp_keys} - NO PERSISTENCE CHECK YET")
#                     logger.info(
#                         f"[detect_emissions] 🖼️ Imaging Sensor Site '{site_name}' will undergo attribution and repair evaluation")
#                     assert repair is not None, "[FATAL] Repair method is None"
#                     assert hasattr(repair, "queue_repair"), "[FATAL] Repair method missing 'queue_repair'"
#
#                 detection_log.extend(log_rows)
#
#         # ========================================================================================
#         # STEP 10: Export detection logs and results
#         # ========================================================================================
#         # Export logs if detections occurred
#         if detection_log:
#             self._export_detection_log(detection_log, current_time)
#
#         self._export_site_detection_summary(detected_sites, current_time)
#
#         # Build detected_equipment from detected_components
#         detected_equipment = {
#             site: [
#                 self.sitedict[site]["parameters"].comp_dict[c]["equipment_name"]
#                 for c in comps
#                 if c in self.sitedict[site]["parameters"].comp_dict
#             ]
#             for site, comps in detected_components.items()
#         }
#
#         # ========================================================================================
#         # STEP 11: Batch data writing at simulation end
#         # ========================================================================================
#         # Write coverage data if this is the last timestep
#         final_timestep = self.time.n_timesteps - 1 if hasattr(self, 'time') else 299
#         if current_time >= final_timestep:
#             if hasattr(self, '_coverage_records') and self._coverage_records:
#                 output_dir = os.path.join(
#                     "PostSimulationDebugAndAnalysis",
#                     "equipment_coverage_summary",
#                     self.program_name,
#                     f"MC_{self.mc_num}"
#                 )
#                 os.makedirs(output_dir, exist_ok=True)
#
#                 coverage_df = pd.DataFrame(self._coverage_records)
#                 coverage_df.to_csv(f"{output_dir}/imaging_sensor_equipment_coverage_MC_{self.mc_num}.csv", index=False)
#                 logger.info(f"[FINAL_SAVE_IMAGING] Saved {len(coverage_df)} coverage records")
#
#             self._export_time_to_detection_summary()
#
#             self.export_dispatch_frequency_analysis()
#
#             end = time.perf_counter()
#             logger.info(f"[detect_emissions] ⏱ Total time = {end - start:.4f} seconds")
#
#         logger.info(f"[DEBUG_IMAGING] Final persistent equipment list: {self.equipment_persistent_timestep}")
#
#         # At the end of detect_emissions(), before return:
#         equipment_persistence = {}
#         for equipment_name, history in self.equipment_attribution_history.items():
#             required_timesteps = int(self.persistence_window_seconds / self.time.delta_t)
#             equipment_persistence[equipment_name] = {
#                 "persistent": history.count(True) >= required_timesteps,
#                 "history_count": history.count(True),
#                 "required": required_timesteps
#             }
#
#         # Imaging sensor-specific debugging
#         logger.info(
#             f"[DETECTION_SUMMARY_IMAGING] Threshold: {self.detection_threshold_ppb} ppb, Sites detected: {len(detected_sites)}")
#         if len(detected_sites) == 0:
#             logger.warning(
#                 "🖼️ [DETECTION_SUMMARY_IMAGING] NO DETECTIONS - This is expected with very high sensor thresholds")
#
#         return {
#             "detected_sites": detected_sites,
#             "detected_components": detected_components,
#             "detected_equipment": detected_equipment,
#             "equipment_persistence": equipment_persistence
#         }
#
#     def detect(self, time, gas_field=None, emissions=None, site_met_data=None, current_time_step=None, repair=None):
#         """
#         Detect emissions using imaging sensor detection method.
#
#         Args:
#             time: Time object or current time step value
#             gas_field: Gas field object
#             emissions: Emissions data
#             site_met_data: Site meteorological data
#             current_time_step: Current time step in the simulation
#             repair: Repair dispatcher object
#
#         Returns:
#             dict: Dictionary of detection results
#         """
#         logger.warning(f"[🖼️ ImagingSensor.detect] 🚨 This is the REAL detect() at runtime")
#
#         print(f"[DEBUG_IMAGING] ImagingSensor.detect called at {current_time_step}")
#         print(f"[🖼️ DEBUG ENTRY] ImagingSensor.detect called with time={time}, current_time_step={current_time_step}")
#
#         if current_time_step is None:
#             if hasattr(time, 'current_time'):
#                 current_time_step = time.current_time
#                 logger.info(
#                     f"[detect] Using imaging sensor time resolution: {getattr(time, 'time_unit', 'unknown')} — current_time_step = {current_time_step}"
#                 )
#                 print(f"[🖼️ DEBUG] Using time.current_time: {current_time_step}")
#             else:
#                 current_time_step = time  # Assume time is passed directly as time step
#                 print(f"[🖼️ DEBUG] Using time directly as time step: {current_time_step}")
#
#         # Update references to ensure we're using the latest data
#         if gas_field is not None:
#             print(f"[🖼️ DEBUG] Updating gas_field reference")
#             self.gas_field = gas_field
#
#         if site_met_data is not None:
#             print(
#                 f"[🖼️ DEBUG] Processing site_met_data with keys: {list(site_met_data.keys()) if isinstance(site_met_data, dict) else 'Not a dict'}")
#             logger.info(
#                 f"[ImagingSensor.detect] site_met_data passed in has keys: {list(site_met_data.keys()) if isinstance(site_met_data, dict) else 'Not a dict'}"
#             )
#             self.site_met_data = site_met_data
#             logger.info(
#                 f"[ImagingSensor.detect] self.site_met_data keys after assignment: {list(self.site_met_data.keys()) if isinstance(self.site_met_data, dict) else 'Not a dict'}"
#             )
#
#         # Check emissions
#         if emissions is not None:
#             print(f"[🖼️ DEBUG] Emissions data provided: {type(emissions)}")
#             if isinstance(emissions, pd.DataFrame):
#                 print(f"[🖼️ DEBUG] Storing emissions DataFrame with {len(emissions)} rows")
#                 self.emissions_df = emissions
#
#         # Store the repair object if provided
#         if repair is not None:
#             self.repair = repair
#             logger.info(f"[detect] 🔧 Stored repair object in ImagingSensor: ID={id(repair)}")
#             print(f"[🖼️ DEBUG] Stored repair object with ID {id(repair)}")
#
#         # Run detection
#         print(f"[🖼️ DEBUG] Calling detect_emissions at time step {current_time_step}")
#         logger.info(f"[detect] Calling detect_emissions at time step {current_time_step}")
#
#         return self.detect_emissions(current_time_step, repair=repair)
#
#     def action(self, results=None, time=None, current_time_step=None, emit_inds=None, site_met_data=None):
#         """
#         Take action based on imaging sensor detection results (dispatch repairs).
#         Required for framework compatibility.
#
#         Args:
#             results (dict, optional): Detection results from previous detection
#             time (object, optional): Time object
#             current_time_step (float, optional): Current simulation time step
#             emit_inds (list, optional): Emission indices to dispatch
#             site_met_data (dict, optional): Site meteorological data
#         """
#         logger = logging.getLogger(__name__)
#
#         logger.critical(f"[IMAGING_EQUIPMENT_DISPATCH] action() called at t={current_time_step}, emit_inds={emit_inds}")
#
#         if hasattr(self, 'site_met_data') and isinstance(site_met_data, dict):
#             self.site_met_data = site_met_data
#
#         if current_time_step is None and time is not None and hasattr(time, 'current_time'):
#             current_time_step = time.current_time
#
#         logger.info(f"[ImagingSensor.action] Action called at time step {current_time_step}")
#         logger.info(f"[ImagingSensor.action] Results provided: {results is not None}")
#
#         has_dispatch = hasattr(self, 'dispatch_object') and self.dispatch_object is not None
#         logger.info(f"[ImagingSensor.action] Has dispatch_object: {has_dispatch}")
#         if has_dispatch:
#             logger.info(f"[ImagingSensor.action] Dispatch object type: {type(self.dispatch_object)}")
#
#         if results is None:
#             logger.info(f"[ImagingSensor.action] No results provided, performing detection")
#             results = self.detect(
#                 time=time,
#                 gas_field=self.gas_field,
#                 site_met_data=site_met_data,
#                 current_time_step=current_time_step
#             )
#
#             detected_sites = results.get('detected_sites', [])
#             detected_comps = results.get('detected_components', {})
#             logger.info(
#                 f"[ImagingSensor.action] Detection performed, "
#                 f"{len(detected_sites)} site(s), "
#                 f"{sum(len(v) for v in detected_comps.values())} component(s) detected"
#             )
#
#         emit_inds = emit_inds or []
#         if results:
#             for comp_list in results.get('detected_components', {}).values():
#                 emit_inds.extend(comp_list)
#
#         logger.debug(f"[ImagingSensor.action] 🖼️ Emission indices to dispatch: {emit_inds}")
#
#         # Wind logging for all sites
#         for site_name, site_data in self.sitedict.items():
#             site_obj = site_data["parameters"]
#             met_data = getattr(site_obj, 'site_met_data', {})
#
#             # Fixed wind data access with cyclic indexing
#             wind_speed_data = met_data.get("wind_speed", [])
#             wind_dir_data = met_data.get("wind_direction", [])
#
#             if len(wind_speed_data) == 0:
#                 wind_speed, wind_dir = 0.0, 0.0
#                 idx = int(current_time_step)
#             else:
#                 idx = int(current_time_step) % len(wind_speed_data)
#                 wind_speed = wind_speed_data[idx]
#                 wind_dir = wind_dir_data[idx]
#
#             if not hasattr(self, "wind_logs"):
#                 self.wind_logs = {}
#             if site_name not in self.wind_logs:
#                 self.wind_logs[site_name] = []
#
#             self.wind_logs[site_name].append({
#                 "timestep_sec": idx,
#                 "wind_speed_mps": wind_speed,
#                 "wind_direction_deg": wind_dir
#             })
#
#         # EQUIPMENT-LEVEL DISPATCHING LOGIC
#         if emit_inds and self.dispatch_object is not None:
#             logger.info(f"[ImagingSensor.action] 🖼️ Starting imaging sensor equipment-level dispatch diagnostics")
#             logger.critical(f"[IMAGING_EQUIPMENT_DISPATCH] emit_inds contains: {emit_inds}")
#             logger.critical(f"[IMAGING_EQUIPMENT_DISPATCH] Number of components to repair: {len(emit_inds)}")
#
#             # STEP 1: Count components per equipment for diagnostics
#             equipment_component_count = defaultdict(int)
#             for comp_key in emit_inds:
#                 for site_name, site_data in self.sitedict.items():
#                     site_obj = site_data["parameters"]
#                     site_df = site_obj.emissions_df
#                     match = site_df[site_df["comp_key"] == comp_key]
#
#                     if not match.empty:
#                         equipment_name = match.iloc[0]["equipment_name"]
#                         equipment_component_count[equipment_name] += 1
#                         break
#
#             logger.critical(f"[IMAGING_EQUIPMENT_DISPATCH] Components per equipment: {dict(equipment_component_count)}")
#             logger.critical(
#                 f"[IMAGING_EQUIPMENT_DISPATCH] Total equipment with components: {len(equipment_component_count)}")
#
#             # STEP 2: Group components by equipment with full details
#             logger.critical(f"[IMAGING_EQUIPMENT_DISPATCH] Starting equipment-level grouping...")
#
#             equipment_components = defaultdict(list)
#             for comp_key in emit_inds:
#                 for site_name, site_data in self.sitedict.items():
#                     site_obj = site_data["parameters"]
#                     site_df = site_obj.emissions_df
#                     match = site_df[site_df["comp_key"] == comp_key]
#
#                     if not match.empty:
#                         row = match.iloc[0]
#                         equipment_name = row["equipment_name"]
#
#                         equipment_components[equipment_name].append({
#                             'comp_key': comp_key,
#                             'site_name': site_name,
#                             'emission_idx': match.index[0],
#                             'row': row
#                         })
#                         break
#
#             logger.critical(f"[IMAGING_EQUIPMENT_DISPATCH] Grouped into {len(equipment_components)} equipment:")
#             for equipment_name, components in equipment_components.items():
#                 comp_keys = [c['comp_key'] for c in components]
#                 logger.critical(
#                     f"[IMAGING_EQUIPMENT_DISPATCH] - {equipment_name}: {len(components)} components {comp_keys}")
#
#             # STEP 3: Equipment-level persistence checking and repair
#             logger.critical(f"[IMAGING_EQUIPMENT_DISPATCH] Starting equipment-level persistence checking...")
#
#             for equipment_name, components in equipment_components.items():
#                 logger.critical(
#                     f"[IMAGING_EQUIPMENT_DISPATCH] Processing equipment={equipment_name} with {len(components)} components")
#
#                 # Check persistence ONCE per equipment (not per component)
#                 equip_history = self.equipment_attribution_history.get(equipment_name, deque())
#                 persistence_window_seconds = self.persistence_window_seconds
#                 dt_seconds = self.time.delta_t
#                 required_timesteps = max(1, int(persistence_window_seconds / dt_seconds))
#                 is_persistent = equip_history.count(True) >= required_timesteps
#
#                 if is_persistent and equipment_name not in self.equipment_persistent_timestep:
#                     self.equipment_persistent_timestep[equipment_name] = current_time_step
#                     logger.info(
#                         f"[DetectionTime_Imaging] Equipment '{equipment_name}' passed persistence threshold at timestep {current_time_step}")
#
#                 logger.critical(
#                     f"[IMAGING_EQUIPMENT_DISPATCH] Equipment {equipment_name}: persistent={is_persistent}, history={equip_history.count(True)}/{required_timesteps}")
#
#                 if is_persistent:
#                     # Compare detected vs all active components for diagnostics
#                     all_active_components = self.find_all_active_components_for_equipment(equipment_name,
#                                                                                           current_time_step)
#                     detected_comp_keys = [c['comp_key'] for c in components]
#                     all_active_comp_keys = [c['comp_key'] for c in all_active_components]
#
#                     logger.critical(
#                         f"[IMAGING_EQUIPMENT_DISPATCH] {equipment_name} - Detected: {len(components)} {detected_comp_keys}")
#                     logger.critical(
#                         f"[IMAGING_EQUIPMENT_DISPATCH] {equipment_name} - All Active: {len(all_active_components)} {all_active_comp_keys}")
#
#                     # Process ALL active components (not just detected ones)
#                     logger.critical(
#                         f"[IMAGING_EQUIPMENT_DISPATCH] Processing ALL {len(all_active_components)} active components for {equipment_name}")
#
#                     repaired_count = 0
#                     for comp_info in all_active_components:
#                         comp_key = comp_info['comp_key']
#                         site_name = comp_info['site_name']
#                         emission_idx = comp_info['emission_idx']
#                         row = comp_info['row']
#
#                         logger.critical(f"[IMAGING_EQUIPMENT_DISPATCH] - Processing component {comp_key}")
#
#                         # Components from find_all_active_components are already filtered for:
#                         # - active, not repaired, reparable
#                         # Just check if has puffs (emission actually exists in simulation)
#                         site_puffs = self.active_puffs.get(site_name, [])
#                         has_puffs = any(puff.get("comp_key") == comp_key for puff in site_puffs)
#
#                         if not has_puffs:
#                             logger.warning(
#                                 f"[IMAGING_EQUIPMENT_DISPATCH] ❌ Skipping {comp_key} - no puffs in simulation")
#                             continue
#                         logger.critical(
#                             f"[IMAGING_STEP_22] 🖼️ Dispatch repair object ID at time {current_time_step}: {id(self.dispatch_object)}")
#
#                         # Attempt repair
#                         try:
#                             repaired = self.dispatch_object.repair_emission_by_index(
#                                 site_key=site_name,
#                                 emission_idx=emission_idx,
#                                 current_time=current_time_step
#                             )
#
#                             if repaired:
#                                 dispatch_record = {
#                                     'timestep': current_time_step,
#                                     'site': site_name,
#                                     'equipment': equipment_name,
#                                     'comp_key': comp_key,
#                                     'emission_idx': emission_idx,
#                                     'repair_successful': True
#                                 }
#                                 self.repair_dispatches.append(dispatch_record)
#                                 repaired_count += 1
#                                 logger.critical(f"[IMAGING_EQUIPMENT_DISPATCH] ✅ Repaired {comp_key}")
#                             else:
#                                 logger.warning(f"[IMAGING_EQUIPMENT_DISPATCH] ❌ Repair failed for {comp_key}")
#
#                         except Exception as e:
#                             logger.error(f"[IMAGING_EQUIPMENT_DISPATCH] Error repairing {comp_key}: {e}")
#
#                     logger.critical(
#                         f"[IMAGING_EQUIPMENT_DISPATCH] Equipment {equipment_name}: Successfully repaired {repaired_count}/{len(all_active_components)} components")
#                 else:
#                     logger.warning(
#                         f"[IMAGING_EQUIPMENT_DISPATCH] ❌ Skipping equipment '{equipment_name}' - lacks persistence")
#
#         logger.info(
#             f"[ImagingSensor.action] ✅ Imaging sensor equipment-level dispatch completed at time step {current_time_step}")
#
#         # Check if any repairs happened this timestep
#         for site_name, site_data in self.sitedict.items():
#             site_obj = site_data["parameters"]
#             site_df = site_obj.emissions_df
#
#             new_repairs = site_df[(site_df['end_time'] == current_time_step) & (site_df['repaired'] == True)]
#             if not new_repairs.empty:
#                 logger.critical(
#                     f"[DEBUG_ACTUAL_REPAIRS_IMAGING] t={current_time_step}: Found {len(new_repairs)} actual repairs in site {site_name}")
#                 for _, repair_row in new_repairs.iterrows():
#                     logger.critical(
#                         f"[DEBUG_ACTUAL_REPAIRS_IMAGING] → {repair_row['comp_key']}: start={repair_row['start_time']}, repair={repair_row['end_time']}")
#
#         return {}
#
#     def _export_time_to_detection_summary(self):
#         """
#         Export time to detection summary for imaging sensor equipment.
#
#         Creates a CSV detailing the time it took to detect each equipment's emissions,
#         including first contributing component, detection time, and attribution window.
#         """
#         logger.info("[DEBUG_IMAGING] 🖼️ Entered _export_time_to_detection_summary()")
#
#         logger.critical(
#             f"[DEBUG_EXPORT_IMAGING] Exporting CSV with program_name='{self.program_name}', mc_num={self.mc_num}'")
#
#         records = []
#         logger.info(f"[DEBUG_IMAGING] Contents of equipment_persistent_timestep: {self.equipment_persistent_timestep}")
#
#         for site_name, site_data in self.sitedict.items():
#             emissions_df = site_data["parameters"].emissions_df
#
#             # Loop through equipment that were actually selected (i.e., have persistent detections)
#             for equipment, persistent_time in self.equipment_persistent_timestep.items():
#                 # Filter all components from this equipment
#                 comp_df = emissions_df[emissions_df["equipment_name"] == equipment]
#
#                 if comp_df.empty:
#                     continue
#
#                 # Get the first emitting component (for attribution)
#                 first_idx = comp_df["start_time"].idxmin()
#                 first_comp_row = comp_df.loc[first_idx]
#
#                 first_comp_key = first_comp_row["comp_key"]
#                 first_start_time = first_comp_row["start_time"]
#
#                 if persistent_time >= first_start_time:
#                     time_to_detect = persistent_time - first_start_time
#
#                     # Construct attribution window
#                     persistence_window_seconds = self.persistence_window_seconds
#                     persistent_time = int(persistent_time)  # Ensure integer
#                     attribution_window = list(
#                         range(persistent_time - persistence_window_seconds + 1, persistent_time + 1))
#
#                     records.append({
#                         "site": site_name,
#                         "equipment": equipment,
#                         "first_contributing_component": first_comp_key,
#                         "component_start_time": first_start_time,
#                         "equipment_selected_time": persistent_time,
#                         "time_to_detection_seconds": int(time_to_detect),
#                         "attribution_window": attribution_window,
#                         "attribution_count": len(attribution_window),
#                         "persistence_window_seconds": persistence_window_seconds,
#                         # Add imaging-specific metadata if needed
#                         "sensor_type": "imaging",
#                         "spatial_resolution_m": getattr(self, 'spatial_resolution_m', None)
#                     })
#
#         logger.info(f"[DEBUG_IMAGING] Records found for export: {len(records)}")
#
#         # Export
#         if records:
#             df = pd.DataFrame(records)
#             output_dir = os.path.join(
#                 "PostSimulationDebugAndAnalysis",
#                 "time_to_detection_summary",
#                 f"{self.program_name}_imaging_sensor",
#                 f"MC_{self.mc_num}"
#             )
#             os.makedirs(output_dir, exist_ok=True)
#
#             # Use imaging sensor-specific filename
#             df.to_csv(os.path.join(output_dir, "imaging_sensor_time_to_detection.csv"), index=False)
#
#             logger.info(
#                 f"[EXPORT_IMAGING] ✅ Exported time to detection for {len(df)} imaging sensor equipment detections.")
#
#             # Optional: Log additional imaging sensor-specific details
#             unique_sites = df['site'].nunique()
#             avg_detection_time = df['time_to_detection_seconds'].mean()
#             logger.info(
#                 f"[EXPORT_IMAGING] 📊 Summary: {unique_sites} sites, "
#                 f"Avg detection time: {avg_detection_time:.2f} seconds"
#             )
#





# (The Previous Version)
# #!/usr/bin/env python
# # -*- coding: utf-8 -*-
#
# """
# imaging_sensor.py
#
# Enhanced imaging sensor implementation with comprehensive post-simulation analysis
# matching the point sensor's debugging and analysis capabilities.
# """
#
# import os
# import time
# import numpy as np
# import pandas as pd
# import logging
# from collections import defaultdict, deque
# from scipy import ndimage
# from skimage import measure, filters
# import torch
#
# from EmissionSimModules.methane_gas_dispersion import gaussian_puff_concentration_torch
# from DetectionModules.abstract_detection_method import DetectionMethod
# from DetectionModules.site_monitor_utils import Sensor
#
# logger = logging.getLogger(__name__)
#
#
# class ImagingSensor(DetectionMethod):
#     """
#     Enhanced imaging sensor implementation with comprehensive post-simulation analysis.
#     """
#
#     def __init__(self, time, parameters, gas_field, sitedict, dispatch_object,
#                  mc_num=None, program_name=None, tech_params=None):
#         """Initialize the ImagingSensor with analysis capabilities."""
#         super().__init__(time=time)
#
#         # === Core initialization ===
#         self.time = time
#         self.parameters = parameters
#         self.gas_field = gas_field
#         self.sitedict = sitedict
#         self.site_met_data = gas_field.site_met_data
#         self.dispatch_object = dispatch_object
#         self.mc_num = mc_num
#         self.program_name = program_name
#         self.tech_params = tech_params
#
#         # === Validation ===
#         if self.program_name is None:
#             raise ValueError("[ImagingSensor.__init__] Missing required argument: 'program_name'")
#         if self.dispatch_object is None:
#             raise ValueError("[ImagingSensor.__init__] Missing required argument: 'dispatch_object'")
#
#         # === Load imaging-specific parameters ===
#         self._load_imaging_parameters()
#
#         # === Deploy cameras ===
#         self._deploy_imaging_sensors()
#
#         # === Initialize processing pipelines ===
#         self._initialize_image_processing()
#         self._initialize_plume_tracking()
#
#         # === State tracking ===
#         self.active_puffs = {site: [] for site in self.sitedict}
#         self.active_emission_indices = {site: {} for site in self.sitedict}
#
#         # === Analysis and debugging data structures ===
#         self._initialize_analysis_tracking()
#
#         # === Persistence tracking ===
#         self.persistence_window_seconds = 5
#         self.equipment_attribution_history = defaultdict(lambda: deque(maxlen=30))
#         self.equipment_persistent_timestep = {}
#
#         logger.info(f"[ImagingSensor.__init__] Initialized imaging detection for {len(self.sitedict)} sites")
#
#     def _get_active_emissions(self, time_step):
#         """
#         Get emissions that are active at the current timestep.
#
#         Args:
#             time_step (int): Current time step in the simulation
#
#         Returns:
#             pd.DataFrame: DataFrame of active emissions
#         """
#         all_emissions = None
#
#         # Try different approaches to get emissions data
#         if hasattr(self, 'emissions_df'):
#             all_emissions = self.emissions_df
#         elif hasattr(self, 'gas_field') and hasattr(self.gas_field, 'emissions'):
#             if hasattr(self.gas_field.emissions, 'emissions'):
#                 all_emissions = self.gas_field.emissions.emissions
#
#         if all_emissions is None:
#             logger.error("[ImagingSensor._get_active_emissions] Could not find emissions data")
#             return None
#
#         # Create a mask for active emissions at the current time step
#         active_mask = (all_emissions['start_time'] <= time_step) & (
#                 (all_emissions['end_time'] > time_step) |
#                 (all_emissions['end_time'] == np.inf) |
#                 (all_emissions['end_time'].isnull())
#         )
#         active_emissions = all_emissions[active_mask]
#
#         logger.info(
#             f"[ImagingSensor._get_active_emissions] Found {len(active_emissions)}/{len(all_emissions)} active emissions at time {time_step}")
#
#         return active_emissions
#     def _initialize_analysis_tracking(self):
#         """Initialize comprehensive analysis tracking structures."""
#
#         # === Temporal coverage tracking ===
#         self._imaging_coverage_records = []
#         self._site_coverage_records = []
#         self._equipment_coverage_records = []
#
#         # === Detection tracking ===
#         self.detection_log = []
#         self.site_detection_tracker = {}
#
#         # === Plume tracking and analysis ===
#         self.plume_history = {}  # site -> camera -> list of plumes over time
#         self.spatial_detection_map = {}  # spatial heatmap of detections
#
#         # === Image analysis data ===
#         self.concentration_image_stats = []  # statistics for each image
#         self.pixel_coverage_data = []  # pixel-level coverage analysis
#
#         # === Camera performance tracking ===
#         self.camera_performance_log = []
#
#         # === Batch data storage for efficiency ===
#         self._batch_plume_data = []
#         self._batch_image_data = []
#
#         logger.info("[ImagingSensor] Initialized comprehensive analysis tracking")
#
#     def _load_imaging_parameters(self):
#         """Load imaging-specific configuration parameters."""
#         # === Camera specifications ===
#         self.camera_count = int(self.parameters["sensor_count"])
#         self.image_resolution = self.parameters["image_resolution"]
#         self.field_of_view = self.parameters["field_of_view"]
#         self.detection_range = self.parameters["detection_range"]
#
#         # === Detection thresholds ===
#         self.pixel_threshold_ppb_m = float(self.parameters["pixel_threshold_ppb_m"])
#         self.sensor_detection_threshold_ppb_m = float(self.parameters["sensor_detection_threshold_ppb_m"])
#         self.plume_area_threshold = int(self.parameters["plume_area_threshold"])
#         self.detection_confidence_threshold = float(self.parameters["detection_confidence_threshold"])
#
#         # === Image processing parameters ===
#         self.gaussian_blur_kernel = self.parameters["gaussian_blur_kernel"]
#         self.morphological_kernel_size = self.parameters["morphological_kernel_size"]
#         self.temporal_smoothing_window = self.parameters["temporal_smoothing_window"]
#
#         # === Operating conditions ===
#         self.operating_hours = {
#             "begin": int(self.parameters["ophrs"]["begin"]),
#             "end": int(self.parameters["ophrs"]["end"])
#         }
#         self.operating_envelope = self.parameters["op_envelope"]
#
#         logger.info(f"[ImagingSensor] Loaded imaging parameters: {self.camera_count} cameras, "
#                     f"{self.image_resolution[0]}x{self.image_resolution[1]} resolution, "
#                     f"FOV={self.field_of_view}°, range={self.detection_range}m, "
#                     f"threshold={self.pixel_threshold_ppb_m} ppb-m")
#
#     # def _load_imaging_parameters(self):
#     #     """Load imaging-specific configuration parameters."""
#     #     # === Camera specifications ===
#     #     self.camera_count = int(self.parameters.get("camera_count", 1))
#     #     self.image_resolution = self.parameters.get("image_resolution", [640, 480])
#     #     self.field_of_view = self.parameters.get("field_of_view", 60)
#     #     self.detection_range = self.parameters.get("detection_range", 100)
#     #
#     #     # === Detection thresholds ===
#     #     self.pixel_threshold_ppb = float(self.parameters.get("pixel_threshold_ppb", 10.0))
#     #     self.plume_area_threshold = int(self.parameters.get("plume_area_threshold", 50))
#     #     self.detection_confidence_threshold = float(self.parameters.get("detection_confidence_threshold", 0.7))
#     #
#     #     # === Image processing parameters ===
#     #     self.gaussian_blur_kernel = self.parameters.get("gaussian_blur_kernel", 5)
#     #     self.morphological_kernel_size = self.parameters.get("morphological_kernel_size", 3)
#     #     self.temporal_smoothing_window = self.parameters.get("temporal_smoothing_window", 3)
#     #
#     #     # === Operating conditions ===
#     #     self.operating_hours = {
#     #         "begin": int(self.parameters["ophrs"]["begin"]),
#     #         "end": int(self.parameters["ophrs"]["end"])
#     #     }
#     #     self.operating_envelope = self.parameters["op_envelope"]
#     #
#     #     logger.info(f"[ImagingSensor] Loaded imaging parameters: {self.camera_count} cameras, "
#     #                 f"{self.image_resolution[0]}x{self.image_resolution[1]} resolution, "
#     #                 f"FOV={self.field_of_view}°, range={self.detection_range}m")
#
#     def _deploy_imaging_sensors(self):
#         """Deploy imaging sensors with calculated field of view coverage."""
#         self.imaging_sensors = {}
#
#         # === Load camera positions from configuration ===
#         camera_positions = self.parameters.get("sensor_positions", [])
#         if len(camera_positions) < self.camera_count:
#             raise ValueError(f"Need at least {self.camera_count} camera positions in configuration")
#
#         for site_name, site_data in self.sitedict.items():
#             site_cameras = []
#
#             for i in range(self.camera_count):
#                 pos = camera_positions[i]
#
#                 camera = {
#                     "name": f"{site_name}_Camera_{i + 1}",
#                     "position": [float(pos[0]), float(pos[1]), float(pos[2])],
#                     "orientation": self.parameters.get("camera_orientations", [[0, 0, 0]])[i],
#                     "field_of_view": self.field_of_view,
#                     "detection_range": self.detection_range,
#                     "resolution": self.image_resolution,
#                     "site": site_name
#                 }
#
#                 # === Calculate field of view coverage area ===
#                 camera["coverage_area"] = self._calculate_fov_coverage(camera)
#                 site_cameras.append(camera)
#
#                 logger.info(f"[ImagingSensor] Deployed {camera['name']} at "
#                             f"({camera['position'][0]:.1f}, {camera['position'][1]:.1f}, {camera['position'][2]:.1f})")
#
#             self.imaging_sensors[site_name] = site_cameras
#
#     def _calculate_fov_coverage(self, camera):
#         """Calculate the spatial coverage area for a camera's field of view."""
#         pos = camera["position"]
#         orientation = camera["orientation"]
#         fov_rad = np.deg2rad(camera["field_of_view"])
#         max_range = camera["detection_range"]
#
#         # === Calculate FOV polygon vertices ===
#         half_fov = fov_rad / 2
#         left_angle = orientation[2] - half_fov
#         right_angle = orientation[2] + half_fov
#
#         vertices = [
#             [pos[0], pos[1]],
#             [pos[0] + max_range * np.cos(left_angle), pos[1] + max_range * np.sin(left_angle)],
#             [pos[0] + max_range * np.cos(right_angle), pos[1] + max_range * np.sin(right_angle)]
#         ]
#
#         coverage_area = {
#             "vertices": vertices,
#             "area_m2": 0.5 * max_range * max_range * np.sin(fov_rad),
#             "max_range": max_range,
#             "fov_angle": fov_rad
#         }
#
#         return coverage_area
#
#     def _initialize_image_processing(self):
#         """Initialize image processing pipeline components."""
#         # === Gaussian blur parameters ===
#         self.blur_kernel_size = (self.gaussian_blur_kernel, self.gaussian_blur_kernel)
#
#         # === Contour detection parameters ===
#         self.contour_min_area = self.plume_area_threshold
#         self.contour_max_area = self.image_resolution[0] * self.image_resolution[1] * 0.5
#
#         logger.info(f"[ImagingSensor] Initialized image processing pipeline")
#
#     def _initialize_plume_tracking(self):
#         """Initialize plume detection and tracking components."""
#         # === Plume tracking state ===
#         self.active_plumes = {}
#         self.plume_id_counter = 0
#
#         # === Temporal filtering ===
#         self.image_buffer = {}
#         self.detection_buffer = {}
#
#         # === Spatial correlation parameters ===
#         self.spatial_correlation_threshold = 0.5
#         self.temporal_correlation_threshold = 0.3
#
#         # === Initialize buffers for each site and camera ===
#         for site_name in self.sitedict:
#             self.active_plumes[site_name] = {}
#             self.image_buffer[site_name] = {}
#             self.detection_buffer[site_name] = {}
#
#             for camera in self.imaging_sensors[site_name]:
#                 camera_name = camera["name"]
#                 self.active_plumes[site_name][camera_name] = []
#                 self.image_buffer[site_name][camera_name] = deque(maxlen=self.temporal_smoothing_window)
#                 self.detection_buffer[site_name][camera_name] = deque(maxlen=self.temporal_smoothing_window)
#
#         logger.info(f"[ImagingSensor] Initialized plume tracking system")
#
#     def _create_puffs_from_emissions(self, site_name, site_obj, current_time):
#         """Generate new puffs from all active emissions at a site."""
#         logger.info(f"[ImagingSensor._create_puffs_from_emissions] Site: {site_name} at t={current_time}")
#
#         new_puffs = []
#         skip_reason = None
#
#         # === Get emissions data ===
#         emissions_df = site_obj.emissions_df
#         if emissions_df.empty:
#             skip_reason = "no emissions data available"
#
#         # === Get meteorological data ===
#         if not skip_reason:
#             met_data = site_obj.site_met_data
#             met_data_len = len(met_data["wind_speed"])
#             time_idx = int(current_time) % met_data_len
#
#             wind_speed = met_data["wind_speed"][time_idx]
#             wind_direction = met_data["wind_direction"][time_idx]
#
#         # === Check wind conditions ===
#         if not skip_reason and wind_speed <= 0:
#             skip_reason = f"wind speed is zero or negative ({wind_speed:.2f})"
#
#         # === Get active emissions ===
#         if not skip_reason:
#             active_emissions = emissions_df[
#                 (emissions_df["start_time"] <= current_time) &
#                 (emissions_df["end_time"] > current_time) &
#                 (emissions_df["repaired"] == False)
#                 ]
#
#             if active_emissions.empty:
#                 skip_reason = f"no active emissions at t={current_time}"
#
#         # === Get puff timing parameters ===
#         if not skip_reason:
#             puff_dt = self.site_puff_dt.get(site_name)
#             if puff_dt is None:
#                 skip_reason = f"missing puff_dt for site"
#
#         # === Exit early if any condition failed ===
#         if skip_reason:
#             logger.warning(
#                 f"[ImagingSensor._create_puffs_from_emissions] Skipping puff creation for {site_name}: {skip_reason}")
#         else:
#             # === Create puffs for each active emission ===
#             for _, row in active_emissions.iterrows():
#                 comp_key = row["comp_key"]
#                 flux = row["flux"]
#
#                 if comp_key not in site_obj.comp_dict:
#                     logger.error(f"[ImagingSensor._create_puffs_from_emissions] Missing component: {comp_key}")
#                     continue
#
#                 pos = site_obj.comp_dict[comp_key]["position"]
#                 equip_name = site_obj.comp_dict[comp_key]["equipment_name"]
#                 comp_index = site_obj.comp_dict[comp_key]["parameters"].comp_index
#
#                 # === Calculate number of puffs needed ===
#                 n_puffs = int(np.ceil(self.time.delta_t / puff_dt))
#
#                 if n_puffs == 0:
#                     continue
#
#                 # === Create individual puffs ===
#                 for i in range(n_puffs):
#                     puff_t0 = current_time - i * puff_dt
#                     puff_id = f"{comp_key}__{int(round(current_time))}_{i}"
#
#                     # === Skip if puff already exists ===
#                     if any(p["puff_id"] == puff_id for p in self.active_puffs.get(site_name, [])):
#                         continue
#
#                     # === Calculate puff mass ===
#                     if self.time.time_resolution == "second":
#                         q_kg = flux / 1000 * puff_dt
#                     else:
#                         q_kg = flux / 1000 * puff_dt * 60
#
#                     puff = {
#                         "x0": pos[0], "y0": pos[1], "z0": pos[2],
#                         "q": q_kg, "q_kg": q_kg, "flux_g_s": flux,
#                         "wind_speed": wind_speed, "wind_direction": wind_direction,
#                         "equipment_name": equip_name, "comp_key": comp_key,
#                         "comp_index": comp_index,
#                         "t0": puff_t0, "t0_sec": puff_t0, "puff_id": puff_id
#                     }
#
#                     self.active_emission_indices[site_name][comp_key] = row.name
#                     new_puffs.append(puff)
#
#         # === Add puffs to site ===
#         self.active_puffs.setdefault(site_name, []).extend(new_puffs)
#         logger.info(f"[ImagingSensor._create_puffs_from_emissions] Added {len(new_puffs)} puffs to site '{site_name}'")
#
#     def _expire_old_puffs(self, site_name, current_time, max_distance_m=250):
#         """Remove puffs that have moved outside detection range."""
#         active = self.active_puffs.get(site_name, [])
#         if not active:
#             return
#
#         cameras = self.imaging_sensors.get(site_name, [])
#         max_detection_range = max(camera["detection_range"] for camera in cameras) if cameras else max_distance_m
#
#         for puff in active:
#             t_elapsed = current_time - puff["t0"]
#
#             # === Convert elapsed time to seconds ===
#             if self.time.time_resolution == "second":
#                 t_elapsed_s = t_elapsed
#             elif self.time.time_resolution == "minute":
#                 t_elapsed_s = t_elapsed * 60
#             else:
#                 t_elapsed_s = t_elapsed * 3600
#
#             puff["puff_age_seconds"] = t_elapsed
#
#             # === Puff not released yet ===
#             if t_elapsed < 0:
#                 puff["expired"] = False
#                 continue
#
#             # === Calculate puff position ===
#             wind_speed = puff["wind_speed"]
#             wind_dir_rad = np.deg2rad(puff["wind_direction"])
#
#             x_disp = puff["x0"] + wind_speed * t_elapsed_s * np.cos(wind_dir_rad)
#             y_disp = puff["y0"] + wind_speed * t_elapsed_s * np.sin(wind_dir_rad)
#
#             # === Check if puff is still within any camera's range ===
#             puff_in_range = False
#             for camera in cameras:
#                 camera_pos = np.array(camera["position"])
#                 puff_pos = np.array([x_disp, y_disp, puff["z0"]])
#                 distance = np.linalg.norm(puff_pos[:2] - camera_pos[:2])
#
#                 if distance <= camera["detection_range"]:
#                     puff_in_range = True
#                     break
#
#             puff["expired"] = not puff_in_range
#
#         # === Remove expired puffs ===
#         self.active_puffs[site_name] = [p for p in active if not p.get("expired", False)]
#
#     def save_camera_contributions(self, current_time):
#         """
#         Save detailed camera-puff contribution data for debugging.
#         Equivalent to save_sensor_contributions in point sensor.
#         """
#         logger.info(f"[save_camera_contributions] Saving camera contributions at t={current_time}")
#
#         output_dir = os.path.join(
#             "PostSimulationDebugAndAnalysis",
#             "debug_camera_contributions",
#             f"{self.program_name}_imaging",
#             f"MC_{self.mc_num}"
#         )
#         os.makedirs(output_dir, exist_ok=True)
#
#         for site_name, site_data in self.sitedict.items():
#             active_puffs = self.active_puffs.get(site_name, [])
#             if not active_puffs:
#                 continue
#
#             cameras = self.imaging_sensors.get(site_name, [])
#
#             for camera_idx, camera in enumerate(cameras):
#                 rows = []
#
#                 for puff in active_puffs:
#                     # Calculate if puff contributes to this camera
#                     puff_pos = np.array([puff["x0"], puff["y0"], puff["z0"]])
#                     camera_pos = np.array(camera["position"])
#
#                     # Check if puff is in camera's field of view
#                     if self._is_puff_in_fov(puff_pos, camera_pos,
#                                             np.array(camera["orientation"]),
#                                             np.deg2rad(camera["field_of_view"]),
#                                             camera["detection_range"]):
#                         # Calculate contribution
#                         concentration = self._calculate_pixel_concentration(puff, puff_pos, camera_pos, current_time)
#                         distance = np.linalg.norm(puff_pos - camera_pos)
#
#                         row = {
#                             "timestep": int(current_time),
#                             "camera_id": f"C{camera_idx + 1}",
#                             "site": site_name,
#                             "puff_id": puff.get("puff_id"),
#                             "comp_key": puff.get("comp_key"),
#                             "equipment_name": puff.get("equipment_name"),
#                             "puff_x": puff["x0"],
#                             "puff_y": puff["y0"],
#                             "puff_z": puff["z0"],
#                             "camera_x": camera_pos[0],
#                             "camera_y": camera_pos[1],
#                             "camera_z": camera_pos[2],
#                             "distance_m": distance,
#                             "concentration_ppb": concentration,
#                             "flux_g_s": puff.get("flux_g_s"),
#                             "puff_age": current_time - puff.get("t0", 0)
#                         }
#                         rows.append(row)
#
#                 if rows:
#                     site_folder = os.path.join(output_dir, site_name)
#                     os.makedirs(site_folder, exist_ok=True)
#                     file_path = os.path.join(site_folder, f"camera_{camera_idx + 1}_t{int(current_time)}.csv")
#
#                     pd.DataFrame(rows).to_csv(file_path, index=False)
#                     logger.info(f"[save_camera_contributions] Saved {len(rows)} rows to {file_path}")
#
#     def _generate_concentration_image(self, site_name, camera, current_time):
#         """Generate a 2D concentration image from active puffs for a specific camera."""
#         # === Initialize empty image ===
#         img_height, img_width = self.image_resolution[1], self.image_resolution[0]
#         concentration_image = np.zeros((img_height, img_width), dtype=np.float32)
#
#         # === Get active puffs for this site ===
#         active_puffs = self.active_puffs.get(site_name, [])
#         if not active_puffs:
#             return concentration_image
#
#         # === Convert camera parameters ===
#         camera_pos = np.array(camera["position"])
#         camera_orientation = np.array(camera["orientation"])
#         fov_rad = np.deg2rad(camera["field_of_view"])
#         max_range = camera["detection_range"]
#
#         # === For each puff, calculate its contribution to image pixels ===
#         for puff in active_puffs:
#             puff_pos = np.array([puff["x0"], puff["y0"], puff["z0"]])
#
#             #########################################################
#             # Uncomment below when done
#             # === Check if puff is within camera's field of view ===
#             if not self._is_puff_in_fov(puff_pos, camera_pos, camera_orientation, fov_rad, max_range):
#                 continue
#             # Uncomment
#
#             # # === Check if puff is within camera's field of view ===
#             # in_fov = self._is_puff_in_fov(puff_pos, camera_pos, camera_orientation, fov_rad, max_range)
#             #
#             # # TEMPORARY DEBUG
#             # logger.info(f"[DEBUG_FOV] Puff {puff['puff_id']}: pos={puff_pos}, camera_pos={camera_pos}, in_fov={in_fov}")
#             #
#             # if not in_fov:
#             #     continue
#
#             ########################################################
#
#             # === Project puff onto image plane ===
#             pixel_x, pixel_y = self._world_to_pixel(puff_pos, camera)
#
#             # # # TEMPORARY DEBUG
#             # logger.info(
#             #     f"[DEBUG_PIXEL] Puff {puff['puff_id']}: projected to pixel ({pixel_x}, {pixel_y}), image_size=({img_width}, {img_height}), valid={(0 <= pixel_x < img_width and 0 <= pixel_y < img_height)}")
#
#             if 0 <= pixel_x < img_width and 0 <= pixel_y < img_height:
#                 # === Calculate concentration at this pixel ===
#                 concentration = self._calculate_pixel_concentration(puff, puff_pos, camera_pos, current_time)
#
#                 # #  Debugging only!
#                 # # TEMPORARY DEBUG - remove after testing
#                 # if concentration > 0:
#                 #     logger.info(
#                 #         f"[DEBUG_IMAGE] Puff {puff['puff_id']}: pixel_concentration={concentration:.6f} ppb at pixel ({pixel_x}, {pixel_y})")
#                 # # Debugging only!
#
#                 # === Add concentration to image with spatial spreading ===
#                 self._add_concentration_to_image(concentration_image, pixel_x, pixel_y, concentration)
#
#         return concentration_image
#
#     def _is_puff_in_fov(self, puff_pos, camera_pos, camera_orientation, fov_rad, max_range):
#         """Check if a puff is within the camera's field of view."""
#         # === Calculate vector from camera to puff ===
#         vec_to_puff = puff_pos - camera_pos
#         distance = np.linalg.norm(vec_to_puff[:2])
#
#         # === Check range ===
#         if distance > max_range:
#             return False
#
#         # === Check angular field of view ===
#         angle_to_puff = np.arctan2(vec_to_puff[1], vec_to_puff[0])
#         camera_yaw = camera_orientation[2]
#
#         angular_diff = abs(angle_to_puff - camera_yaw)
#         angular_diff = min(angular_diff, 2 * np.pi - angular_diff)
#
#         return angular_diff <= fov_rad / 2
#
#     def _world_to_pixel(self, world_pos, camera):
#         """Convert world coordinates to pixel coordinates."""
#         camera_pos = np.array(camera["position"])
#         camera_orientation = np.array(camera["orientation"])
#
#         # === Calculate vector from camera to puff ===
#         vec_to_puff = world_pos - camera_pos
#
#         # === Calculate angle from camera to puff ===
#         angle_to_puff = np.arctan2(vec_to_puff[1], vec_to_puff[0])
#         angle_to_puff_deg = np.degrees(angle_to_puff)
#
#         # === Get camera yaw (orientation) ===
#         camera_yaw_deg = camera_orientation[2]
#
#         # === Calculate relative angle (puff relative to camera's view direction) ===
#         relative_angle_deg = angle_to_puff_deg - camera_yaw_deg
#
#         # TEMPORARY DEBUG
#         # logger.info(
#             # f"[DEBUG_ANGLES] Camera yaw: {camera_yaw_deg}°, Angle to puff: {angle_to_puff_deg}°, Relative angle: {relative_angle_deg}°, FOV: {camera['field_of_view']}°")
#
#         # === Normalize to [-180, 180] range ===
#         while relative_angle_deg > 180:
#             relative_angle_deg -= 360
#         while relative_angle_deg < -180:
#             relative_angle_deg += 360
#
#         # === Convert to pixel coordinates ===
#         img_width, img_height = camera["resolution"]
#         fov_deg = camera["field_of_view"]
#
#         # === Map angle to pixel X coordinate ===
#         pixel_x = int(img_width / 2 + (relative_angle_deg / fov_deg) * img_width)
#
#         # === Simple height-based Y coordinate ===
#         height_diff = world_pos[2] - camera_pos[2]
#         distance_2d = np.linalg.norm(vec_to_puff[:2])
#         elevation_angle = np.arctan2(height_diff, distance_2d) if distance_2d > 0 else 0
#         pixel_y = int(img_height / 2 - (np.degrees(elevation_angle) / (fov_deg / 2)) * img_height / 4)
#
#         return pixel_x, pixel_y
#
#     # def _world_to_pixel(self, world_pos, camera):
#     #     """Convert world coordinates to pixel coordinates."""
#     #     camera_pos = np.array(camera["position"])
#     #     camera_orientation = np.array(camera["orientation"])
#     #
#     #     # === Transform to camera coordinate system ===
#     #     vec_to_point = world_pos - camera_pos
#     #
#     #     # === Simple projection ===
#     #     distance = np.linalg.norm(vec_to_point[:2])
#     #     angle = np.arctan2(vec_to_point[1], vec_to_point[0]) - camera_orientation[2]
#     #
#     #     # === Normalize angle to FOV range ===
#     #     fov_rad = np.deg2rad(camera["field_of_view"])
#     #     normalized_angle = angle / (fov_rad / 2)
#     #
#     #     # === Convert to pixel coordinates ===
#     #     img_width, img_height = camera["resolution"]
#     #     pixel_x = int((normalized_angle + 1) * img_width / 2)
#     #
#     #     # === Simple depth-based Y coordinate ===
#     #     height_factor = (world_pos[2] - camera_pos[2]) / distance if distance > 0 else 0
#     #     pixel_y = int(img_height / 2 + height_factor * img_height / 4)
#     #
#     #     return pixel_x, pixel_y
#
#     def _calculate_pixel_concentration(self, puff, puff_pos, camera_pos, current_time):
#         """
#         Calculate methane concentration at a pixel location using proper Gaussian dispersion.
#         """
#         # === Create puff tensor (single puff) ===
#         puff_tensor_dict = {
#             "x0": torch.tensor([puff["x0"]], dtype=torch.float32),
#             "y0": torch.tensor([puff["y0"]], dtype=torch.float32),
#             "z0": torch.tensor([puff["z0"]], dtype=torch.float32),
#             "t0": torch.tensor([puff["t0"]], dtype=torch.float32),
#             "q": torch.tensor([puff["q"]], dtype=torch.float32),
#             "wind_speed": torch.tensor([puff["wind_speed"]], dtype=torch.float32),
#             "wind_direction": torch.tensor([puff["wind_direction"]], dtype=torch.float32)
#         }
#
#         # === Create sensor tensor (camera position) ===
#         sensor_tensor = {
#             "x": torch.tensor(camera_pos[0], dtype=torch.float32),
#             "y": torch.tensor(camera_pos[1], dtype=torch.float32),
#             "z": torch.tensor(camera_pos[2], dtype=torch.float32)
#         }
#
#         # === Use the same dispersion model as point sensor ===
#         c_ppb_tensor, _, valid_mask = gaussian_puff_concentration_torch(
#             puff_tensor_dict, sensor_tensor, current_time
#         )
#
#         # === Return concentration ===
#         if c_ppb_tensor.numel() > 0 and valid_mask[0].item():
#             return c_ppb_tensor[0].item()
#         else:
#             return 0.0
#
#     # def _calculate_pixel_concentration(self, puff, puff_pos, camera_pos, current_time):
#     #     """Calculate methane concentration at a pixel location."""
#     #     distance = np.linalg.norm(puff_pos - camera_pos)
#     #     age = current_time - puff["t0"]
#     #
#     #     if age <= 0 or distance <= 0:
#     #         return 0.0
#     #
#     #     # === Simple inverse distance relationship ===
#     #     base_concentration = puff["q_kg"] * 1000 / (distance * distance)
#     #
#     #     # === Apply wind dispersion ===
#     #     wind_factor = 1.0 / (1.0 + puff["wind_speed"] * age)
#     #
#     #     return base_concentration * wind_factor
#
#     def _add_concentration_to_image(self, image, pixel_x, pixel_y, concentration):
#         """Add concentration to image with spatial spreading."""
#         # === Apply Gaussian spreading around the pixel ===
#         spread_radius = 3
#         y_indices, x_indices = np.ogrid[-spread_radius:spread_radius + 1, -spread_radius:spread_radius + 1]
#
#         # === Create Gaussian kernel ===
#         sigma = spread_radius / 3
#         kernel = np.exp(-(x_indices * x_indices + y_indices * y_indices) / (2 * sigma * sigma))
#         kernel = kernel / kernel.sum()
#
#         # === Apply to image ===
#         img_height, img_width = image.shape
#         for dy in range(-spread_radius, spread_radius + 1):
#             for dx in range(-spread_radius, spread_radius + 1):
#                 py = pixel_y + dy
#                 px = pixel_x + dx
#
#                 if 0 <= py < img_height and 0 <= px < img_width:
#                     image[py, px] += concentration * kernel[dy + spread_radius, dx + spread_radius]
#
#     def _calculate_dynamic_path_lengths(self, concentration_image, camera_name):
#         """
#         Calculate dynamic path length for each pixel based on plume geometry and site dimensions.
#
#         Args:
#             concentration_image: 2D array of concentrations (ppb)
#             camera_name: Name of the camera
#
#         Returns:
#             2D array of path lengths (meters) for each pixel
#         """
#         img_height, img_width = concentration_image.shape
#         path_length_image = np.zeros((img_height, img_width), dtype=np.float32)
#
#         # Get camera info
#         site_name = camera_name.split('_')[0] + '_' + camera_name.split('_')[1]  # Extract site name
#         camera = next(cam for cam in self.imaging_sensors[site_name] if cam["name"] == camera_name)
#
#         camera_pos = np.array(camera["position"])
#         max_range = camera["detection_range"]
#
#         # Calculate path length for each pixel
#         for y in range(img_height):
#             for x in range(img_width):
#                 if concentration_image[y, x] > 0:  # Only calculate for pixels with methane
#                     # Convert pixel coordinates to world coordinates
#                     world_pos = self._pixel_to_world_with_distance([x, y], camera, max_range * 0.7)
#
#                     # Calculate distance from camera to this world position
#                     distance_to_pixel = np.linalg.norm(np.array(world_pos[:2]) - camera_pos[:2])
#
#                     # Estimate plume thickness based on distance and concentration
#                     # Closer pixels = thinner path, farther pixels = thicker path
#                     base_thickness = 10  # meters minimum thickness
#                     distance_factor = distance_to_pixel / 50.0  # Scale with distance
#                     concentration_factor = min(concentration_image[y, x] / 1.0, 3.0)  # More concentrated = thicker
#
#                     # Dynamic path length calculation
#                     path_length = base_thickness + (distance_factor * 15) + (concentration_factor * 5)
#                     path_length = min(path_length, 75)  # Cap at site dimension
#                     path_length_image[y, x] = path_length
#
#         return path_length_image
#
#     def _pixel_to_world_with_distance(self, pixel_coords, camera, assumed_distance):
#         """Convert pixel coordinates to world coordinates with specified distance."""
#         camera_pos = np.array(camera["position"])
#         camera_orientation = np.array(camera["orientation"])
#
#         img_width, img_height = camera["resolution"]
#         pixel_x, pixel_y = pixel_coords
#
#         # Calculate relative angle
#         fov_deg = camera["field_of_view"]
#         relative_angle_deg = (pixel_x - img_width / 2) * fov_deg / img_width
#
#         # Convert to world angle
#         world_angle = np.deg2rad(camera_orientation[2] + relative_angle_deg)
#
#         # Calculate world position
#         world_x = camera_pos[0] + assumed_distance * np.cos(world_angle)
#         world_y = camera_pos[1] + assumed_distance * np.sin(world_angle)
#         world_z = camera_pos[2]
#
#         return [world_x, world_y, world_z]
#
#     def _process_concentration_image(self, concentration_image, camera_name):
#         """Process concentration image to detect plumes."""
#         # === Apply threshold to create binary mask ===
#         # binary_mask = concentration_image > self.pixel_threshold_ppb_m
#
#         # # Convert ppb to ppb-m using estimated path length
#         # estimated_path_length = 20  # meters (typical plume thickness)
#         # concentration_ppb_m = concentration_image * estimated_path_length
#         # binary_mask = concentration_ppb_m > self.pixel_threshold_ppb_m
#
#         # Calculate dynamic path length for each pixel
#         path_length_image = self._calculate_dynamic_path_lengths(concentration_image, camera_name)
#
#         # Convert ppb to ppb-m using dynamic path lengths
#         concentration_ppb_m = concentration_image * path_length_image
#         binary_mask = concentration_ppb_m > self.pixel_threshold_ppb_m
#
#         # === Find connected components using scikit-image ===
#         labeled_image = measure.label(binary_mask, connectivity=2)
#         regions = measure.regionprops(labeled_image, intensity_image=concentration_image)
#
#         plume_regions = []
#
#         # === Filter detections by size ===
#         for region in regions:
#             area = region.area
#
#             if self.contour_min_area <= area <= self.contour_max_area:
#                 plume_region = {
#                     "id": self.plume_id_counter,
#                     "area": area,
#                     "centroid": region.centroid,
#                     "bbox": region.bbox,  # min_row, min_col, max_row, max_col
#                     "mask": (labeled_image == region.label),
#                     "max_concentration": region.max_intensity,
#                     "mean_concentration": region.mean_intensity,
#                     "camera": camera_name
#                 }
#
#                 plume_regions.append(plume_region)
#                 self.plume_id_counter += 1
#
#         return plume_regions
#
#     def _apply_temporal_filtering(self, site_name, camera_name, current_detections):
#         """Apply temporal filtering to reduce false positives."""
#         # === Add current detections to buffer ===
#         self.detection_buffer[site_name][camera_name].append(current_detections)
#
#         # === If we don't have enough history, return current detections ===
#         if len(self.detection_buffer[site_name][camera_name]) < self.temporal_smoothing_window:
#             return current_detections
#
#         # === Apply temporal correlation ===
#         filtered_detections = []
#
#         for detection in current_detections:
#             correlation_score = self._calculate_temporal_correlation(
#                 detection,
#                 self.detection_buffer[site_name][camera_name]
#             )
#
#             if correlation_score >= self.temporal_correlation_threshold:
#                 detection["temporal_correlation"] = correlation_score
#                 filtered_detections.append(detection)
#
#         return filtered_detections
#
#     def _calculate_temporal_correlation(self, current_detection, detection_history):
#         """Calculate temporal correlation score for a detection."""
#         current_centroid = np.array(current_detection["centroid"])
#         correlation_scores = []
#
#         # === Check correlation with previous timesteps ===
#         for prev_detections in detection_history:
#             best_match_score = 0.0
#
#             for prev_detection in prev_detections:
#                 # === Calculate spatial similarity ===
#                 prev_centroid = np.array(prev_detection["centroid"])
#                 distance = np.linalg.norm(current_centroid - prev_centroid)
#
#                 # === Normalize distance to [0, 1] similarity ===
#                 max_distance = np.linalg.norm(self.image_resolution) / 4
#                 spatial_similarity = max(0, 1 - distance / max_distance)
#
#                 # === Calculate size similarity ===
#                 size_ratio = min(current_detection["area"], prev_detection["area"]) / max(current_detection["area"],
#                                                                                           prev_detection["area"])
#
#                 # === Combined similarity score ===
#                 match_score = 0.7 * spatial_similarity + 0.3 * size_ratio
#                 best_match_score = max(best_match_score, match_score)
#
#             correlation_scores.append(best_match_score)
#
#         return np.mean(correlation_scores) if correlation_scores else 0.0
#
#     def _attribute_plumes_to_equipment(self, site_name, plume_detections):
#         """Attribute detected plumes to specific equipment."""
#         if not plume_detections:
#             return {}
#
#         site_obj = self.sitedict[site_name]["parameters"]
#         equipment_scores = defaultdict(float)
#
#         # === For each plume, find the most likely source equipment ===
#         for plume in plume_detections:
#             camera_name = plume["camera"]
#             camera = next(cam for cam in self.imaging_sensors[site_name] if cam["name"] == camera_name)
#
#             # === Convert plume centroid back to world coordinates ===
#             plume_world_pos = self._pixel_to_world(plume["centroid"], camera)
#
#             # === Find nearest equipment ===
#             min_distance = float('inf')
#             nearest_equipment = None
#
#             for comp_key, comp_data in site_obj.comp_dict.items():
#                 equipment_name = comp_data["equipment_name"]
#                 equipment_pos = comp_data["position"]
#
#                 # === Calculate distance from plume to equipment ===
#                 distance = np.linalg.norm(np.array(plume_world_pos[:2]) - np.array(equipment_pos[:2]))
#
#                 if distance < min_distance:
#                     min_distance = distance
#                     nearest_equipment = equipment_name
#
#             # === Score equipment based on plume characteristics ===
#             if nearest_equipment:
#                 # === Distance-based scoring ===
#                 distance_score = max(0, 1 - min_distance / 50)
#
#                 # === Concentration-based scoring ===
#                 concentration_score = min(1, plume["max_concentration"] / (self.pixel_threshold_ppb_m * 5))
#
#                 # === Size-based scoring ===
#                 size_score = min(1, plume["area"] / (self.contour_max_area * 0.1))
#
#                 # === Combined score ===
#                 total_score = 0.5 * distance_score + 0.3 * concentration_score + 0.2 * size_score
#                 equipment_scores[nearest_equipment] += total_score
#
#         # === Filter equipment with sufficient confidence ===
#         detected_equipment = {
#             equipment: score
#             for equipment, score in equipment_scores.items()
#             if score >= self.detection_confidence_threshold
#         }
#
#         return detected_equipment
#
#     def _pixel_to_world(self, pixel_coords, camera):
#         """Convert pixel coordinates back to world coordinates (approximate)."""
#         camera_pos = np.array(camera["position"])
#         camera_orientation = np.array(camera["orientation"])
#
#         img_width, img_height = camera["resolution"]
#         pixel_x, pixel_y = pixel_coords
#
#         # === Convert pixel to normalized coordinates ===
#         normalized_x = (pixel_x / img_width) * 2 - 1
#
#         # === Convert to world angle ===
#         fov_rad = np.deg2rad(camera["field_of_view"])
#         angle_offset = normalized_x * (fov_rad / 2)
#         world_angle = camera_orientation[2] + angle_offset
#
#         # === Assume average detection range ===
#         assumed_distance = camera["detection_range"] / 2
#
#         # === Calculate world position ===
#         world_x = camera_pos[0] + assumed_distance * np.cos(world_angle)
#         world_y = camera_pos[1] + assumed_distance * np.sin(world_angle)
#         world_z = camera_pos[2]
#
#         return [world_x, world_y, world_z]
#
#     def _save_plume_detection_data(self, site_name, current_time, plume_detections):
#         """Save detailed plume detection data for analysis."""
#         if not plume_detections:
#             return
#
#         plume_records = []
#         for plume in plume_detections:
#             record = {
#                 "timestep": int(current_time),
#                 "site_name": site_name,
#                 "camera_name": plume["camera"],
#                 "plume_id": plume["id"],
#                 "area_pixels": plume["area"],
#                 "centroid_x": plume["centroid"][1],  # Note: centroid is (row, col)
#                 "centroid_y": plume["centroid"][0],
#                 "bbox_min_row": plume["bbox"][0],
#                 "bbox_min_col": plume["bbox"][1],
#                 "bbox_max_row": plume["bbox"][2],
#                 "bbox_max_col": plume["bbox"][3],
#                 "max_concentration_ppb": plume["max_concentration"],
#                 "mean_concentration_ppb": plume["mean_concentration"],
#                 "temporal_correlation": plume.get("temporal_correlation", 0.0)
#             }
#             plume_records.append(record)
#
#         # === Store in batch data for efficient writing ===
#         self._batch_plume_data.extend(plume_records)
#
#     def _save_image_statistics(self, site_name, camera_name, current_time, concentration_image):
#         """Save image-level statistics for analysis."""
#         # === Calculate image statistics ===
#         total_pixels = concentration_image.size
#         pixels_above_threshold = np.sum(concentration_image > self.pixel_threshold_ppb_m)
#         max_concentration = np.max(concentration_image)
#         mean_concentration = np.mean(concentration_image)
#         std_concentration = np.std(concentration_image)
#
#         # === Calculate spatial distribution metrics ===
#         above_threshold_mask = concentration_image > self.pixel_threshold_ppb_m
#         if np.any(above_threshold_mask):
#             # Find center of mass for elevated pixels
#             from scipy import ndimage
#             center_of_mass = ndimage.center_of_mass(above_threshold_mask)
#         else:
#             center_of_mass = (0, 0)
#
#         image_stats = {
#             "timestep": int(current_time),
#             "site_name": site_name,
#             "camera_name": camera_name,
#             "total_pixels": total_pixels,
#             "pixels_above_threshold": pixels_above_threshold,
#             "coverage_fraction": pixels_above_threshold / total_pixels,
#             "max_concentration_ppb": max_concentration,
#             "mean_concentration_ppb": mean_concentration,
#             "std_concentration_ppb": std_concentration,
#             "center_of_mass_x": center_of_mass[1],
#             "center_of_mass_y": center_of_mass[0],
#                 "threshold_ppb_m": self.pixel_threshold_ppb_m
#         }
#
#         self.concentration_image_stats.append(image_stats)
#
#     def _save_camera_performance_data(self, site_name, camera_name, current_time,
#                                       raw_detections, filtered_detections):
#         """Save camera performance metrics."""
#         performance_record = {
#             "timestep": int(current_time),
#             "site_name": site_name,
#             "camera_name": camera_name,
#             "raw_detections": len(raw_detections),
#             "filtered_detections": len(filtered_detections),
#             "filtering_efficiency": 1 - (len(filtered_detections) / max(1, len(raw_detections))),
#             "detection_rate": len(filtered_detections) > 0,
#             "temporal_buffer_size": len(self.detection_buffer[site_name][camera_name])
#         }
#
#         self.camera_performance_log.append(performance_record)
#
#     def _export_imaging_coverage_data(self, site_name, current_time, plume_detections):
#         """Export temporal coverage data for imaging sensors."""
#         # === Calculate coverage metrics ===
#         total_cameras = len(self.imaging_sensors[site_name])
#         cameras_with_detections = len(set(plume["camera"] for plume in plume_detections))
#
#         # === Calculate spatial coverage ===
#         total_fov_area = sum(camera["coverage_area"]["area_m2"] for camera in self.imaging_sensors[site_name])
#
#         # === Calculate detection density ===
#         detection_density = len(plume_detections) / total_fov_area if total_fov_area > 0 else 0
#
#         coverage_record = {
#             "timestep": int(current_time),
#             "site_name": site_name,
#             "total_cameras": total_cameras,
#             "cameras_with_detections": cameras_with_detections,
#             "detection_coverage_fraction": cameras_with_detections / total_cameras if total_cameras > 0 else 0,
#             "total_plume_detections": len(plume_detections),
#             "total_fov_area_m2": total_fov_area,
#             "detection_density_per_m2": detection_density,
#             "max_plume_concentration": max((p["max_concentration"] for p in plume_detections), default=0),
#             "mean_plume_area": np.mean([p["area"] for p in plume_detections]) if plume_detections else 0
#         }
#
#         self._imaging_coverage_records.append(coverage_record)
#
#         # === Site-level temporal coverage (similar to point sensor) ===
#         temporal_coverage = len(plume_detections) > 0
#
#         site_coverage_record = {
#             "timestep": int(current_time),
#             "site_name": site_name,
#             "temporal_coverage": temporal_coverage,
#             "cameras_deployed": total_cameras,
#             "plume_detections": len(plume_detections),
#             "max_concentration_ppb": max((p["max_concentration"] for p in plume_detections), default=0)
#         }
#
#         self._site_coverage_records.append(site_coverage_record)
#
#     def _initialize_puff_tracking_parameters(self):
#         """Initialize puff tracking parameters for imaging sensors."""
#         self.site_puff_dt = {}
#
#         for site_name, site_data in self.sitedict.items():
#             site_obj = site_data["parameters"]
#
#             # === Calculate optimal puff time resolution ===
#             dmin = self._compute_dmin_per_site(site_obj, site_name)
#             wind_array = np.array(self.site_met_data[site_name]["wind_speed"])
#
#             # === More restrictive timing for imaging sensors ===
#             cms_dt = self.time.delta_t
#             u_90 = np.percentile(wind_array, 90)
#             geometric_dt = dmin / (4 * u_90)  # More restrictive than point sensors
#
#             # === Account for image processing time ===
#             processing_dt = self.time.delta_t / 2
#
#             puff_dt = min(cms_dt, geometric_dt, processing_dt)
#             self.site_puff_dt[site_name] = puff_dt
#
#             logger.info(f"[ImagingSensor] Site {site_name}: puff_dt={puff_dt:.4f} {self.time.time_unit}")
#
#     def _compute_dmin_per_site(self, site_obj, site_name):
#         """Compute minimum distance between cameras and components."""
#         min_distance = float("inf")
#         cameras = self.imaging_sensors.get(site_name, [])
#         components = site_obj.comp_dict.values()
#
#         for comp in components:
#             comp_pos = comp.get("position")
#             if comp_pos is None:
#                 continue
#
#             for camera in cameras:
#                 camera_pos = camera["position"]
#                 distance = np.linalg.norm(np.array(comp_pos[:2]) - np.array(camera_pos[:2]))
#                 if distance < min_distance:
#                     min_distance = distance
#
#         return min_distance
#
#     def detect_emissions(self, current_time, repair=None):
#         """Main detection routine for imaging sensors."""
#         logger.info(f"[ImagingSensor] Running imaging detection at t={current_time}")
#
#         # === Initialize results ===
#         detected_sites = []
#         detected_components = {}
#         detected_equipment = {}
#
#         # === Initialize puff tracking ===
#         if int(current_time) == 0:
#             self._initialize_puff_tracking_parameters()
#
#         # === Process each site ===
#         for site_name, site_data in self.sitedict.items():
#             site_obj = site_data["parameters"]
#
#             # === Generate puffs from emissions ===
#             self._create_puffs_from_emissions(site_name, site_obj, current_time)
#             self._expire_old_puffs(site_name, current_time)
#
#             # === Export puff snapshots for debugging ===
#             df_debug = pd.DataFrame(self.active_puffs[site_name])
#             if not df_debug.empty:
#                 self._export_puff_snapshot(df_debug, site_name, current_time, int(current_time))
#
#             # === Process each camera at this site ===
#             site_plume_detections = []
#
#             for camera in self.imaging_sensors[site_name]:
#                 camera_name = camera["name"]
#
#                 # === Generate concentration image ===
#                 concentration_image = self._generate_concentration_image(site_name, camera, current_time)
#
#                 # === Save image statistics ===
#                 self._save_image_statistics(site_name, camera_name, current_time, concentration_image)
#
#                 # === Process image to detect plumes ===
#                 raw_detections = self._process_concentration_image(concentration_image, camera_name)
#
#                 # === Apply temporal filtering ===
#                 filtered_detections = self._apply_temporal_filtering(site_name, camera_name, raw_detections)
#
#                 # === Save camera performance data ===
#                 self._save_camera_performance_data(site_name, camera_name, current_time,
#                                                    raw_detections, filtered_detections)
#
#                 # === Save plume detection data ===
#                 self._save_plume_detection_data(site_name, current_time, filtered_detections)
#
#                 site_plume_detections.extend(filtered_detections)
#
#                 # === Store current image for debugging ===
#                 if not hasattr(self, 'current_images'):
#                     self.current_images = {}
#                 self.current_images[f"{site_name}_{camera_name}"] = concentration_image
#
#             # === Site-level detection decision ===
#             if site_plume_detections:
#                 # === Attribute plumes to equipment ===
#                 equipment_attribution = self._attribute_plumes_to_equipment(site_name, site_plume_detections)
#
#                 if equipment_attribution:
#                     detected_sites.append(site_name)
#
#                     # === Track equipment attribution for persistence ===
#                     for equipment_name in equipment_attribution.keys():
#                         self.equipment_attribution_history[equipment_name].append(True)
#
#                     # === Convert equipment to component keys ===
#                     comp_keys = []
#                     for equipment_name in equipment_attribution.keys():
#                         for comp_key, comp_data in site_obj.comp_dict.items():
#                             if comp_data["equipment_name"] == equipment_name:
#                                 # === Check if component has active emission ===
#                                 active_emission = site_obj.emissions_df[
#                                     (site_obj.emissions_df["comp_key"] == comp_key) &
#                                     (site_obj.emissions_df["start_time"] <= current_time) &
#                                     (site_obj.emissions_df["end_time"] > current_time) &
#                                     (site_obj.emissions_df["repaired"] == False)
#                                     ]
#
#                                 if not active_emission.empty:
#                                     comp_keys.append(comp_key)
#
#                     if comp_keys:
#                         detected_components[site_name] = comp_keys
#                         detected_equipment[site_name] = list(equipment_attribution.keys())
#
#                 # === Update equipment that were not detected ===
#                 all_equipment_names = {
#                     comp["equipment_name"]
#                     for comp in site_obj.comp_dict.values()
#                 }
#
#                 for equipment_name in all_equipment_names:
#                     if equipment_name not in equipment_attribution:
#                         self.equipment_attribution_history[equipment_name].append(False)
#
#             # === Export temporal coverage data ===
#             self._export_imaging_coverage_data(site_name, current_time, site_plume_detections)
#
#         # === Track detected sites ===
#         if detected_sites:
#             self.site_detection_tracker[int(current_time)] = detected_sites
#
#         # === Save camera contributions ===
#         self.save_camera_contributions(current_time)
#
#         # === Export detection results ===
#         self._export_imaging_detection_results(detected_sites, detected_components, current_time)
#
#         logger.info(f"[ImagingSensor] Detection completed: {len(detected_sites)} sites, "
#                     f"{sum(len(comps) for comps in detected_components.values())} components")
#
#         return {
#             "detected_sites": detected_sites,
#             "detected_components": detected_components,
#             "detected_equipment": detected_equipment
#         }
#
#     def _export_imaging_detection_results(self, detected_sites, detected_components, current_time):
#         """Export detection results to CSV files."""
#         # === Export site-level detection summary ===
#         if detected_sites:
#             site_records = [{
#                 "timestep": int(current_time),
#                 "site_name": site_name,
#                 "detection_method": "imaging"
#             } for site_name in detected_sites]
#
#             output_dir = os.path.join(
#                 "PostSimulationDebugAndAnalysis",
#                 "imaging_detection_summary",
#                 f"{self.program_name}_imaging",
#                 f"MC_{self.mc_num}"
#             )
#             os.makedirs(output_dir, exist_ok=True)
#
#             df = pd.DataFrame(site_records)
#             df.to_csv(f"{output_dir}/site_detection_t{int(current_time)}.csv", index=False)
#
#             logger.info(f"[ImagingSensor] Exported detection summary for {len(detected_sites)} sites")
#
#         # === Export component-level detection details ===
#         if detected_components:
#             comp_records = []
#             for site_name, comp_keys in detected_components.items():
#                 for comp_key in comp_keys:
#                     site_obj = self.sitedict[site_name]["parameters"]
#                     comp_data = site_obj.comp_dict.get(comp_key, {})
#
#                     comp_records.append({
#                         "timestep": int(current_time),
#                         "site_name": site_name,
#                         "comp_key": comp_key,
#                         "equipment_name": comp_data.get("equipment_name", "unknown"),
#                         "position_x": comp_data.get("position", [0, 0, 0])[0],
#                         "position_y": comp_data.get("position", [0, 0, 0])[1],
#                         "position_z": comp_data.get("position", [0, 0, 0])[2],
#                         "detection_method": "imaging"
#                     })
#
#             if comp_records:
#                 output_dir = os.path.join(
#                     "PostSimulationDebugAndAnalysis",
#                     "imaging_component_detection",
#                     f"{self.program_name}_imaging",
#                     f"MC_{self.mc_num}"
#                 )
#                 os.makedirs(output_dir, exist_ok=True)
#
#                 df = pd.DataFrame(comp_records)
#                 df.to_csv(f"{output_dir}/component_detection_t{int(current_time)}.csv", index=False)
#
#                 logger.info(f"[ImagingSensor] Exported component detection details for {len(comp_records)} components")
#
#     def save_equipment_sensor_positions(self):
#         """Export equipment and camera positions to CSV for spatial analysis."""
#         logger.info(
#             f"[ImagingSensor.save_equipment_sensor_positions] Exporting spatial layout for program '{self.program_name}', MC {self.mc_num}")
#
#         position_records = []
#
#         for site_name, site_data in self.sitedict.items():
#             site_obj = site_data["parameters"]
#
#             # === Validate and unpack site dimensions ===
#             site_dims = site_data["site_dimensions"]
#             assert isinstance(site_dims, tuple) and len(site_dims) == 2, \
#                 f"[ImagingSensor.save_equipment_sensor_positions] site_dimensions must be a (width, height) tuple, got: {site_dims}"
#             site_width, site_height = site_dims
#
#             # === Export equipment positions ===
#             if hasattr(site_obj, 'comp_dict') and site_obj.comp_dict:
#                 for comp_key, comp_data in site_obj.comp_dict.items():
#                     position = comp_data.get("position", [0, 0, 0])
#                     equipment_name = comp_data.get("equipment_name", "unknown")
#                     comp_type = comp_data.get("type", "unknown")
#
#                     position_records.append({
#                         "site_name": site_name,
#                         "site_width": site_width,
#                         "site_height": site_height,
#                         "object_type": "equipment",
#                         "object_name": equipment_name,
#                         "component_key": comp_key,
#                         "component_type": comp_type,
#                         "x_coord": position[0],
#                         "y_coord": position[1],
#                         "z_coord": position[2],
#                         "camera_id": None,
#                         "field_of_view_deg": None,
#                         "detection_range_m": None,
#                         "coverage_area_m2": None
#                     })
#
#             # === Export camera positions ===
#             cameras = self.imaging_sensors.get(site_name, [])
#             for camera_idx, camera in enumerate(cameras):
#                 camera_id = f"C{camera_idx + 1}"
#
#                 position_records.append({
#                     "site_name": site_name,
#                     "site_width": site_width,
#                     "site_height": site_height,
#                     "object_type": "camera",
#                     "object_name": camera["name"],
#                     "component_key": None,
#                     "component_type": "imaging_sensor",
#                     "x_coord": camera["position"][0],
#                     "y_coord": camera["position"][1],
#                     "z_coord": camera["position"][2],
#                     "camera_id": camera_id,
#                     "field_of_view_deg": camera["field_of_view"],
#                     "detection_range_m": camera["detection_range"],
#                     "coverage_area_m2": camera["coverage_area"]["area_m2"]
#                 })
#
#         # === Create output directory ===
#         output_dir = os.path.join(
#             "PostSimulationDebugAndAnalysis",
#             "spatial_layout",
#             f"{self.program_name}_imaging_MC_{self.mc_num}"
#         )
#         os.makedirs(output_dir, exist_ok=True)
#
#         # === Save to CSV ===
#         df = pd.DataFrame(position_records)
#         filename = f"equipment_camera_positions_MC_{self.mc_num}.csv"
#         filepath = os.path.join(output_dir, filename)
#         df.to_csv(filepath, index=False)
#
#         logger.info(
#             f"[ImagingSensor.save_equipment_sensor_positions] Saved {len(position_records)} position records to {filepath}")
#
#     def save_debug_images(self, current_time, output_dir):
#         """Save concentration images for debugging and visualization."""
#         if not hasattr(self, 'current_images'):
#             return
#
#         debug_dir = os.path.join(output_dir, "debug_images", f"MC_{self.mc_num}", f"t_{int(current_time)}")
#         os.makedirs(debug_dir, exist_ok=True)
#
#         for image_name, concentration_image in self.current_images.items():
#             # === Normalize image for visualization ===
#             if concentration_image.max() > 0:
#                 normalized_image = (concentration_image / concentration_image.max() * 255).astype(np.uint8)
#             else:
#                 normalized_image = np.zeros_like(concentration_image, dtype=np.uint8)
#
#             # === Save as numpy array ===
#             filename = f"{image_name}_concentration.npy"
#             filepath = os.path.join(debug_dir, filename)
#             np.save(filepath, concentration_image)
#
#             # === Also save normalized version for easy viewing ===
#             norm_filename = f"{image_name}_normalized.npy"
#             norm_filepath = os.path.join(debug_dir, norm_filename)
#             np.save(norm_filepath, normalized_image)
#
#         logger.info(f"[ImagingSensor] Saved {len(self.current_images)} debug images to {debug_dir}")
#
#     def write_batch_debug_data(self):
#         """Write all collected debug data efficiently at simulation end."""
#         logger.info(f"[ImagingSensor.write_batch_debug_data] Writing batch debug data for MC {self.mc_num}")
#
#         # === Write plume detection data ===
#         if self._batch_plume_data:
#             plume_df = pd.DataFrame(self._batch_plume_data)
#             output_dir = f"PostSimulationDebugAndAnalysis/imaging_plume_detections/{self.program_name}_imaging/MC_{self.mc_num}"
#             os.makedirs(output_dir, exist_ok=True)
#
#             plume_df.to_csv(f"{output_dir}/plume_detections_MC_{self.mc_num}.csv", index=False)
#             logger.info(f"[ImagingSensor.write_batch_debug_data] Saved {len(plume_df)} plume detection records")
#
#         # === Write image statistics ===
#         if self.concentration_image_stats:
#             image_df = pd.DataFrame(self.concentration_image_stats)
#             output_dir = f"PostSimulationDebugAndAnalysis/imaging_statistics/{self.program_name}_imaging/MC_{self.mc_num}"
#             os.makedirs(output_dir, exist_ok=True)
#
#             image_df.to_csv(f"{output_dir}/image_statistics_MC_{self.mc_num}.csv", index=False)
#             logger.info(f"[ImagingSensor.write_batch_debug_data] Saved {len(image_df)} image statistics records")
#
#         # === Write camera performance data ===
#         if self.camera_performance_log:
#             perf_df = pd.DataFrame(self.camera_performance_log)
#             output_dir = f"PostSimulationDebugAndAnalysis/camera_performance/{self.program_name}_imaging/MC_{self.mc_num}"
#             os.makedirs(output_dir, exist_ok=True)
#
#             perf_df.to_csv(f"{output_dir}/camera_performance_MC_{self.mc_num}.csv", index=False)
#             logger.info(f"[ImagingSensor.write_batch_debug_data] Saved {len(perf_df)} camera performance records")
#
#         # === Write temporal coverage data ===
#         if self._imaging_coverage_records:
#             coverage_df = pd.DataFrame(self._imaging_coverage_records)
#             output_dir = f"PostSimulationDebugAndAnalysis/imaging_temporal_coverage/{self.program_name}_imaging/MC_{self.mc_num}"
#             os.makedirs(output_dir, exist_ok=True)
#
#             coverage_df.to_csv(f"{output_dir}/temporal_coverage_MC_{self.mc_num}.csv", index=False)
#             logger.info(f"[ImagingSensor.write_batch_debug_data] Saved {len(coverage_df)} temporal coverage records")
#
#         # === Write site coverage data ===
#         if self._site_coverage_records:
#             site_df = pd.DataFrame(self._site_coverage_records)
#             output_dir = f"PostSimulationDebugAndAnalysis/imaging_site_coverage/{self.program_name}_imaging/MC_{self.mc_num}"
#             os.makedirs(output_dir, exist_ok=True)
#
#             site_df.to_csv(f"{output_dir}/site_coverage_MC_{self.mc_num}.csv", index=False)
#             logger.info(f"[ImagingSensor.write_batch_debug_data] Saved {len(site_df)} site coverage records")
#
#     def _export_time_to_detection_summary(self):
#         """Export time-to-detection summary for imaging sensor equipment."""
#         logger.info("[ImagingSensor._export_time_to_detection_summary] Exporting time to detection summary")
#
#         records = []
#
#         for site_name, site_data in self.sitedict.items():
#             emissions_df = site_data["parameters"].emissions_df
#
#             # === Loop through equipment that achieved persistent detections ===
#             for equipment, persistent_time in self.equipment_persistent_timestep.items():
#                 comp_df = emissions_df[emissions_df["equipment_name"] == equipment]
#
#                 if comp_df.empty:
#                     continue
#
#                 # === Get the first emitting component ===
#                 first_idx = comp_df["start_time"].idxmin()
#                 first_comp_row = comp_df.loc[first_idx]
#
#                 first_comp_key = first_comp_row["comp_key"]
#                 first_start_time = first_comp_row["start_time"]
#
#                 if persistent_time >= first_start_time:
#                     time_to_detect = persistent_time - first_start_time
#
#                     persistent_time = int(persistent_time)
#                     attribution_window = list(
#                         range(persistent_time - self.persistence_window_seconds + 1, persistent_time + 1))
#
#                     records.append({
#                         "site": site_name,
#                         "equipment": equipment,
#                         "first_contributing_component": first_comp_key,
#                         "component_start_time": first_start_time,
#                         "equipment_selected_time": persistent_time,
#                         "time_to_detection_seconds": int(time_to_detect),
#                         "attribution_window": attribution_window,
#                         "attribution_count": len(attribution_window),
#                         "persistence_window_seconds": self.persistence_window_seconds,
#                         "detection_method": "imaging"
#                     })
#
#         # === Export ===
#         if records:
#             df = pd.DataFrame(records)
#             output_dir = os.path.join(
#                 "PostSimulationDebugAndAnalysis",
#                 "imaging_time_to_detection",
#                 f"{self.program_name}_imaging",
#                 f"MC_{self.mc_num}"
#             )
#             os.makedirs(output_dir, exist_ok=True)
#             df.to_csv(os.path.join(output_dir, "time_to_detection.csv"), index=False)
#             logger.info(
#                 f"[ImagingSensor._export_time_to_detection_summary] Exported time to detection for {len(df)} equipment detections")
#
#     def detect(self, time, gas_field=None, emissions=None, site_met_data=None, current_time_step=None, repair=None):
#         """Main detection interface (required for framework compatibility)."""
#         logger.info(f"[ImagingSensor.detect] Starting imaging detection at time step {current_time_step}")
#
#         # === Handle time parameter ===
#         if current_time_step is None:
#             if hasattr(time, 'current_time'):
#                 current_time_step = time.current_time
#             else:
#                 current_time_step = time
#
#         # === Update references ===
#         if gas_field is not None:
#             self.gas_field = gas_field
#
#         if site_met_data is not None:
#             self.site_met_data = site_met_data
#
#         if emissions is not None and isinstance(emissions, pd.DataFrame):
#             self.emissions_df = emissions
#
#         # === Store repair object ===
#         if repair is not None:
#             self.repair = repair
#
#         # === Run detection ===
#         return self.detect_emissions(current_time_step, repair=repair)
#
#     def action(self, results=None, time=None, current_time_step=None, emit_inds=None, site_met_data=None):
#         """Take action based on detection results."""
#         logger.info(f"[ImagingSensor.action] Taking action at time step {current_time_step}")
#
#         # === Update meteorological data ===
#         if site_met_data is not None:
#             self.site_met_data = site_met_data
#
#         # === Handle time parameter ===
#         if current_time_step is None and time is not None:
#             current_time_step = time.current_time if hasattr(time, 'current_time') else time
#
#         # === Perform detection if no results provided ===
#         if results is None:
#             results = self.detect(
#                 time=time,
#                 gas_field=self.gas_field,
#                 site_met_data=site_met_data,
#                 current_time_step=current_time_step
#             )
#
#         # === Process detection results ===
#         detected_sites = results.get('detected_sites', [])
#         detected_components = results.get('detected_components', {})
#
#         logger.info(f"[ImagingSensor.action] Processing {len(detected_sites)} detected sites")
#
#         # === Schedule repairs with persistence checking ===
#         if emit_inds and self.dispatch_object is not None:
#             logger.info(f"[ImagingSensor.action] Starting repair dispatch for {len(emit_inds)} components")
#
#             for comp_key in emit_inds:
#                 repair_attempted = False
#
#                 for site_name, site_data in self.sitedict.items():
#                     site_obj = site_data["parameters"]
#                     site_df = site_obj.emissions_df
#                     match = site_df[site_df["comp_key"] == comp_key]
#
#                     if match.empty:
#                         continue
#
#                     row = match.iloc[0]
#                     equipment_name = row["equipment_name"]
#
#                     # === Equipment-level persistence check ===
#                     equip_history = self.equipment_attribution_history.get(equipment_name, deque())
#                     required_timesteps = max(1, int(self.persistence_window_seconds / self.time.delta_t))
#                     is_persistent = equip_history.count(True) >= required_timesteps
#
#                     if is_persistent and equipment_name not in self.equipment_persistent_timestep:
#                         self.equipment_persistent_timestep[equipment_name] = current_time_step
#
#                     logger.info(f"[ImagingSensor.action] Equipment persistence check: {equipment_name}, "
#                                 f"history={list(equip_history)}, persistent={is_persistent}")
#
#                     if not is_persistent:
#                         logger.warning(
#                             f"[ImagingSensor.action] Skipping {comp_key} - Equipment '{equipment_name}' lacks persistent attribution")
#                         break
#
#                     # === Check if component is eligible for repair ===
#                     is_active = row["start_time"] <= current_time_step < row["end_time"]
#                     is_repaired = row["repaired"]
#                     site_puffs = self.active_puffs.get(site_name, [])
#                     has_puffs = any(puff.get("comp_key") == comp_key for puff in site_puffs)
#
#                     if not (is_active and not is_repaired and has_puffs):
#                         logger.warning(f"[ImagingSensor.action] Skipping {comp_key} - Not eligible for repair")
#                         break
#
#                     # === Schedule repair ===
#                     emission_idx = match.index[0]
#                     try:
#                         repaired = self.dispatch_object.repair_emission_by_index(
#                             site_key=site_name,
#                             emission_idx=emission_idx,
#                             current_time=current_time_step
#                         )
#                         logger.info(f"[ImagingSensor.action] Repair scheduled for {comp_key}: {repaired}")
#                         repair_attempted = True
#                     except Exception as e:
#                         logger.error(f"[ImagingSensor.action] Error repairing {comp_key}: {e}")
#                     break
#
#                 if not repair_attempted:
#                     logger.warning(f"[ImagingSensor.action] No repair attempted for {comp_key}")
#
#         # === Export debug images if requested ===
#         if hasattr(self, 'current_images') and self.current_images:
#             debug_dir = os.path.join(
#                 "PostSimulationDebugAndAnalysis",
#                 "imaging_debug",
#                 f"{self.program_name}_imaging"
#             )
#             self.save_debug_images(current_time_step, debug_dir)
#
#         logger.info(f"[ImagingSensor.action] Action completed at time step {current_time_step}")
#
#         return {}
#
#     def finalize_simulation(self):
#         """Finalize simulation and export summary data."""
#         logger.info(f"[ImagingSensor] Finalizing simulation for MC {self.mc_num}")
#
#         # === Export spatial coverage summary ===
#         self.export_spatial_coverage_summary()
#
#         # === Export time to detection summary ===
#         self._export_time_to_detection_summary()
#
#         # === Write all batch debug data ===
#         self.write_batch_debug_data()
#
#         # === Export equipment and camera positions ===
#         self.save_equipment_sensor_positions()
#
#         # === Clear memory ===
#         self.clear_debug_data()
#
#         logger.info(f"[ImagingSensor] Simulation finalized for MC {self.mc_num}")
#
#     def export_spatial_coverage_summary(self):
#         """Export spatial coverage summary for all cameras."""
#         coverage_summary = []
#
#         for site_name, cameras in self.imaging_sensors.items():
#             site_total_area = 0
#             site_camera_count = len(cameras)
#
#             for camera in cameras:
#                 coverage_area = camera["coverage_area"]
#
#                 coverage_summary.append({
#                     "site_name": site_name,
#                     "camera_name": camera["name"],
#                     "position_x": camera["position"][0],
#                     "position_y": camera["position"][1],
#                     "position_z": camera["position"][2],
#                     "field_of_view_degrees": camera["field_of_view"],
#                     "detection_range_m": camera["detection_range"],
#                     "coverage_area_m2": coverage_area["area_m2"],
#                     "fov_vertices": str(coverage_area["vertices"])
#                 })
#
#                 site_total_area += coverage_area["area_m2"]
#
#             # === Add site summary ===
#             coverage_summary.append({
#                 "site_name": site_name,
#                 "camera_name": "SITE_TOTAL",
#                 "position_x": None,
#                 "position_y": None,
#                 "position_z": None,
#                 "field_of_view_degrees": None,
#                 "detection_range_m": None,
#                 "coverage_area_m2": site_total_area,
#                 "fov_vertices": None
#             })
#
#         # === Export to CSV ===
#         output_dir = os.path.join(
#             "PostSimulationDebugAndAnalysis",
#             "imaging_spatial_coverage",
#             f"{self.program_name}_imaging",
#             f"MC_{self.mc_num}"
#         )
#         os.makedirs(output_dir, exist_ok=True)
#
#         df = pd.DataFrame(coverage_summary)
#         df.to_csv(f"{output_dir}/spatial_coverage_summary.csv", index=False)
#
#         logger.info(f"[ImagingSensor] Exported spatial coverage summary for {len(self.imaging_sensors)} sites")
#
#     def save_site_detection_summary(self, total_timesteps):
#         """Summarize how often each site was detected across all timesteps."""
#         logger.info("[ImagingSensor.save_site_detection_summary] Computing site-level temporal coverage summary")
#
#         site_counts = defaultdict(int)
#
#         # === Count how many times each site was detected ===
#         for timestep, site_list in self.site_detection_tracker.items():
#             for site in site_list:
#                 site_counts[site] += 1
#
#         rows = []
#         for site, count in site_counts.items():
#             fraction = count / total_timesteps
#             rows.append({
#                 "site_name": site,
#                 "detection_count": count,
#                 "total_timesteps": total_timesteps,
#                 "temporal_coverage": round(fraction, 4),
#                 "detection_method": "imaging"
#             })
#
#         if not rows:
#             logger.warning("[ImagingSensor.save_site_detection_summary] No site detections were recorded")
#             return
#
#         output_dir = os.path.join(
#             "PostSimulationDebugAndAnalysis",
#             "imaging_site_temporal_coverage",
#             f"{self.program_name}_imaging",
#             f"MC_{self.mc_num}"
#         )
#         os.makedirs(output_dir, exist_ok=True)
#
#         out_path = os.path.join(output_dir, "site_detection_summary.csv")
#         pd.DataFrame(rows).to_csv(out_path, index=False)
#
#         logger.info(f"[ImagingSensor.save_site_detection_summary] Site detection summary saved to: {out_path}")
#
#     def export_plume_trajectory_analysis(self):
#         """Export analysis of plume trajectories and movement patterns."""
#         if not self._batch_plume_data:
#             logger.warning("[ImagingSensor.export_plume_trajectory_analysis] No plume data available")
#             return
#
#         # === Convert to DataFrame for analysis ===
#         df = pd.DataFrame(self._batch_plume_data)
#
#         # === Group by plume ID to track trajectories ===
#         trajectory_analysis = []
#
#         for plume_id, group in df.groupby('plume_id'):
#             if len(group) < 2:
#                 continue  # Need at least 2 points for trajectory
#
#             # === Calculate trajectory metrics ===
#             start_time = group['timestep'].min()
#             end_time = group['timestep'].max()
#             duration = end_time - start_time
#
#             # === Calculate movement ===
#             start_pos = group.iloc[0]
#             end_pos = group.iloc[-1]
#
#             displacement_x = end_pos['centroid_x'] - start_pos['centroid_x']
#             displacement_y = end_pos['centroid_y'] - start_pos['centroid_y']
#             total_displacement = np.sqrt(displacement_x ** 2 + displacement_y ** 2)
#
#             # === Calculate average size and concentration ===
#             avg_area = group['area_pixels'].mean()
#             max_concentration = group['max_concentration_ppb'].max()
#             avg_concentration = group['mean_concentration_ppb'].mean()
#
#             trajectory_analysis.append({
#                 "plume_id": plume_id,
#                 "site_name": group.iloc[0]['site_name'],
#                 "camera_name": group.iloc[0]['camera_name'],
#                 "start_time": start_time,
#                 "end_time": end_time,
#                 "duration_timesteps": duration,
#                 "start_x": start_pos['centroid_x'],
#                 "start_y": start_pos['centroid_y'],
#                 "end_x": end_pos['centroid_x'],
#                 "end_y": end_pos['centroid_y'],
#                 "displacement_x": displacement_x,
#                 "displacement_y": displacement_y,
#                 "total_displacement_pixels": total_displacement,
#                 "avg_area_pixels": avg_area,
#                 "max_concentration_ppb": max_concentration,
#                 "avg_concentration_ppb": avg_concentration,
#                 "temporal_correlation_avg": group['temporal_correlation'].mean()
#             })
#
#         if trajectory_analysis:
#             output_dir = os.path.join(
#                 "PostSimulationDebugAndAnalysis",
#                 "plume_trajectory_analysis",
#                 f"{self.program_name}_imaging",
#                 f"MC_{self.mc_num}"
#             )
#             os.makedirs(output_dir, exist_ok=True)
#
#             traj_df = pd.DataFrame(trajectory_analysis)
#             traj_df.to_csv(f"{output_dir}/plume_trajectories_MC_{self.mc_num}.csv", index=False)
#
#             logger.info(
#                 f"[ImagingSensor.export_plume_trajectory_analysis] Exported {len(trajectory_analysis)} plume trajectories")
#
#     def export_detection_efficiency_analysis(self):
#         """Export analysis of detection efficiency metrics."""
#         if not self.camera_performance_log:
#             logger.warning("[ImagingSensor.export_detection_efficiency_analysis] No camera performance data available")
#             return
#
#         # === Convert to DataFrame ===
#         df = pd.DataFrame(self.camera_performance_log)
#
#         # === Calculate efficiency metrics ===
#         efficiency_summary = []
#
#         for (site_name, camera_name), group in df.groupby(['site_name', 'camera_name']):
#             total_timesteps = len(group)
#             timesteps_with_detections = group['detection_rate'].sum()
#             avg_filtering_efficiency = group['filtering_efficiency'].mean()
#             avg_raw_detections = group['raw_detections'].mean()
#             avg_filtered_detections = group['filtered_detections'].mean()
#
#             efficiency_summary.append({
#                 "site_name": site_name,
#                 "camera_name": camera_name,
#                 "total_timesteps": total_timesteps,
#                 "timesteps_with_detections": timesteps_with_detections,
#                 "detection_rate": timesteps_with_detections / total_timesteps,
#                 "avg_filtering_efficiency": avg_filtering_efficiency,
#                 "avg_raw_detections_per_timestep": avg_raw_detections,
#                 "avg_filtered_detections_per_timestep": avg_filtered_detections,
#                 "false_positive_reduction": avg_filtering_efficiency
#             })
#
#         if efficiency_summary:
#             output_dir = os.path.join(
#                 "PostSimulationDebugAndAnalysis",
#                 "detection_efficiency_analysis",
#                 f"{self.program_name}_imaging",
#                 f"MC_{self.mc_num}"
#             )
#             os.makedirs(output_dir, exist_ok=True)
#
#             eff_df = pd.DataFrame(efficiency_summary)
#             eff_df.to_csv(f"{output_dir}/detection_efficiency_MC_{self.mc_num}.csv", index=False)
#
#             logger.info(f"[ImagingSensor.export_detection_efficiency_analysis] Exported detection efficiency analysis")
#
#     def _export_puff_snapshot(self, df_debug, site_name, current_time_min, rounded_time_min):
#         """
#         Saves the current snapshot of all active puffs at a site to CSV.
#         """
#         logger.debug(f"[export_puff_snapshot] Writing puff snapshot for site={site_name} at t={current_time_min} min")
#
#         df_debug["snapshot_time_min"] = current_time_min + 1
#         df_debug["puff_age_sec"] = df_debug.get("puff_age_seconds", np.nan)
#         df_debug["site"] = site_name
#         df_debug.drop(columns=["puff_age_seconds"], inplace=True, errors="ignore")
#         df_debug["puff_start_time"] = df_debug.get("t0", np.nan)
#         df_debug.sort_values(by="puff_start_time", inplace=True)
#
#         debug_dir = f"PostSimulationDebugAndAnalysis/debug_puffs/{self.program_name}_imaging/MC_{self.mc_num}"
#         os.makedirs(debug_dir, exist_ok=True)
#
#         file_path = f"{debug_dir}/debug_puffs_t{rounded_time_min + 1}_{site_name}.csv"
#         df_debug.to_csv(file_path, index=False)
#
#         logger.info(f"[export_puff_snapshot] 🧪 Exported {len(df_debug)} puffs to: {file_path}")
#
#     def export_concentration_heatmap_data(self):
#         """Export concentration data for creating spatial heatmaps."""
#         if not self.concentration_image_stats:
#             logger.warning("[ImagingSensor.export_concentration_heatmap_data] No concentration image data available")
#             return
#
#         # === Convert to DataFrame ===
#         df = pd.DataFrame(self.concentration_image_stats)
#
#         # === Group by site and camera for heatmap data ===
#         heatmap_summary = []
#
#         for (site_name, camera_name), group in df.groupby(['site_name', 'camera_name']):
#             # === Calculate spatial distribution metrics ===
#             avg_coverage_fraction = group['coverage_fraction'].mean()
#             max_coverage_fraction = group['coverage_fraction'].max()
#             avg_max_concentration = group['max_concentration_ppb'].mean()
#             peak_concentration = group['max_concentration_ppb'].max()
#
#             # === Calculate center of mass statistics ===
#             avg_center_x = group['center_of_mass_x'].mean()
#             avg_center_y = group['center_of_mass_y'].mean()
#             center_x_std = group['center_of_mass_x'].std()
#             center_y_std = group['center_of_mass_y'].std()
#
#             heatmap_summary.append({
#                 "site_name": site_name,
#                 "camera_name": camera_name,
#                 "total_timesteps": len(group),
#                 "avg_coverage_fraction": avg_coverage_fraction,
#                 "max_coverage_fraction": max_coverage_fraction,
#                 "avg_max_concentration_ppb": avg_max_concentration,
#                 "peak_concentration_ppb": peak_concentration,
#                 "avg_center_of_mass_x": avg_center_x,
#                 "avg_center_of_mass_y": avg_center_y,
#                 "center_of_mass_x_std": center_x_std,
#                 "center_of_mass_y_std": center_y_std,
#                 "spatial_variability": np.sqrt(center_x_std ** 2 + center_y_std ** 2) if not pd.isna(
#                     center_x_std) else 0
#             })
#
#         if heatmap_summary:
#             output_dir = os.path.join(
#                 "PostSimulationDebugAndAnalysis",
#                 "concentration_heatmap_data",
#                 f"{self.program_name}_imaging",
#                 f"MC_{self.mc_num}"
#             )
#             os.makedirs(output_dir, exist_ok=True)
#
#             heatmap_df = pd.DataFrame(heatmap_summary)
#             heatmap_df.to_csv(f"{output_dir}/concentration_heatmap_summary_MC_{self.mc_num}.csv", index=False)
#
#             logger.info(f"[ImagingSensor.export_concentration_heatmap_data] Exported concentration heatmap data")
#
#     def clear_debug_data(self):
#         """Clear collected debug data to free memory."""
#         attrs_to_clear = [
#             '_batch_plume_data', '_batch_image_data', '_imaging_coverage_records',
#             '_site_coverage_records', '_equipment_coverage_records', 'concentration_image_stats',
#             'camera_performance_log', 'current_images'
#         ]
#
#         for attr in attrs_to_clear:
#             if hasattr(self, attr):
#                 delattr(self, attr)
#
#         logger.info(f"[ImagingSensor.clear_debug_data] Cleared debug data for MC {self.mc_num}")
#
#
# # === Additional utility functions for imaging sensor analysis ===
#
# def create_imaging_sensor_config(camera_positions, detection_params):
#     """Create a configuration dictionary for imaging sensors."""
#     config = {
#         "camera_count": len(camera_positions),
#         "sensor_positions": camera_positions,
#         "camera_orientations": [[0, 0, 0]] * len(camera_positions),
#         "image_resolution": [640, 480],
#         "field_of_view": 60,
#         "detection_range": 100,
#         "pixel_threshold_ppb": 10.0,
#         "plume_area_threshold": 50,
#         "detection_confidence_threshold": 0.7,
#         "gaussian_blur_kernel": 5,
#         "morphological_kernel_size": 3,
#         "temporal_smoothing_window": 3,
#         "ophrs": {"begin": 0, "end": 24},
#         "op_envelope": {
#             "wind_speed": {"min": 0, "max": 20},
#             "temperature": {"min": -40, "max": 60}
#         }
#     }
#
#     config.update(detection_params)
#     return config
#
#
# def analyze_imaging_detection_results(results_dir, mc_num, program_name):
#     """
#     Analyze imaging detection results from post-simulation data.
#
#     Args:
#         results_dir: Directory containing simulation results
#         mc_num: Monte Carlo iteration number
#         program_name: Name of the LDAR program
#
#     Returns:
#         dict: Analysis summary
#     """
#
#     analysis = {
#         "temporal_coverage": None,
#         "detection_efficiency": None,
#         "plume_statistics": None,
#         "camera_performance": None,
#         "spatial_coverage": None
#     }
#
#     base_path = os.path.join(results_dir, "PostSimulationDebugAndAnalysis")
#
#     # === Load temporal coverage data ===
#     coverage_path = f"{base_path}/imaging_temporal_coverage/{program_name}_imaging/MC_{mc_num}/temporal_coverage_MC_{mc_num}.csv"
#     if os.path.exists(coverage_path):
#         coverage_df = pd.read_csv(coverage_path)
#         analysis["temporal_coverage"] = {
#             "mean_detection_coverage": coverage_df['detection_coverage_fraction'].mean(),
#             "peak_detection_density": coverage_df['detection_density_per_m2'].max(),
#             "total_detections": coverage_df['total_plume_detections'].sum()
#         }
#
#     # === Load plume detection data ===
#     plume_path = f"{base_path}/imaging_plume_detections/{program_name}_imaging/MC_{mc_num}/plume_detections_MC_{mc_num}.csv"
#     if os.path.exists(plume_path):
#         plume_df = pd.read_csv(plume_path)
#         analysis["plume_statistics"] = {
#             "total_plumes_detected": len(plume_df),
#             "avg_plume_area": plume_df['area_pixels'].mean(),
#             "max_concentration": plume_df['max_concentration_ppb'].max(),
#             "avg_temporal_correlation": plume_df['temporal_correlation'].mean()
#         }
#
#     # === Load camera performance data ===
#     perf_path = f"{base_path}/camera_performance/{program_name}_imaging/MC_{mc_num}/camera_performance_MC_{mc_num}.csv"
#     if os.path.exists(perf_path):
#         perf_df = pd.read_csv(perf_path)
#         analysis["camera_performance"] = {
#             "avg_detection_rate": perf_df['detection_rate'].mean(),
#             "avg_filtering_efficiency": perf_df['filtering_efficiency'].mean(),
#             "false_positive_reduction": 1 - (
#                         perf_df['filtered_detections'].sum() / max(1, perf_df['raw_detections'].sum()))
#         }
#
#     # === Load spatial coverage data ===
#     spatial_path = f"{base_path}/imaging_spatial_coverage/{program_name}_imaging/MC_{mc_num}/spatial_coverage_summary.csv"
#     if os.path.exists(spatial_path):
#         spatial_df = pd.read_csv(spatial_path)
#         site_totals = spatial_df[spatial_df['camera_name'] == 'SITE_TOTAL']
#         analysis["spatial_coverage"] = {
#             "total_coverage_area_m2": site_totals['coverage_area_m2'].sum(),
#             "avg_detection_range_m": spatial_df[spatial_df['camera_name'] != 'SITE_TOTAL']['detection_range_m'].mean(),
#             "total_cameras": len(spatial_df[spatial_df['camera_name'] != 'SITE_TOTAL'])
#         }
#
#     return analysis
#
#
# def compare_imaging_vs_point_sensors(imaging_results, point_results):
#     """
#     Compare imaging sensor performance against point sensor performance.
#
#     Args:
#         imaging_results: Analysis results from imaging sensors
#         point_results: Analysis results from point sensors
#
#     Returns:
#         dict: Comparison metrics
#     """
#     comparison = {
#         "detection_coverage_ratio": None,
#         "false_positive_comparison": None,
#         "spatial_coverage_comparison": None,
#         "temporal_response_comparison": None
#     }
#
#     # === Detection coverage comparison ===
#     if (imaging_results.get("temporal_coverage") and
#             point_results.get("temporal_coverage")):
#         imaging_coverage = imaging_results["temporal_coverage"]["mean_detection_coverage"]
#         point_coverage = point_results["temporal_coverage"]["mean_detection_coverage"]
#         comparison["detection_coverage_ratio"] = imaging_coverage / max(point_coverage, 0.001)
#
#     # === False positive comparison ===
#     if (imaging_results.get("camera_performance") and
#             point_results.get("detection_efficiency")):
#         imaging_fp = imaging_results["camera_performance"]["false_positive_reduction"]
#         point_fp = point_results["detection_efficiency"].get("false_positive_rate", 0)
#         comparison["false_positive_comparison"] = {
#             "imaging_fp_reduction": imaging_fp,
#             "point_fp_rate": point_fp,
#             "imaging_advantage": imaging_fp > (1 - point_fp)
#         }
#
#     return comparison
#
#
# def visualize_imaging_results(results_dir, mc_num, program_name, save_plots=True):
#     """
#     Create visualization plots for imaging sensor results.
#
#     Args:
#         results_dir: Directory containing simulation results
#         mc_num: Monte Carlo iteration number
#         program_name: Name of the LDAR program
#         save_plots: Whether to save plots to files
#
#     Returns:
#         dict: Dictionary of matplotlib figure objects
#     """
#     import matplotlib.pyplot as plt
#     import seaborn as sns
#
#     figures = {}
#     base_path = os.path.join(results_dir, "PostSimulationDebugAndAnalysis")
#
#     # === Plot 1: Temporal coverage over time ===
#     coverage_path = f"{base_path}/imaging_temporal_coverage/{program_name}_imaging/MC_{mc_num}/temporal_coverage_MC_{mc_num}.csv"
#     if os.path.exists(coverage_path):
#         coverage_df = pd.read_csv(coverage_path)
#
#         fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
#
#         # Detection coverage fraction over time
#         ax1.plot(coverage_df['timestep'], coverage_df['detection_coverage_fraction'])
#         ax1.set_xlabel('Timestep')
#         ax1.set_ylabel('Detection Coverage Fraction')
#         ax1.set_title('Imaging Sensor Detection Coverage Over Time')
#         ax1.grid(True, alpha=0.3)
#
#         # Detection density over time
#         ax2.plot(coverage_df['timestep'], coverage_df['detection_density_per_m2'])
#         ax2.set_xlabel('Timestep')
#         ax2.set_ylabel('Detection Density (per m²)')
#         ax2.set_title('Plume Detection Density Over Time')
#         ax2.grid(True, alpha=0.3)
#
#         plt.tight_layout()
#         figures['temporal_coverage'] = fig
#
#         if save_plots:
#             plot_dir = f"{base_path}/imaging_plots/{program_name}_imaging/MC_{mc_num}"
#             os.makedirs(plot_dir, exist_ok=True)
#             plt.savefig(f"{plot_dir}/temporal_coverage.png", dpi=300, bbox_inches='tight')
#
#     # === Plot 2: Plume size and concentration distribution ===
#     plume_path = f"{base_path}/imaging_plume_detections/{program_name}_imaging/MC_{mc_num}/plume_detections_MC_{mc_num}.csv"
#     if os.path.exists(plume_path):
#         plume_df = pd.read_csv(plume_path)
#
#         fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
#
#         # Plume area distribution
#         ax1.hist(plume_df['area_pixels'], bins=30, alpha=0.7, edgecolor='black')
#         ax1.set_xlabel('Plume Area (pixels)')
#         ax1.set_ylabel('Frequency')
#         ax1.set_title('Distribution of Plume Areas')
#         ax1.grid(True, alpha=0.3)
#
#         # Concentration distribution
#         ax2.hist(plume_df['max_concentration_ppb'], bins=30, alpha=0.7, edgecolor='black')
#         ax2.set_xlabel('Max Concentration (ppb)')
#         ax2.set_ylabel('Frequency')
#         ax2.set_title('Distribution of Max Concentrations')
#         ax2.grid(True, alpha=0.3)
#
#         # Temporal correlation distribution
#         ax3.hist(plume_df['temporal_correlation'], bins=30, alpha=0.7, edgecolor='black')
#         ax3.set_xlabel('Temporal Correlation Score')
#         ax3.set_ylabel('Frequency')
#         ax3.set_title('Distribution of Temporal Correlation Scores')
#         ax3.grid(True, alpha=0.3)
#
#         # Scatter plot: Area vs Concentration
#         scatter = ax4.scatter(plume_df['area_pixels'], plume_df['max_concentration_ppb'],
#                               c=plume_df['temporal_correlation'], cmap='viridis', alpha=0.6)
#         ax4.set_xlabel('Plume Area (pixels)')
#         ax4.set_ylabel('Max Concentration (ppb)')
#         ax4.set_title('Plume Area vs Concentration')
#         plt.colorbar(scatter, ax=ax4, label='Temporal Correlation')
#         ax4.grid(True, alpha=0.3)
#
#         plt.tight_layout()
#         figures['plume_analysis'] = fig
#
#         if save_plots:
#             plot_dir = f"{base_path}/imaging_plots/{program_name}_imaging/MC_{mc_num}"
#             os.makedirs(plot_dir, exist_ok=True)
#             plt.savefig(f"{plot_dir}/plume_analysis.png", dpi=300, bbox_inches='tight')
#
#     return figures
