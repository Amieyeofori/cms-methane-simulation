
# # !/usr/bin/env python
# # -*- coding: utf-8 -*-
# path_length_sensor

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
path_length_sensor.py

This module implements a concentration path length sensor (open-path sensor) for continuous methane monitoring.
Path length sensors measure integrated methane concentration along a beam path between transmitter and receiver,
providing path-averaged concentration measurements.
"""

import os
import time
import json
import glob
import math
import torch
import logging
import numpy as np
import pandas as pd
from collections import Counter
from collections import defaultdict, deque

from EmissionSimModules.methane_gas_dispersion import gaussian_puff_concentration_torch_path_length
from DetectionModules.abstract_detection_method import DetectionMethod
from DetectionModules.site_monitor_utils import Sensor

# Configure logger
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


# Supporting Beam Sensor Class
class PathBeamSensor:
    def __init__(self, start, end, angle_deg, site, num_segments=10):
        """
        Represents a single beam path in a concentration-path-length sensor system.

        Args:
            start (tuple): Start point (x, y, z) of the beam
            end (tuple): End point (x, y, z) of the beam
            angle_deg (float): Beam direction in degrees
            site (str): Name of the site this beam belongs to
            num_segments (int): Number of segments to divide the beam into
        """
        self.start = start
        self.end = end
        self.angle_deg = angle_deg
        self.site = site
        self.num_segments = num_segments

        # Compute beam geometry
        self.beam_id = f"{site}_beam_{round(angle_deg):03d}"

        # Calculate total beam length
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        dz = self.end[2] - self.start[2]
        self.total_length = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

        # Compute segments
        self.segments = self._compute_segments()

        # Additional attributes for tracking
        self.total_concentration = 0.0
        self.segment_concentrations = []

    def _compute_segments(self):
        """
        Subdivide the beam into evenly spaced segments.

        Returns:
            list of tuples: Segment midpoint coordinates
        """
        x0, y0, z0 = self.start
        x1, y1, z1 = self.end

        segments = []
        for i in range(self.num_segments):
            # Compute midpoint of each segment
            t = (i + 0.5) / self.num_segments
            x = x0 + t * (x1 - x0)
            y = y0 + t * (y1 - y0)
            z = z0 + t * (z1 - z0)
            segments.append((x, y, z))

        return segments

    def get_segments(self):
        """
        Return the list of segment midpoint coordinates.

        Returns:
            list of tuples: Segment midpoint (x, y, z) coordinates
        """
        return self.segments


class PathLengthSensor(DetectionMethod):
    def __init__(self, time, parameters, gas_field, sitedict, dispatch_object,
                 mc_num=None, program_name=None, tech_params=None,
                 persistence_window_seconds=5):
        """
        Initialize the PathLengthSensor detection method for continuous monitoring.

        Args:
            Similar to PointSensor, with additional beam-specific parameters
        """
        # Validate critical parameters FIRST
        required_keys = [
            "spectrometer_count",
            "beam_count",
            "beam_directions_deg",
            "sensor_positions",
            "detection_threshold_ppb",
            "ophrs",
            "op_envelope",
            "beam_length_strategy",
            "beam_length_factor"
        ]
        for key in required_keys:
            if key not in parameters:
                raise ValueError(f"[PathLengthSensor.__init__] Missing required parameter: '{key}'")

        # Explicitly extract detection threshold early
        detection_threshold_ppb = float(parameters["detection_threshold_ppb"])

        # Call parent initializer
        super().__init__(time=time)

        # Core initialization
        self.time = time
        self.parameters = parameters
        self.gas_field = gas_field
        self.sitedict = sitedict
        self.site_met_data = gas_field.site_met_data
        self.dispatch_object = dispatch_object
        self.mc_num = mc_num
        self.program_name = program_name

        # Tech params validation
        self.tech_params = tech_params
        if self.tech_params is None:
            raise ValueError("[PathLengthSensor.__init__] ❌ Missing required argument: 'tech_params'")

        # Add time_unit attribute
        self.time_unit = self.time.time_resolution

        # Detection threshold
        self.detection_threshold_ppb = detection_threshold_ppb

        # Sensor and spectrometer configuration
        self.spectrometer_count = int(self.parameters["spectrometer_count"])
        self.sensor_count = int(self.parameters.get("sensor_count", self.spectrometer_count))
        self.beam_count = int(self.parameters["beam_count"])

        # Beam configuration parameters
        self.beam_directions_deg = self.parameters["beam_directions_deg"]
        self.beam_length_strategy = self.parameters["beam_length_strategy"]
        self.beam_length_factor = float(self.parameters["beam_length_factor"])
        # self.integration_segments_per_meter = float(self.parameters.get("integration_segments_per_meter", 0.5))
        self.integration_segments_per_meter = float(self.parameters["integration_segments_per_meter"])

        # Operational parameters
        self.operating_hours = {
            "begin": int(self.parameters["ophrs"]["begin"]),
            "end": int(self.parameters["ophrs"]["end"])
        }
        self.operating_envelope = self.parameters["op_envelope"]

        # Validate beam configurations
        if len(self.beam_directions_deg) != self.beam_count:
            raise ValueError(f"Mismatch between beam_count ({self.beam_count}) and beam_directions_deg length")

        # Validate dispatch object
        if self.dispatch_object is None:
            logger.error("[PathLengthSensor.__init__] ❌ 'dispatch_object' is None — cannot schedule repairs")
            raise ValueError("[PathLengthSensor.__init__] Missing required argument: 'dispatch_object'")

        # Validate program name
        if self.program_name is None:
            raise ValueError("[PathLengthSensor.__init__] ❌ Missing 'program_name' — must be passed explicitly")

        # Initialize container for deployed sensors
        self.sensors = {}

        # CRITICAL: Initialize sensor locations
        sensor_config = self._initialize_sensor_locations()

        # Set sensor_locations for each site
        self.sensor_locations_list = sensor_config['spectrometers'] + sensor_config['retroreflectors']
        self.sensor_locations = {site_name: self.sensor_locations_list for site_name in self.sitedict}

        # ✅ Deploy sensors to sites
        self._deploy_sensors()

        # Total sensor network for comparison and temporal coverage
        # Use beam_count as the default, consistent with point sensor approach
        self.simulation_total_sensors = int(self.parameters.get('simulation_total_sensors', 8))
        self.deployed_sensors = self.spectrometer_count  # Store for formula calculation

        # Rolling window configuration
        time_unit_multipliers = {
            "second": {"window": 10, "background": 5},
            "minute": {"window": 30, "background": 5},
            "hour": {"window": 30, "background": 5}
        }
        config = time_unit_multipliers.get(self.time_unit, time_unit_multipliers["hour"])
        self.rolling_window_size = config["window"]
        self.background_min_history = config["background"]

        # Beam-specific initialization
        self.site_beams = self._initialize_beam_configuration()
        self.beam_locations = {site_name: self.site_beams for site_name in self.sitedict}

        # State tracking structures
        self.active_puffs = {site: [] for site in self.sitedict}
        self.active_emission_indices = {site: {} for site in self.sitedict}

        # Attribution and signal history
        self.attribution_history = defaultdict(create_attribution_deque)
        self.equipment_attribution_history = defaultdict(create_equipment_deque)
        self.equipment_persistent_timestep = {}

        # Initialize detection tracking structures
        self.detection_timesteps = []
        self.repair_dispatches = []
        self.detection_episodes = []
        self.current_episodes = {}
        self.site_detection_tracker = {}

        # Beam-specific signal processing
        self.beam_signal_history = {site: deque(maxlen=self.background_min_history) for site in self.sitedict}

        # Beam episode tracking
        self.beam_episodes = {site: {} for site in self.sitedict}
        self.completed_beam_episodes = []

        # Persistence and detection parameters
        self.persistence_window_seconds = persistence_window_seconds
        self.episode_threshold_timesteps = max(1, int(persistence_window_seconds / self.time.delta_t))

        # Temporal coverage tracking
        self.beam_activation_counts = Counter()
        self.deployed_beams = self.beam_count

        # Diagnostic and logging structures
        self._site_coverage_records = []
        self._coverage_records = []
        self.beam_contribution_log = []

        # Diagnostic logging
        logger.info(
            f"[PathLengthSensor] Initialized with {self.spectrometer_count} spectrometers, "
            f"{self.beam_count} beams per spectrometer, "
            f"detection threshold: {self.detection_threshold_ppb} ppb, "
            f"total sensors: {self.simulation_total_sensors}"
        )

        # Optimize PyTorch
        torch.set_num_threads(4)


    def _initialize_beam_configuration(self):
        """
        Configure beam parameters adaptively based on site dimensions.
        Generates unique start/end coordinates for each beam direction,
        and creates retroreflectors at each beam's end point.
        """
        beam_configurations = {}

        for site_name, site_data in self.sitedict.items():
            site_dims = site_data.get("site_dimensions")
            if not site_dims or len(site_dims) != 2:
                raise ConfigurationError(f"Invalid site dimensions for {site_name}: {site_dims}")

            site_width, site_height = site_dims


            # require factor ≤ 1.0 so endpoints stay inside the site when starting at a corner.
            r_base = min(site_width, site_height)

            if self.beam_length_factor > 1.0:
                raise ConfigurationError(
                    f"beam_length_factor={self.beam_length_factor} > 1.0 will push endpoints outside "
                    f"site bounds (min side = {r_base:.2f} m). Set beam_length_factor ≤ 1.0."
                )

            beam_length = r_base * self.beam_length_factor

            if not hasattr(self, 'beam_directions_deg') or not self.beam_directions_deg:
                raise ConfigurationError(f"No beam directions defined for site {site_name}")

            if not self.sensor_locations.get(site_name):
                raise ConfigurationError(f"No sensors defined for site {site_name}")

            start_sensor = self.sensor_locations[site_name][0]
            site_sensors = [start_sensor]
            site_beams = []

            for direction_deg in self.beam_directions_deg:
                angle_rad = np.deg2rad(direction_deg)

                # Compute beam end point
                end_x = start_sensor.x_coord + beam_length * np.cos(angle_rad)
                end_y = start_sensor.y_coord + beam_length * np.sin(angle_rad)
                end_z = start_sensor.z_coord

                # Create retroreflector at end point
                retro_id = f"{site_name}_retro_{int(direction_deg):03d}"
                retro_sensor = Sensor(
                    retro_id,
                    end_x,
                    end_y,
                    end_z,
                    "path_length_retroreflector",
                    self.detection_threshold_ppb
                )
                site_sensors.append(retro_sensor)

                # Create beam
                beam = PathBeamSensor(
                    start=(start_sensor.x_coord, start_sensor.y_coord, start_sensor.z_coord),
                    end=(end_x, end_y, end_z),
                    angle_deg=direction_deg,
                    site=site_name,
                    num_segments=max(10, int(beam_length * self.integration_segments_per_meter))
                )
                beam.total_length = beam_length
                beam.segments_count = beam.num_segments
                beam.segment_length = beam_length / beam.num_segments
                site_beams.append(beam)

            # Update sensor locations with start + retroreflectors
            self.sensor_locations[site_name] = site_sensors
            beam_configurations[site_name] = site_beams

            logger.info(
                f"[_initialize_beam_configuration] Site {site_name}:\n"
                f"  Site Dimensions: {site_width} x {site_height} m\n"
                f"  Beam Length: {beam_length:.2f} m\n"
                f"  Number of Beams: {len(site_beams)}\n"
                f"  Beam Directions: {[b.angle_deg for b in site_beams]}"
            )

        return beam_configurations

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


    def _compute_beam_equipment_signal_matrix(self, site_name, current_time, debug_mode=False):
        """
        FAST batched version for PathLengthSensor with spike reduction.
        Uses gaussian_puff_concentration_torch_path_length() to compute concentrations for all beam segments at once.

        Returns:
            beam_eq_signal: dict {beam_id: {equipment_name: avg_c_ppb,
                                            "_total_cpl": avg_beam_ppb,
                                            "_total_methane": avg_beam_ppb}}
            beam_contribution_records: list of detailed records (if debug_mode=True)
        """

        beam_eq_signal = defaultdict(lambda: defaultdict(float))
        beam_contribution_records = []

        active_puffs = self.active_puffs.get(site_name, [])
        beams = self.site_beams.get(site_name, [])

        if not active_puffs or not beams:
            logger.debug(f"[BESM_PATH] No puffs ({len(active_puffs)}) or beams ({len(beams)}) for {site_name}")
            return beam_eq_signal, beam_contribution_records

        # Convert puffs to tensors
        puff_tensor_dict = {
            k: torch.tensor([puff[k] for puff in active_puffs], dtype=torch.float32)
            for k in ["x0", "y0", "z0", "t0", "q", "wind_speed", "wind_direction"]
        }
        equipment_list = [puff["equipment_name"] for puff in active_puffs]

        # Filter puffs by age to avoid unrealistic fresh puff spikes
        age = current_time - puff_tensor_dict["t0"]
        min_age = 5  # seconds; adjust if timestep size changes
        valid_mask = (age >= min_age)
        if valid_mask.sum().item() == 0:
            return beam_eq_signal, beam_contribution_records

        filtered_puff_dict = {k: v[valid_mask] for k, v in puff_tensor_dict.items()}
        filtered_equipment = [equip for i, equip in enumerate(equipment_list) if valid_mask[i]]

        # Flatten all beam segments into one big tensor
        all_segments = []
        beam_segment_map = []  # (beam_id, seg_idx)
        for beam in beams:
            for seg_idx, seg_pos in enumerate(beam.get_segments()):
                all_segments.append(seg_pos)
                beam_segment_map.append((beam.beam_id, seg_idx))

        seg_tensor = {
            "x": torch.tensor([s[0] for s in all_segments], dtype=torch.float32),
            "y": torch.tensor([s[1] for s in all_segments], dtype=torch.float32),
            "z": torch.tensor([s[2] for s in all_segments], dtype=torch.float32)
        }

        # --- Compute concentrations for all puffs and segments ---
        c_ppb_tensor, sigma_y_vals_tensor, sigma_z_vals_tensor = gaussian_puff_concentration_torch_path_length(
            filtered_puff_dict, seg_tensor, current_time, return_sigmas=True
        )

        c_ppb = c_ppb_tensor.numpy()
        sigma_y_vals = sigma_y_vals_tensor.numpy()
        sigma_z_vals = sigma_z_vals_tensor.numpy()

        # --- Debugging: find raw segment-level extremes ---
        max_val = np.max(c_ppb)
        max_idx = np.unravel_index(np.argmax(c_ppb), c_ppb.shape)

        logger.debug(
            f"[BESM_PHYSICS_CHECK] shape={c_ppb.shape}, min={np.min(c_ppb):.6f}, "
            f"max={max_val:.6f} at segment={max_idx[0]}, puff={max_idx[1]}, mean={np.mean(c_ppb):.6f}"
        )

        if max_val > 1e5:  # raw segment spike check
            logger.warning(
                f"[SEGMENT_SPIKE] site={site_name}, time={current_time}, "
                f"segment_idx={max_idx[0]}, puff_idx={max_idx[1]}, "
                f"conc_ppb={max_val:.2f}"
            )

        # --- Aggregate per beam ---
        beam_segment_totals = defaultdict(list)
        beam_equipment_sums = defaultdict(lambda: defaultdict(float))

        for seg_global_idx, (beam_id, seg_idx) in enumerate(beam_segment_map):
            seg_total_ppb = np.sum(c_ppb[seg_global_idx, :])
            beam_segment_totals[beam_id].append(seg_total_ppb)

            # Per-equipment contributions
            for puff_idx, equip_name in enumerate(filtered_equipment):
                beam_equipment_sums[beam_id][equip_name] += c_ppb[seg_global_idx, puff_idx]

            # Optional detailed debug
            if debug_mode:
                for puff_idx, equip_name in enumerate(filtered_equipment):
                    beam_contribution_records.append({
                        "timestep": int(current_time),
                        "site_name": site_name,
                        "beam_id": beam_id,
                        "segment_idx": seg_idx,
                        "equipment_name": equip_name,
                        "segment_contribution_ppb": c_ppb[seg_global_idx, puff_idx],
                        "segment_x": all_segments[seg_global_idx][0],
                        "segment_y": all_segments[seg_global_idx][1],
                        "segment_z": all_segments[seg_global_idx][2]
                    })

        # --- Compute path-averaged totals using trapezoidal integration ---
        for beam in beams:
            beam_id = beam.beam_id
            if beam_id in beam_segment_totals:
                segment_values = np.array(beam_segment_totals[beam_id])
                segment_length = beam.total_length / len(segment_values)

                integrated_ppb_m = np.trapz(segment_values, dx=segment_length)
                avg_ppb = integrated_ppb_m / beam.total_length

                if avg_ppb > 100:
                    logger.warning(
                        f"[BEAM_AVERAGE] High avg_ppb={avg_ppb:.2f} on beam {beam_id} at time {current_time}"
                    )
            else:
                avg_ppb = 0.0

            # Average equipment contributions (per beam, not per segment)
            for equip_name, total_ppb in beam_equipment_sums[beam_id].items():
                beam_eq_signal[beam_id][equip_name] = total_ppb / len(beam_segment_totals[beam_id])

            beam_eq_signal[beam_id]["_total_cpl"] = avg_ppb
            beam_eq_signal[beam_id]["_total_methane"] = avg_ppb

            if debug_mode:
                logger.debug(
                    f"[BESM_DEBUG] Beam {beam_id}: mean={np.mean(beam_segment_totals[beam_id]):.2f}, "
                    f"median={np.median(beam_segment_totals[beam_id]):.2f}, "
                    f"integrated={avg_ppb:.2f}, max_segment_sum={np.max(beam_segment_totals[beam_id]):.2f}"
                )

        return beam_eq_signal, beam_contribution_records



    def save_beam_equipment_signals(self, output_dir, timestep_min):
        """
        Save per-beam methane readings to CSV for debugging.

        Args:
            output_dir (str): Path to folder where CSV will be saved
            timestep_min (float): Current simulation time (used for file naming)
        """
        # Check if beam contribution log is populated
        df = pd.DataFrame(self.beam_contribution_log)

        if df.empty:
            logger.warning("[save_beam_equipment_signals] ⚠️ No beam-equipment readings to save.")
            return

        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)

        # Create filename with timestep
        filename = f"beam_equipment_signals_t{int(timestep_min)}.csv"
        filepath = os.path.join(output_dir, filename)

        # Save to CSV
        df.to_csv(filepath, index=False)
        logger.info(f"[save_beam_equipment_signals] ✅ Saved beam-equipment readings to {filepath}")

        # Optional: Create a consolidated file for all timesteps
        consolidated_filepath = os.path.join(output_dir, "consolidated_beam_equipment_signals.csv")

        # Append to consolidated file, creating if it doesn't exist
        if not os.path.exists(consolidated_filepath):
            df.to_csv(consolidated_filepath, index=False, mode='w')
        else:
            df.to_csv(consolidated_filepath, index=False, mode='a', header=False)

        # Additional logging
        logger.info(
            f"[save_beam_equipment_signals] Consolidated file updated: {consolidated_filepath}\n"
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

    def compute_dmin_per_site(self, site_obj, site_name):
        """
        Compute the minimum sensor-to-component distance for a single site.

        Args:
            site_obj (Site): Site object containing comp_dict and metadata
            site_name (str): Name of the site for logging

        Returns:
            float: Minimum source-sensor distance for the site in meters

        Raises:
            ConfigurationError: If there are critical issues with site configuration
        """
        # CRITICAL VALIDATION CHECKS
        if not hasattr(self, 'sitedict'):
            raise ConfigurationError("No site dictionary defined in sensor configuration")

        if site_name not in self.sitedict:
            raise ConfigurationError(f"Site {site_name} not found in site configuration")

        # Validate site dimensions
        site_dims = self.sitedict[site_name].get("site_dimensions")
        if not site_dims or len(site_dims) != 2:
            raise ConfigurationError(f"Invalid site dimensions for {site_name}: {site_dims}")

        # Check for components
        if not hasattr(site_obj, 'comp_dict'):
            raise ConfigurationError(f"Site object for {site_name} missing comp_dict")

        components = site_obj.comp_dict.values()
        if not components:
            detailed_error = (
                f"NO COMPONENTS DEFINED for site {site_name}\n"
                "DEBUGGING STEPS:\n"
                "1. Check gas field generation\n"
                "2. Verify emission initialization\n"
                "3. Confirm component creation process\n"
                f"Site object: {site_obj}"
            )
            raise ConfigurationError(detailed_error)

        # Check for sensors
        sensors = self.sensor_locations.get(site_name, [])
        if not sensors:
            detailed_error = (
                f"NO SENSORS DEFINED for site {site_name}\n"
                "DEBUGGING STEPS:\n"
                "1. Review sensor placement configuration\n"
                "2. Check JSON configuration for sensor positions\n"
                "3. Verify sensor initialization method"
            )
            raise ConfigurationError(detailed_error)

        # Minimum distance calculation with explicit error handling
        min_distances = []
        invalid_components = []

        for comp in components:
            comp_pos = comp.get("position")
            if comp_pos is None:
                invalid_components.append(comp)
                continue

            try:
                cx, cy = comp_pos[:2]
            except (TypeError, ValueError):
                invalid_components.append(comp)
                continue

            for sensor in sensors:
                dx = sensor.x_coord - cx
                dy = sensor.y_coord - cy
                dist = (dx ** 2 + dy ** 2) ** 0.5
                min_distances.append(dist)

        # Log invalid components for debugging
        if invalid_components:
            logger.warning(f"Components with invalid positions in {site_name}: {invalid_components}")

        # Final validation
        if not min_distances:
            detailed_error = (
                f"UNABLE TO CALCULATE MINIMUM DISTANCE for {site_name}\n"
                "Possible reasons:\n"
                "- All components have invalid positions\n"
                "- Sensors are not correctly positioned\n"
                "- Coordinate system misconfiguration\n"
                f"Components: {list(components)}\n"
                f"Sensors: {sensors}"
            )
            raise ConfigurationError(detailed_error)

        # Compute and return minimum distance
        min_distance = min(min_distances)

        logger.info(f"[compute_dmin_per_site] Site '{site_name}' → d_min = {min_distance:.2f} m")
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
            logger.error("[PointSensor._get_active_emissions] Could not find emissions data")
            return None

        # Create a mask for active emissions at the current time step
        active_mask = (all_emissions['start_time'] <= time_step) & (
                (all_emissions['end_time'] > time_step) |
                (all_emissions['end_time'] == np.inf) |
                (all_emissions['end_time'].isnull())
        )
        active_emissions = all_emissions[active_mask]

        logger.info(
            f"[PointSensor._get_active_emissions] Found {len(active_emissions)}/{len(all_emissions)} active emissions at time {time_step}")

        return active_emissions



    def _initialize_sensor_locations(self):
        """
        [PathLengthSensor._initialize_sensor_locations] Initialize spectrometer and place one
        retroreflector per beam direction exactly on the site boundary (clip ray to rectangle).

        Behavior:
          - Spectrometer taken from 'spectrometer_positions' (or 'sensor_positions') and height from config.
          - For each angle in 'beam_directions_deg':
              * If retroreflector_positions[i] exists, use it (z coerced to spectrometer height).
              * Otherwise, cast a ray from spectrometer at that angle and intersect with
                the site rectangle [0, W] × [0, H]; place the retroreflector at the boundary.
          - Returns dict with lists of Sensor objects and beam path dicts (start/end/length).
        """
        # === Validate site configuration ===
        if not self.sitedict:
            raise ConfigurationError(
                "[PathLengthSensor._initialize_sensor_locations] No sites defined in configuration")

        try:
            site_data = list(self.sitedict.values())[0]
            site_dims = site_data.get("site_dimensions")
            if not site_dims or len(site_dims) != 2:
                raise ValueError(f"Invalid site dimensions: {site_dims}")
            site_width, site_height = float(site_dims[0]), float(site_dims[1])
        except (IndexError, ValueError) as e:
            raise ConfigurationError(
                f"[PathLengthSensor._initialize_sensor_locations] Unable to extract site dimensions: {e}")

        logger.info(
            f"[PathLengthSensor._initialize_sensor_locations] Site dimensions: width={site_width}, height={site_height}")

        # === Pull configuration (make reflectors optional now) ===
        try:
            spectrometer_height = float(self.parameters["spectrometer_height_m"])
            detection_threshold = float(self.parameters["detection_threshold_ppb"])
        except (KeyError, ValueError) as e:
            raise ConfigurationError(
                f"[PathLengthSensor._initialize_sensor_locations] Missing/invalid required numeric config: {e}")

        beam_directions = self.parameters.get("beam_directions_deg", [])
        if not beam_directions:
            raise ConfigurationError("[PathLengthSensor._initialize_sensor_locations] Missing 'beam_directions_deg'")

        spectrometer_positions = self.parameters.get("spectrometer_positions") or self.parameters.get(
            "sensor_positions")
        if not spectrometer_positions:
            raise ConfigurationError(
                "[PathLengthSensor._initialize_sensor_locations] Missing 'spectrometer_positions' (or 'sensor_positions')")

        retroreflector_positions = self.parameters.get("retroreflector_positions", []) or []

        # === Create Spectrometers ===
        spectrometers = []
        for i, pos in enumerate(spectrometer_positions):
            if len(pos) < 3:
                raise ConfigurationError(
                    f"[PathLengthSensor._initialize_sensor_locations] Spectrometer position must have x,y,z: {pos}")
            sx, sy, sz = map(float, pos[:3])

            # Coerce to configured height if needed
            if abs(sz - spectrometer_height) > 1e-6:
                logger.warning(f"[PathLengthSensor._initialize_sensor_locations] Spectrometer {i + 1} height ({sz}) "
                               f"differs from config ({spectrometer_height}); using config height.")
                sz = spectrometer_height

            spec = Sensor(
                name=f"Spectrometer_{i + 1}",
                x_coord=sx, y_coord=sy, z_coord=sz,
                sensor_type="path_length_spectrometer",
                detection_threshold_ppb=detection_threshold
            )
            spectrometers.append(spec)

        # We currently use the first spectrometer as the launch for all beams
        spec = spectrometers[0]
        sx, sy, sz = spec.x_coord, spec.y_coord, spec.z_coord

        # === Helper: intersect ray with site boundary ===
        def _clip_to_boundary(sx_, sy_, deg_, w_, h_):
            rad = np.deg2rad(float(deg_))
            ux, uy = float(np.cos(rad)), float(np.sin(rad))
            t_candidates = []
            eps = 1e-12

            # Intersections with vertical edges
            if abs(ux) > eps:
                t0 = (0.0 - sx_) / ux
                y0 = sy_ + t0 * uy
                if t0 >= 0.0 and -eps <= y0 <= h_ + eps:
                    t_candidates.append(t0)
                tw = (w_ - sx_) / ux
                yw = sy_ + tw * uy
                if tw >= 0.0 and -eps <= yw <= h_ + eps:
                    t_candidates.append(tw)
            # Intersections with horizontal edges
            if abs(uy) > eps:
                t1 = (0.0 - sy_) / uy
                x1 = sx_ + t1 * ux
                if t1 >= 0.0 and -eps <= x1 <= w_ + eps:
                    t_candidates.append(t1)
                th = (h_ - sy_) / uy
                xh = sx_ + th * ux
                if th >= 0.0 and -eps <= xh <= w_ + eps:
                    t_candidates.append(th)

            if not t_candidates:
                raise ConfigurationError(
                    f"[PathLengthSensor._initialize_sensor_locations] No boundary intersection for dir={deg_}° from ({sx_},{sy_})")

            t = min(t for t in t_candidates if t >= 0.0)
            rx, ry = sx_ + t * ux, sy_ + t * uy
            # Clamp to rectangle to avoid tiny floating point excursions
            rx = min(max(rx, 0.0), w_)
            ry = min(max(ry, 0.0), h_)
            return rx, ry

        # === Build Retroreflectors: one per beam direction ===
        retroreflectors = []
        beam_paths = []

        # If more reflectors are provided than directions, we only use the first N to match 1‑to‑1
        if len(retroreflector_positions) > len(beam_directions):
            logger.warning("[PathLengthSensor._initialize_sensor_locations] Extra retroreflector positions provided "
                           f"({len(retroreflector_positions)} > {len(beam_directions)}); excess will be ignored.")

        for i, direction_deg in enumerate(beam_directions, start=1):
            # Use provided reflector i‑1 if present, else compute boundary intersection
            if i - 1 < len(retroreflector_positions):
                rx, ry, rz = map(float, retroreflector_positions[i - 1][:3])
                if abs(rz - spectrometer_height) > 1e-6:
                    logger.warning(f"[PathLengthSensor._initialize_sensor_locations] Retroreflector {i} height ({rz}) "
                                   f"differs from config ({spectrometer_height}); using config height.")
                    rz = spectrometer_height
                # Optionally clamp reflector to boundary if it's outside
                if not (0.0 <= rx <= site_width and 0.0 <= ry <= site_height):
                    bx, by = _clip_to_boundary(sx, sy, direction_deg, site_width, site_height)
                    logger.info(f"[PathLengthSensor._initialize_sensor_locations] Retroreflector {i} outside site; "
                                f"clipping to boundary at ({bx:.2f},{by:.2f}).")
                    rx, ry = bx, by
            else:
                rx, ry = _clip_to_boundary(sx, sy, direction_deg, site_width, site_height)
                rz = spectrometer_height

            rr = Sensor(
                name=f"Retroreflector_{i}",
                x_coord=rx, y_coord=ry, z_coord=rz,
                sensor_type="path_length_retroreflector",
                detection_threshold_ppb=detection_threshold
            )
            retroreflectors.append(rr)

            # Beam path record (3D length)
            beam_paths.append({
                'spectrometer': spec,
                'retroreflector': rr,
                'direction_deg': float(direction_deg),
                'start_point': torch.tensor([sx, sy, sz], dtype=torch.float32),
                'end_point': torch.tensor([rx, ry, rz], dtype=torch.float32),
                'length': float(np.sqrt((sx - rx) ** 2 + (sy - ry) ** 2 + (sz - rz) ** 2))
            })

            logger.info(f"[PathLengthSensor._initialize_sensor_locations] Placed Retroreflector_{i} at boundary "
                        f"({rx:.2f}, {ry:.2f}, {rz:.2f}) for {float(direction_deg):.1f}°")

        path_configuration = {
            'spectrometers': spectrometers,
            'retroreflectors': retroreflectors,
            'beam_paths': beam_paths
        }

        logger.info(
            f"[PathLengthSensor._initialize_sensor_locations] Configured:\n"
            f"  Spectrometers: {len(spectrometers)}\n"
            f"  Retroreflectors: {len(retroreflectors)}\n"
            f"  Beam Paths: {len(beam_paths)}\n"
            f"  Beam Directions: {beam_directions}"
        )

        return path_configuration


    def _deploy_sensors(self):
        """
        Deploy path length sensors (spectrometers and retroreflectors) to each site
        in the sitedict based on the configured sensor locations.

        Raises:
            ValueError: If sensor locations are missing or empty.
        """
        logger.critical("[DEBUG TEST] Entered _deploy_sensors")
        if not hasattr(self, 'sensor_locations_list') or not self.sensor_locations_list:
            raise ValueError("[PathLengthSensor._deploy_sensors] sensor_locations_list is missing or empty")

        logger.info("[PathLengthSensor._deploy_sensors] 🚀 Deploying path length sensors using preloaded configuration")

        # Determine number of spectrometers for type assignment
        num_specs = len(self.parameters.get("spectrometer_positions", []))

        for site_name in self.sitedict:
            sensor_clones = []

            for i, base_sensor in enumerate(self.sensor_locations_list):
                # Decide type based on position in list
                if i < num_specs:
                    sensor_type = "path_length_spectrometer"
                    name_prefix = "Spectrometer"
                else:
                    sensor_type = "path_length_retroreflector"
                    name_prefix = "Retroreflector"

                cloned_sensor = Sensor(
                    name=f"{site_name}_{name_prefix}_{i + 1}",
                    x_coord=float(base_sensor.x_coord),
                    y_coord=float(base_sensor.y_coord),
                    z_coord=float(base_sensor.z_coord),
                    sensor_type=sensor_type,
                    detection_threshold_ppb=float(self.detection_threshold_ppb)
                )

                cloned_sensor.site = site_name

                # 🔹 NEW: assign beam_id for retroreflectors only
                if sensor_type == "path_length_retroreflector":
                    beam_index = i - num_specs + 1  # retroreflector index starting at 1
                    cloned_sensor.beam_id = f"{site_name}_beam_{beam_index:03d}"
                else:
                    cloned_sensor.beam_id = None

                sensor_clones.append(cloned_sensor)

                logger.debug(
                    f"[PathLengthSensor._deploy_sensors] ✅ Created {name_prefix} '{cloned_sensor.name}' at "
                    f"({cloned_sensor.x_coord:.2f}, {cloned_sensor.y_coord:.2f}, {cloned_sensor.z_coord:.2f})"
                )

            # 🔍 Debug check to confirm beam_id is being set
            for s in sensor_clones:
                logger.critical(
                    f"[BEAM_ID_CHECK] name={s.name}, type={s.sensor_type}, beam_id={getattr(s, 'beam_id', None)}")

            self.sensors[site_name] = sensor_clones
            logger.info(
                f"[PathLengthSensor._deploy_sensors] 🏭 Deployed {len(sensor_clones)} path length sensors to site '{site_name}'"
            )


    def _filter_equipment_by_beam_and_wind(self, equipment_positions, beams, wind_direction,
                                           proximity_threshold_m, wind_sector_degrees, beam_eq_signal=None):
        """
        Filter equipment based on proximity to beams and alignment with wind direction.

        Args:
            equipment_positions (dict): {equipment_name: (x, y, z) position}
            beams (dict or list): Beams to consider (can be dict of id->beam or list of beam objects)
            wind_direction (float): Wind direction in degrees
            proximity_threshold_m (float): Max allowed distance from beam path
            wind_sector_degrees (float): Allowed wind alignment angle
            beam_eq_signal (dict, optional): Beam signal data for optional scoring

        Returns:
            list: Names of equipment passing both filters
        """
        candidate_equipment = []

        # Normalize beams to list of beam objects
        if isinstance(beams, dict):
            beam_list = beams.values()
        else:
            beam_list = beams

        for equipment_name, equip_pos in equipment_positions.items():
            for beam in beam_list:
                # Calculate distance to beam path
                beam_path_distance = self._calculate_beam_path_distance(
                    equip_pos, beam.start, beam.end
                )

                # Check proximity to beam path
                proximity_ok = beam_path_distance <= proximity_threshold_m

                # Check wind alignment
                wind_ok = self._is_beam_aligned(
                    equip_pos, beam, wind_direction, wind_sector_degrees
                )

                if proximity_ok and wind_ok:
                    candidate_equipment.append(equipment_name)
                    break  # Stop checking other beams for this equipment

        return list(set(candidate_equipment))

    def _calculate_beam_path_distance(self, point, beam_start, beam_end, use_3d=False):
        """
        Calculate the perpendicular distance from a point to a beam path segment.

        Args:
            point (tuple): (x, y, z) coordinates of the equipment
            beam_start (tuple): Start point of the beam
            beam_end (tuple): End point of the beam
            use_3d (bool): Whether to calculate in 3D space (default: False for 2D horizontal distance)

        Returns:
            float: Minimum distance from the point to the beam path
        """
        if use_3d:
            px, py, pz = point
            x1, y1, z1 = beam_start
            x2, y2, z2 = beam_end
        else:
            px, py = point[:2]
            x1, y1 = beam_start[:2]
            x2, y2 = beam_end[:2]
            pz = z1 = z2 = 0.0  # ignored in 2D

        # Vector from start to end
        line_vec = np.array([x2 - x1, y2 - y1, z2 - z1])
        point_vec = np.array([px - x1, py - y1, pz - z1])
        line_length_sq = np.dot(line_vec, line_vec)

        if line_length_sq < 1e-12:
            return np.linalg.norm(point_vec)

        # Projection factor
        t = max(0, min(1, np.dot(point_vec, line_vec) / line_length_sq))
        closest_point = np.array([x1, y1, z1]) + t * line_vec

        return np.linalg.norm(np.array([px, py, pz]) - closest_point)


    # Next Below
    def _is_beam_aligned(self, point, beam, wind_direction, wind_sector_degrees):
        """
        Check if equipment is aligned with beam and wind direction.

        Args:
            point (tuple): Equipment position
            beam (PathBeamSensor): Beam object
            wind_direction (float): Current wind direction in degrees
            wind_sector_degrees (float): Acceptable wind alignment sector

        Returns:
            bool: True if equipment is aligned, False otherwise
        """

        def smallest_angle_diff(a, b):
            """Return smallest signed difference between two angles in degrees."""
            diff = (a - b + 180) % 360 - 180
            return abs(diff)

        # 2D vectors
        beam_start = np.array(beam.start[:2])
        beam_end = np.array(beam.end[:2])
        beam_vector = beam_end - beam_start
        point_vector = np.array(point[:2]) - beam_start

        # Angles
        beam_angle = (np.degrees(np.arctan2(beam_vector[1], beam_vector[0])) + 360) % 360
        equip_angle = (np.degrees(np.arctan2(point_vector[1], point_vector[0])) + 360) % 360
        wind_direction = (wind_direction + 360) % 360

        # Differences
        equip_diff = smallest_angle_diff(beam_angle, equip_angle)
        wind_diff = smallest_angle_diff(beam_angle, wind_direction)

        return equip_diff <= wind_sector_degrees and wind_diff <= wind_sector_degrees

    def _locate_probable_equipment(
            self,
            site_name,
            site_obj,
            rounded_time_min,
            beam_eq_signal,
            site_signal_ppb,
            background_ppb,
            persistent_beams,
            temporal_coverage
    ):
        """
        Adaptive attribution using site-specific beam parameters.

        Criteria:
        - Signal Contribution: Equipment must have contributed >0 ppb·m signal
        - Proximity: Equipment close to beam path (calculated adaptively)
        - Wind Direction: Equipment aligned with beam path and wind (calculated adaptively)

        Returns:
            log_rows (list): CSV-formatted rows per equipment
            detected_comp_keys (list): component keys to repair
            equipment_beam_coverage (dict): coverage data for temporal coverage
        """
        logger.info(
            f"[AdaptiveEquipment] Adaptive beam attribution: "
            f"{len(persistent_beams)} persistent beams, coverage={temporal_coverage:.3f}"
        )

        # --- 1. Compute proximity bounds from actual beam-equipment distances ---
        min_proximity = self.compute_dmin_per_site(site_obj, site_name)  # Closest beam-equipment distance

        max_distance = 0
        beams = self.site_beams.get(site_name, [])
        for comp in site_obj.comp_dict.values():
            comp_pos = comp.get("position")
            if comp_pos is None:
                continue
            cx, cy = comp_pos[:2]

            for beam in beams:
                beam_points = [beam.start[:2], beam.end[:2]] + [seg[:2] for seg in beam.get_segments()]
                for point in beam_points:
                    distance = ((point[0] - cx) ** 2 + (point[1] - cy) ** 2) ** 0.5
                    max_distance = max(max_distance, distance)

        max_proximity = max_distance

        # --- 2. Wind sector bounds from site geometry ---
        site_dims = self.sitedict[site_name]["site_dimensions"]
        site_width, site_height = site_dims

        min_wind_sector = np.degrees(np.arctan(min(site_width, site_height) / max_distance))
        max_wind_sector = np.degrees(np.arctan(max(site_width, site_height) / min_proximity))

        # --- 3. Scale based on temporal coverage ---
        proximity_threshold_m = min_proximity + (temporal_coverage * (max_proximity - min_proximity))
        wind_sector_degrees = min_wind_sector + (temporal_coverage * (max_wind_sector - min_wind_sector))

        logger.critical(
            f"[AdaptiveEquipment] Site: {site_width}×{site_height}m, "
            f"distances: {min_proximity:.1f}-{max_proximity:.1f}m"
        )
        logger.critical(
            f"[AdaptiveEquipment] Calculated parameters: "
            f"proximity={proximity_threshold_m:.1f}m, wind_sector={wind_sector_degrees:.1f}°"
        )

        # --- 4. Filter equipment with signal contribution ---
        equipment_with_signal = {
            equipment_name
            for beam_id, eq_signals in beam_eq_signal.items()
            for equipment_name, signal_ppb_m in eq_signals.items()
            if equipment_name != "_total_cpl" and signal_ppb_m > 0
        }

        if not equipment_with_signal:
            logger.warning(f"[AdaptiveEquipment] No equipment contributed signal at {site_name}")
            return [], [], defaultdict(set)

        # --- 5. Get wind direction ---
        wind_direction = self._get_current_wind_direction(site_name, rounded_time_min)
        if wind_direction is None:
            logger.warning(f"[AdaptiveEquipment] No wind data for {site_name}")
            return [], [], defaultdict(set)

        # --- 6. Filter beams to only persistent ones ---
        target_beams = {
            beam_id: beam
            for beam_id in persistent_beams
            for beam in beams
            if beam.beam_id == beam_id
        }

        # --- 7. Get equipment positions (only those with signal) ---
        equipment_positions = {
            name: pos
            for name, pos in self._get_equipment_positions(site_name, site_obj).items()
            if name in equipment_with_signal
        }

        # --- 8. Apply adaptive proximity & wind criteria ---
        candidate_equipment = []
        for equipment_name, equip_pos in equipment_positions.items():
            for beam_id, beam in target_beams.items():
                beam_path_distance = self._calculate_beam_path_distance(
                    equip_pos, beam.start, beam.end
                )

                proximity_ok = beam_path_distance <= proximity_threshold_m
                wind_ok = self._is_beam_aligned(
                    equip_pos, beam, wind_direction, wind_sector_degrees
                )

                if proximity_ok and wind_ok:
                    candidate_equipment.append(equipment_name)
                    break

        selected_equipment = list(set(candidate_equipment))
        logger.critical(f"[AdaptiveEquipment] Selected with calculated parameters: {selected_equipment}")

        # --- 9. Map to component keys ---
        detected_comp_keys = []
        for equipment_name in selected_equipment:
            comp_keys = self._get_component_keys_for_equipment(
                site_obj, equipment_name, rounded_time_min
            )
            # Filter out components already marked repaired
            for c in comp_keys:
                if site_obj.emissions_df.loc[site_obj.emissions_df["comp_key"] == c, "repaired"].eq(False).any():
                    detected_comp_keys.append(c)
                else:
                    logger.debug(f"[REPAIR_FILTER] Skipping repaired component {c} at site {site_name}")

        # --- 10. Build beam coverage map ---
        equipment_beam_coverage = defaultdict(set)
        for equipment_name in selected_equipment:
            for beam_id in target_beams:
                equipment_beam_coverage[equipment_name].add(beam_id)

        return [], detected_comp_keys, equipment_beam_coverage

    def _calculate_beam_equipment_score(self, point, beam, signal_contribution):
        """
        Calculate a comprehensive score for equipment based on its relationship to the beam.

        Args:
            point (tuple): Equipment position
            beam (PathBeamSensor): Beam object
            signal_contribution (float): Equipment's signal contribution to the beam

        Returns:
            float: Composite score representing equipment's significance
        """
        # Calculate distance from point to beam path
        path_distance = self._calculate_beam_path_distance(
            point, beam.start, beam.end
        )

        # Proximity score (closer is better)
        # Use inverse exponential to give more weight to closer points
        proximity_score = np.exp(-path_distance / 50)  # 50m scaling factor

        # Signal contribution score
        # Normalize signal contribution
        signal_score = np.log1p(signal_contribution)  # Log transform to handle varying magnitudes

        # Beam length utilization score
        beam_length_score = 1 - (path_distance / beam.total_length)

        # Composite score with weighted components
        composite_score = (
                0.4 * proximity_score +  # 40% weight to proximity
                0.3 * signal_score +  # 30% weight to signal contribution
                0.3 * beam_length_score  # 30% weight to beam length utilization
        )

        return composite_score

    def _get_current_wind_direction(self, site_name, current_time):
        """Get wind direction for site at current timestep."""
        try:
            site_met_data = self.site_met_data.get(site_name, {})
            wind_dir_data = site_met_data.get("wind_direction", [])

            if not wind_dir_data:
                return None

            # Use cyclic indexing for wind data
            time_idx = int(current_time) % len(wind_dir_data)
            return wind_dir_data[time_idx]

        except Exception as e:
            logger.error(f"[PathLengthSensor._get_current_wind_direction] Error getting wind data: {e}")
            return None

    def _get_equipment_positions(self, site_name, site_obj):
        """Get positions of all equipment at the site."""
        equipment_positions = {}

        try:
            for comp_key, comp_data in site_obj.comp_dict.items():
                equipment_name = comp_data.get("equipment_name")
                position = comp_data.get("position")

                if equipment_name and position:
                    equipment_positions[equipment_name] = position

        except Exception as e:
            logger.error(f"[PathLengthSensor._get_equipment_positions] Error getting equipment positions: {e}")

        return equipment_positions

    def _get_component_keys_for_equipment(self, site_obj, equipment_name, current_time):
        """Get active component keys for specific equipment."""
        comp_keys = []

        for comp_key, comp_data in site_obj.comp_dict.items():
            if comp_data.get("equipment_name") == equipment_name:
                # Check if component has active emission
                active_emission = site_obj.emissions_df[
                    (site_obj.emissions_df["comp_key"] == comp_key) &
                    (site_obj.emissions_df["start_time"] <= current_time) &
                    (site_obj.emissions_df["end_time"] > current_time) &
                    (site_obj.emissions_df["repaired"] == False)
                    ]

                if not active_emission.empty:
                    comp_keys.append(comp_key)

        return comp_keys

    def write_beam_coverage_csv(self, current_time_min, coverage_records):
        """
        Save per-beam equipment coverage at the current timestep to a CSV file.
        Only writes the file if coverage_records is not empty.
        """
        if not coverage_records:
            logger.warning(f"[write_beam_coverage_csv] ⛔ No beam equipment coverage at t={current_time_min}")
            return

        logger.info(
            f"[write_beam_coverage_csv] Saving beam equipment coverage for program_name={self.program_name}, MC={self.mc_num}, timestep={current_time_min}"
        )

        df = pd.DataFrame(coverage_records)
        output_dir = os.path.join(
            "PostSimulationDebugAndAnalysis",
            "beam_coverage_summary",
            self.program_name,
            f"MC_{self.mc_num}"
        )
        os.makedirs(output_dir, exist_ok=True)

        filename = f"beam_level_temporal_coverage_t{int(current_time_min)}.csv"
        filepath = os.path.join(output_dir, filename)
        df.to_csv(filepath, index=False)

        logger.info(f"[write_beam_coverage_csv] ✅ Saved beam coverage summary with {len(df)} rows → {filepath}")


    def reset_signal_processing(self):
        """Reset signal processing state to initial values for path length sensors."""
        logger.info("[reset_signal_processing] Resetting background estimates and beam signal history")

        # Reset active puffs for each site
        self.active_puffs = {site: [] for site in self.sitedict}

        # Reset active emission indices
        self.active_emission_indices = {site: {} for site in self.sitedict}

        # Reset beam-specific signal processing structures
        self.puff_history = {}
        self.background_estimate = {}

        # Beam-specific signal history
        self.beam_signal_history = {site: deque(maxlen=self.background_min_history) for site in self.sitedict}

        # Reset beam episodes and tracking
        self.beam_episodes = {site: {} for site in self.sitedict}
        self.completed_beam_episodes = []

        # Reset beam contribution logging
        self.beam_contribution_log = []

        logger.info("[reset_signal_processing] Completed reset of path length sensor signal processing state")

    def _export_puff_snapshot(self, df_debug, site_name, current_time_min, rounded_time_min):
        """
        Saves the current snapshot of all active puffs at a site to CSV.
        """
        logger.debug(
            f"[PathLengthSensor._export_puff_snapshot] Writing puff snapshot for site={site_name} at t={current_time_min} min")

        df_debug["snapshot_time_min"] = current_time_min + 1
        df_debug["puff_age_sec"] = df_debug.get("puff_age_seconds", np.nan)
        df_debug["site"] = site_name
        df_debug.drop(columns=["puff_age_seconds"], inplace=True, errors="ignore")
        df_debug["puff_start_time"] = df_debug.get("t0", np.nan)
        df_debug.sort_values(by="puff_start_time", inplace=True)

        debug_dir = f"PostSimulationDebugAndAnalysis/debug_puffs/{self.program_name}/MC_{self.mc_num}"
        os.makedirs(debug_dir, exist_ok=True)

        file_path = f"{debug_dir}/debug_puffs_t{rounded_time_min + 1}_{site_name}.csv"

        df_debug.to_csv(file_path, index=False)

        logger.info(f"[PathLengthSensor._export_puff_snapshot] 🧪 Exported {len(df_debug)} puffs to: {file_path}")

    def _export_site_temporal_coverage(self, site_name, current_time_min, beam_totals, background_ppb):
        """
        PHASE 1: Export site-level temporal coverage with proper beam activation counting.
        - Count how many beams had total signal > background
        - Track these counts globally for temporal coverage calculation
        """
        logger.debug(f"[PHASE1_COVERAGE] Processing site: {site_name} at t={current_time_min}")

        # Count beams above background
        beam_ids_above_bg = [
            beam_id for beam_id, val in beam_totals.items()
            if beam_id != "_total_cpl" and val > background_ppb
        ]
        num_above_bg = len(beam_ids_above_bg)

        logger.critical(
            f"[DEBUG_ACTIVATION] t={current_time_min}, site={site_name}, "
            f"num_above_bg={num_above_bg}, before_update={dict(self.beam_activation_counts)}"
        )

        # ✅ Track counts globally, keyed by the integer num_above_bg
        self.beam_activation_counts[num_above_bg] = self.beam_activation_counts.get(num_above_bg, 0) + 1

        logger.critical(f"[DEBUG_ACTIVATION] after_update={dict(self.beam_activation_counts)}")

        if num_above_bg == 0:
            logger.debug(f"[PHASE1_COVERAGE] No beams above background at t={current_time_min} for {site_name}")
            return

        total_beams = self.simulation_total_sensors  # Reuse existing attribute
        fraction = round(num_above_bg / total_beams, 4) if total_beams > 0 else 0.0

        record = {
            "timestep_sec": int(current_time_min),
            "site_name": site_name,
            "beams_above_background": num_above_bg,
            "total_beams": total_beams,
            "fraction": fraction,
            "beam_ids_above_background": ",".join(beam_ids_above_bg),
            "beam_ids_total": ",".join(beam_totals.keys())
        }

        # Export per-timestep file
        output_dir = os.path.join(
            "PostSimulationDebugAndAnalysis",
            "site_temporal_coverage",
            self.program_name,
            f"MC_{self.mc_num}"
        )
        os.makedirs(output_dir, exist_ok=True)

        out_path = os.path.join(output_dir, f"site_level_temporal_coverage_t{int(current_time_min)}.csv")
        pd.DataFrame([record]).to_csv(out_path, index=False)

        logger.debug(f"[PHASE1_COVERAGE] ✅ Saved to {out_path}")

    def _export_detection_log(self, detection_log, current_time_min):
        """
        Saves site-level detection diagnostics at a timestep to CSV.
        Each row represents one equipment at a site with aggregate beam data.
        """
        logger.debug(f"[export_detection_log] Saving site-level beam detection log at t={current_time_min} min")

        if not detection_log:
            logger.warning(f"[export_detection_log] No detections to log at t={current_time_min}")
            return

        log_dir = os.path.join(
            "PostSimulationDebugAndAnalysis",
            "beam_detection_diagnostics",
            f"{self.program_name}_threshold_{int(self.detection_threshold_ppb)}ppb",
            f"MC_{self.mc_num}"
        )
        os.makedirs(log_dir, exist_ok=True)

        out_path = os.path.join(log_dir, f"beam_detection_log_t{int(current_time_min + 1)}.csv")

        df = pd.DataFrame(detection_log)

        # Round beam fraction column if exists
        if "beam_fraction" in df.columns:
            df["beam_fraction"] = df["beam_fraction"].round(3)
        else:
            logger.warning(
                f"[export_detection_log] ⚠️ 'beam_fraction' column not found in detection_log at t={current_time_min}")

        df.to_csv(out_path, index=False)

        logger.info(f"[export_detection_log] 🧾 Site-level beam detection log exported: {out_path}")

        for row in detection_log:
            debug_msg = f"[export_detection_log] Site={row.get('site_name')}, Equipment={row.get('equipment_name')}, "

            if "beams_above_background" in row and "beam_count" in row:
                debug_msg += f"Beams={row['beams_above_background']} / {row['beam_count']}, "

            if "total_signal_ppb_m" in row:
                debug_msg += f"Signal (ppb·m)={row['total_signal_ppb_m']:.2f}, "

            if "net_enhancement_ppb_m" in row:
                debug_msg += f"Enhancement (ppb·m)={row['net_enhancement_ppb_m']:.2f}, "

            debug_msg += f"→ Detected={row.get('detected')}"

            logger.debug(debug_msg)

    def _export_site_detection_summary(self, detected_sites, current_time_min):
        """
        Saves a summary CSV listing which sites had detections at the given timestep.
        """
        logger.debug(
            f"[PathLengthSensor._export_site_detection_summary] Logging site detections at t={current_time_min} sec"
        )

        if not detected_sites:
            logger.info(
                f"[PathLengthSensor._export_site_detection_summary] Skipping CSV at t={current_time_min} — no site detections"
            )
            return  # ⛔ Skip empty export

        output_dir = os.path.join(
            "PostSimulationDebugAndAnalysis",
            "site_detection_summary",
            f"{self.program_name}_threshold_{int(self.detection_threshold_ppb)}ppb",
            f"MC_{self.mc_num}"
        )
        os.makedirs(output_dir, exist_ok=True)

        df = pd.DataFrame({
            "timestep_sec": [current_time_min] * len(detected_sites),
            "site_name": detected_sites
        })

        out_path = os.path.join(output_dir, f"site_detection_t{int(current_time_min)}.csv")
        df.to_csv(out_path, index=False)

        logger.info(f"[PathLengthSensor._export_site_detection_summary] 🗂 Saved site detection summary to {out_path}")

    def save_site_detection_summary(self, total_timesteps):
        """
        Summarize how often each site was detected across all timesteps.
        Output is a CSV with one row per site showing its temporal coverage.

        Args:
            total_timesteps (int): Total number of timesteps in the simulation
        """
        logger.info("[PathLengthSensor.save_site_detection_summary] 🧾 Computing site-level temporal coverage summary")

        site_counts = defaultdict(int)

        # Count how many times each site was detected
        for timestep, site_list in self.site_detection_tracker.items():
            for site in site_list:
                site_counts[site] += 1

        rows = []
        for site, count in site_counts.items():
            fraction = count / total_timesteps
            rows.append({
                "site_name": site,
                "detection_count": count,
                "total_timesteps": total_timesteps,
                "temporal_coverage": round(fraction, 4)
            })

        if not rows:
            logger.warning("[PathLengthSensor.save_site_detection_summary] ⚠️ No site detections were recorded")
            return

        output_dir = os.path.join(
            "PostSimulationDebugAndAnalysis",
            "site_temporal_coverage",
            self.program_name,
            f"MC_{self.mc_num}"
        )
        os.makedirs(output_dir, exist_ok=True)

        out_path = os.path.join(output_dir, "site_detection_summary.csv")
        pd.DataFrame(rows).to_csv(out_path, index=False)

        logger.info(f"[PathLengthSensor.save_site_detection_summary] ✅ Site detection summary saved to: {out_path}")

    def save_equipment_sensor_positions(self):
        """
        Export equipment and sensor positions to CSV for spatial analysis and plotting.
        Creates a comprehensive mapping of all equipment and sensor components within each site.
        """
        logger.info(
            f"[save_equipment_sensor_positions] Exporting spatial layout for program '{self.program_name}', MC {self.mc_num}"
        )

        position_records = []

        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]

            # ✅ Validate and unpack site dimensions (no fallback)
            site_dims = site_data["site_dimensions"]
            assert isinstance(site_dims, tuple) and len(site_dims) == 2, \
                f"[save_equipment_sensor_positions] site_dimensions must be a (width, height) tuple, got: {site_dims}"
            site_width, site_height = site_dims

            # Export equipment positions
            if hasattr(site_obj, 'comp_dict') and site_obj.comp_dict:
                for comp_key, comp_data in site_obj.comp_dict.items():
                    position = comp_data.get("position", [0, 0, 0])
                    equipment_name = comp_data.get("equipment_name", "unknown")
                    comp_type = comp_data.get("type", "unknown")

                    position_records.append({
                        "site_name": site_name,
                        "site_width": site_width,
                        "site_height": site_height,
                        "object_type": "equipment",
                        "object_name": equipment_name,
                        "component_key": comp_key,
                        "component_type": comp_type,
                        "x_coord": position[0],
                        "y_coord": position[1],
                        "z_coord": position[2],
                        "sensor_id": None,
                        "detection_threshold_ppb": None
                    })

            # Export spectrometer and retroreflector positions
            sensors = self.sensor_locations.get(site_name, [])
            for sensor_idx, sensor in enumerate(sensors):
                # Determine sensor type and create appropriate ID
                if sensor.sensor_type == "path_length_spectrometer":
                    sensor_type = "spectrometer"
                    sensor_id = f"Spectrometer_{sensor_idx + 1}"
                elif sensor.sensor_type == "path_length_retroreflector":
                    sensor_type = "retroreflector"
                    sensor_id = f"Retroreflector_{sensor_idx + 1}"
                else:
                    continue  # Skip unrecognized sensor types

                position_records.append({
                    "site_name": site_name,
                    "site_width": site_width,
                    "site_height": site_height,
                    "object_type": "path_length_sensor",
                    "object_name": f"{site_name}_{sensor_id}",
                    "component_key": None,
                    "component_type": sensor_type,
                    "x_coord": sensor.x_coord,
                    "y_coord": sensor.y_coord,
                    "z_coord": sensor.z_coord,
                    "sensor_id": sensor_id,
                    "detection_threshold_ppb": self.detection_threshold_ppb
                })

            # Optional: Add beam paths for visualization
            site_beams = self.site_beams.get(site_name, [])
            for beam_idx, beam in enumerate(site_beams):
                position_records.append({
                    "site_name": site_name,
                    "site_width": site_width,
                    "site_height": site_height,
                    "object_type": "beam_path",
                    "object_name": beam.beam_id,
                    "component_key": None,
                    "component_type": "path_length_beam",
                    "x_coord": beam.start[0],
                    "y_coord": beam.start[1],
                    "z_coord": beam.start[2],
                    "beam_end_x": beam.end[0],
                    "beam_end_y": beam.end[1],
                    "beam_end_z": beam.end[2],
                    "beam_length_m": beam.total_length,
                    "beam_direction_deg": beam.angle_deg,
                    "sensor_id": None,
                    "detection_threshold_ppb": None
                })

            # Create output directory with MC number in the folder name
            output_dir = os.path.join(
                "PostSimulationDebugAndAnalysis",
                "spatial_layout",
                f"{self.program_name}_MC_{self.mc_num}"
            )
            os.makedirs(output_dir, exist_ok=True)

            # Save to CSV with unique filename
            df = pd.DataFrame(position_records)
            filename = f"equipment_sensor_positions_MC_{self.mc_num}.csv"
            filepath = os.path.join(output_dir, filename)
            df.to_csv(filepath, index=False)

            logger.info(
                f"[save_equipment_sensor_positions] ✅ Saved {len(position_records)} position records to {filepath}")

            # Log summary statistics
            equipment_names = df[df["object_type"] == "equipment"]["object_name"].unique()
            equipment_count = len(equipment_names)
            spectrometer_count = len(df[df["component_type"] == "spectrometer"])
            retroreflector_count = len(df[df["component_type"] == "retroreflector"])
            beam_count = len(df[df["object_type"] == "beam_path"])

            logger.info(
                f"[save_equipment_sensor_positions] Summary: "
                f"{equipment_count} equipment, "
                f"{spectrometer_count} spectrometers, "
                f"{retroreflector_count} retroreflectors, "
                f"{beam_count} beam paths across {len(self.sitedict)} sites"
            )

    def save_beam_contributions(self, current_time_min):
        """
        Batched version for PathLengthSensor — uses gaussian_puff_concentration_torch_path_length().
        Saves debug CSVs with detailed puff-to-beam contributions.

        Output:
          - c_ppb_raw : true simulated concentration (ppb, no censoring)
          - beam_totals_ppb : per-beam average concentrations (directly comparable to point sensors)
          - beam_eq_signal : per-beam contributions broken down by equipment
        """
        logger.warning(f"[save_beam_contributions] Received current_time_min={current_time_min:.2f} (unit: min)")

        start = time.perf_counter()

        # Prepare output folders
        output_dir = os.path.join(
            "PostSimulationDebugAndAnalysis",
            "debug_beam_contributions",
            self.program_name,
            f"MC_{self.mc_num}"
        )
        os.makedirs(output_dir, exist_ok=True)

        for site_name, site_data in self.sitedict.items():
            active_puffs = self.active_puffs.get(site_name, [])
            if not active_puffs:
                logger.warning(
                    f"[save_beam_contributions] ⛔ No active puffs for site={site_name} at t={current_time_min}"
                )
                continue

            beams = self.site_beams.get(site_name, [])
            logger.info(f"[save_beam_contributions] ➕ Found {len(beams)} beams for site={site_name}")

            # Convert puffs to tensors
            puff_tensor_dict = {
                key: torch.tensor([puff[key] for puff in active_puffs], dtype=torch.float32)
                for key in ["x0", "y0", "z0", "t0", "q", "wind_speed", "wind_direction"]
            }

            # Build full list of beam segments
            all_segments = []
            beam_segment_map = []  # (beam_idx, seg_idx, beam_obj, segment_pos)
            for beam_idx, beam in enumerate(beams):
                for seg_idx, seg_pos in enumerate(beam.get_segments()):
                    all_segments.append(seg_pos)
                    beam_segment_map.append((beam_idx, seg_idx, beam, seg_pos))

            seg_tensor = {
                "x": torch.tensor([s[0] for s in all_segments], dtype=torch.float32),
                "y": torch.tensor([s[1] for s in all_segments], dtype=torch.float32),
                "z": torch.tensor([s[2] for s in all_segments], dtype=torch.float32)
            }

            # Run batched puff dispersion calculation
            c_ppb_tensor = gaussian_puff_concentration_torch_path_length(
                puff_tensor_dict, seg_tensor, current_time_min
            )
            c_ppb = c_ppb_tensor.numpy()  # shape: (num_segments, num_puffs)

            # Per-site beam totals
            beam_totals_ppb = {}
            # ✅ NEW: per-equipment contributions
            beam_eq_signal = {}

            rows = []

            # Loop through all segments and puffs
            for seg_global_idx, (beam_idx, seg_idx, beam, segment_pos) in enumerate(beam_segment_map):
                for puff_idx, puff in enumerate(active_puffs):
                    c_ppb_val = c_ppb[seg_global_idx, puff_idx]

                    # Ignore negatives only
                    if c_ppb_val <= 0:
                        continue

                    c_ppb_raw = float(c_ppb_val)

                    # Accumulate per-beam concentration (ppb)
                    beam_totals_ppb[beam.beam_id] = beam_totals_ppb.get(beam.beam_id, 0.0) + c_ppb_raw

                    # ✅ NEW: track contributions by equipment
                    equip_name = puff.get("equipment_name")
                    if equip_name:
                        if beam.beam_id not in beam_eq_signal:
                            beam_eq_signal[beam.beam_id] = {}
                        beam_eq_signal[beam.beam_id][equip_name] = (
                                beam_eq_signal[beam.beam_id].get(equip_name, 0.0) + c_ppb_raw
                        )

                    # Debug log (optional)
                    logger.debug(
                        f"[BEAM_CONC] t={current_time_min:.1f} min | site={site_name} | beam={beam.beam_id} | "
                        f"seg_idx={seg_idx} | raw={c_ppb_raw:.4f} | equip={equip_name}"
                    )

                    rows.append({
                        "timestep_sec": current_time_min + 1,
                        "beam_id": beam.beam_id,
                        "beam_segment_idx": seg_idx,
                        "site": site_name,
                        "puff_id": puff.get("puff_id"),
                        "comp_key": puff.get("comp_key"),
                        "equipment_name": equip_name,
                        "q_kg": puff.get("q_kg"),
                        "flux_g_s": puff.get("flux_g_s"),
                        "beam_start_x": beam.start[0],
                        "beam_start_y": beam.start[1],
                        "beam_start_z": beam.start[2],
                        "beam_end_x": beam.end[0],
                        "beam_end_y": beam.end[1],
                        "beam_end_z": beam.end[2],
                        "segment_x": segment_pos[0],
                        "segment_y": segment_pos[1],
                        "segment_z": segment_pos[2],
                        "c_ppb": c_ppb_raw,
                        "beam_length_m": beam.total_length,
                        "beam_direction_deg": beam.angle_deg,
                        "puff_age_sec": current_time_min + 1 - puff.get("t0", 0)
                    })

            # Save results
            if rows:
                logger.critical(
                    f"[BEAM_TOTALS_DETECT] t={current_time_min}, site={site_name}, totals={beam_totals_ppb}"
                )

                # Store per-site totals and per-equipment signals for detection phase
                if not hasattr(self, "site_beam_totals"):
                    self.site_beam_totals = {}
                if not hasattr(self, "site_beam_eq_signals"):
                    self.site_beam_eq_signals = {}

                self.site_beam_totals[site_name] = beam_totals_ppb
                self.site_beam_eq_signals[site_name] = beam_eq_signal

                # Save CSV for debugging
                site_folder = os.path.join(output_dir, site_name)
                os.makedirs(site_folder, exist_ok=True)
                file_path = os.path.join(site_folder, f"beam_all_t{int(current_time_min)}.csv")
                pd.DataFrame(rows).to_csv(file_path, index=False)
                logger.info(f"[save_beam_contributions] ✅ Saved {len(rows)} rows to {file_path}")

        end = time.perf_counter()
        logger.info(f"[save_beam_contributions] ⏱ Total time = {end - start:.4f} seconds")


    def detect_emissions(self, current_time, repair=None):
        """
        Main detection routine for path length sensors (post-physics-limiting).
        Now relies directly on beam_totals from save_beam_contributions().
        """

        logger.critical(f"[DETECTION] detect_emissions() at t={current_time}, repair={repair is not None}")
        start = time.perf_counter()

        detected_sites = []
        detected_components = {}
        detected_equipment = {}

        # === First timestep initialization ===
        if int(current_time) == 0:
            self.site_puff_dt = {}
            self.beam_signal_history = {site_name: deque(maxlen=self.background_min_history)
                                        for site_name in self.sitedict}
            self.beam_episodes = {site_name: {} for site_name in self.sitedict}
            logger.info(f"[detect_emissions] Initialized beam signal history")

        # === Compute puff timing per site ===
        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]
            dmin = self.compute_dmin_per_site(site_obj, site_name)
            wind_array = np.array(self.site_met_data[site_name]["wind_speed"])
            u_90 = np.percentile(wind_array, 90)
            geometric_dt = dmin / (2 * u_90)
            puff_dt = min(self.time.delta_t, geometric_dt)
            self.site_puff_dt[site_name] = puff_dt
            logger.debug(f"[PUFF_TIMING] {site_name}: puff_dt={puff_dt:.4f}")

        rounded_time = int(round(current_time))
        self.active_emission_indices = {site: {} for site in self.sitedict}

        # === Puff generation and expiration ===
        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]
            self._create_puffs_from_emissions(site_name, site_obj, current_time)
            self._expire_old_puffs(site_name, current_time)

        # === Save beam contributions ===
        self.save_beam_contributions(current_time)

        detection_log = []
        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]

            # ✅ Pull beam_totals directly from save_beam_contributions()
            beam_totals = getattr(self, "site_beam_totals", {}).get(site_name, {})
            logger.critical(f"[BEAM_TOTALS_DETECT] t={current_time}, site={site_name}, totals={beam_totals}")

            if not beam_totals:
                logger.warning(f"[detect_emissions] No beam signals for site '{site_name}' — skipping")
                continue

            # # === NEW: Temporal coverage counting ===
            # for beam_id, beam_signal in beam_totals.items():
            #     # Count a beam as active if it has any positive signal
            #     if beam_signal > 0:
            #         self.beam_activation_counts[beam_id] += 1

            num_above_bg = sum(1 for beam_signal in beam_totals.values() if beam_signal > 0)
            self.beam_activation_counts[num_above_bg] = self.beam_activation_counts.get(num_above_bg, 0) + 1

            # ✅ Debug logging (insert right here)
            logger.critical(
                f"[COVERAGE_FIX] t={rounded_time}, site={site_name}, "
                f"num_above_bg={num_above_bg}, "
                f"count={self.beam_activation_counts[num_above_bg]}"
            )

            site_max_signal = max(beam_totals.values())
            site_avg_signal = np.mean(list(beam_totals.values()))
            self.beam_signal_history[site_name].append(site_avg_signal)

            history_len = len(self.beam_signal_history[site_name])
            background_ppb = np.mean(self.beam_signal_history[site_name]) \
                if history_len >= self.background_min_history else 0.0

            self._export_site_temporal_coverage(site_name, rounded_time, beam_totals, background_ppb)

            if background_ppb == 0.0:
                logger.warning(f"[DETECTION] Skipping at t={rounded_time} — background not ready")
                continue

            enhancement = max(0.0, site_max_signal - background_ppb)

            # === Beam episode tracking ===
            detecting_beams = {}
            persistent_beams = []

            for beam_id, beam_signal in beam_totals.items():
                beam_enhancement = beam_signal - background_ppb
                logger.critical(
                    f"[DEBUG_DETECT] t={rounded_time}, site={site_name}, beam={beam_id}, signal={beam_signal:.3f}, bg={background_ppb:.3f}, enhancement={beam_enhancement:.3f}, threshold={self.detection_threshold_ppb}")
                if beam_enhancement >= self.detection_threshold_ppb:
                    detecting_beams[beam_id] = beam_enhancement
                    ep = self.beam_episodes[site_name].setdefault(beam_id, {
                        'start_time': rounded_time, 'duration': 0, 'active': True,
                        'max_enhancement': beam_enhancement
                    })
                    if ep['active']:
                        ep['duration'] += 1
                        ep['max_enhancement'] = max(ep['max_enhancement'], beam_enhancement)
                    else:
                        ep.update({'start_time': rounded_time, 'duration': 1, 'active': True,
                                   'max_enhancement': beam_enhancement})
                else:
                    if beam_id in self.beam_episodes[site_name] and self.beam_episodes[site_name][beam_id]['active']:
                        self.beam_episodes[site_name][beam_id]['active'] = False

            for beam_id, ep in self.beam_episodes[site_name].items():
                if ep['active'] and ep['duration'] >= self.episode_threshold_timesteps:
                    persistent_beams.append(beam_id)

            detected = len(persistent_beams) >= 1
            logger.critical(f"[EPISODES] {site_name}: Detected={detected}, "
                            f"persistent_beams={persistent_beams}")
            # === Record detection history per site ===
            if site_name not in self.site_detection_tracker:
                self.site_detection_tracker[site_name] = []

            self.site_detection_tracker[site_name].append({
                "time": rounded_time,
                "detected": detected,
                "persistent_beams": list(persistent_beams)
            })

            # This way
            # === EARLY FILTER: Exclude already repaired components BEFORE attribution ===
            site_em_df = site_obj.emissions_df
            for comp_key in list(site_obj.comp_dict.keys()):
                if site_em_df.loc[site_em_df["comp_key"] == comp_key, "repaired"].eq(True).any():
                    # Mark this component as skipped for attribution
                    logger.debug(f"[REPAIR_FILTER] Skipping repaired component {comp_key} at site {site_name}")

            # === Equipment attribution ===
            if detected:
                detected_sites.append(site_name)
                log_rows, detected_comp_keys, equipment_beam_coverage = self._locate_probable_equipment(
                    site_name=site_name,
                    site_obj=site_obj,
                    rounded_time_min=rounded_time,
                    # beam_eq_signal={},  # Not needed for detection — we’re using beam_totals now
                    beam_eq_signal=getattr(self, "site_beam_eq_signals", {}).get(site_name, {}),
                    site_signal_ppb=site_max_signal,
                    background_ppb=background_ppb,
                    persistent_beams=persistent_beams,
                    temporal_coverage=0.0  # can still compute if needed
                )

                # === Attribution history per component ===
                for comp_key in detected_comp_keys:
                    self.attribution_history[comp_key].append(True)
                for comp_key in site_obj.comp_dict:
                    if comp_key not in detected_comp_keys:
                        self.attribution_history[comp_key].append(False)

                # === Attribution history per equipment ===
                for eq_name in equipment_beam_coverage:
                    self.equipment_attribution_history[eq_name].append(True)
                    logger.critical(f"[EQUIP_ATTRIB] t={current_time}, Equipment={eq_name} - DETECTED NOW")
                    if eq_name not in self.equipment_persistent_timestep:
                        self.equipment_persistent_timestep[eq_name] = rounded_time
                        logger.critical(f"[EQUIP_PERSISTENCE] First detection for '{eq_name}' at t={rounded_time}")

                all_eq_names = {comp["equipment_name"] for comp in site_obj.comp_dict.values()}
                for eq_name in all_eq_names:
                    if eq_name not in equipment_beam_coverage:
                        self.equipment_attribution_history[eq_name].append(False)

                # === Filter out already repaired components ===
                site_em_df = site_obj.emissions_df
                detected_comp_keys = [
                    c for c in detected_comp_keys
                    if site_em_df.loc[site_em_df["comp_key"] == c, "repaired"].eq(False).any()
                ]

                # === Queue repairs for still-active components ===
                if detected_comp_keys:
                    detected_components[site_name] = detected_comp_keys
                    assert repair is not None and hasattr(repair, "queue_repair"), "[FATAL] Repair method missing"

                    for comp_key in detected_comp_keys:
                        logger.critical(f"[DEBUG_REPAIR_LOOP] Trying to queue repair for comp_key={comp_key}")

                        # emission_idx = self.active_emission_indices[site_name].get(comp_key)
                        repair.queue_repair(site_name, comp_key, current_time) # waiting for this to work

                detection_log.extend(log_rows)

        # === Export logs and summaries ===
        if detection_log:
            self._export_detection_log(detection_log, current_time)
        self._export_site_detection_summary(detected_sites, current_time)

        # === Build detected_equipment mapping ===
        detected_equipment = {
            site: [
                self.sitedict[site]["parameters"].comp_dict[c]["equipment_name"]
                for c in comps if c in self.sitedict[site]["parameters"].comp_dict
            ]
            for site, comps in detected_components.items()
        }

        # === Build persistence summary ===
        equipment_persistence = {}
        required_timesteps = int(self.persistence_window_seconds / self.time.delta_t)
        for eq_name, history in self.equipment_attribution_history.items():
            equipment_persistence[eq_name] = {
                "persistent": history.count(True) >= required_timesteps,
                "history_count": history.count(True),
                "required": required_timesteps
            }

        end = time.perf_counter()
        logger.info(f"[detect_emissions] Total time = {end - start:.4f} sec")

        return {
            "detected_sites": detected_sites,
            "detected_components": detected_components,
            "detected_equipment": detected_equipment,
            "equipment_persistence": equipment_persistence
        }

    def detect(self, time, gas_field=None, emissions=None, site_met_data=None, current_time_step=None, repair=None):
        """
        Framework-compatible detection wrapper for path length sensors.

        Args:
            time: Time object or current time step value
            gas_field: Gas field object
            emissions: Emissions data
            site_met_data: Site meteorological data
            current_time_step: Current time step in the simulation
            repair: Optional repair interface

        Returns:
            dict: Dictionary of detection results
        """
        logger.warning(f"[🧪 PathLengthSensor.detect] 🚨 This is the REAL detect() at runtime")

        print(f"[DEBUG] PathLengthSensor.detect called at {current_time_step}")
        print(f"[🧪 DEBUG ENTRY] PathLengthSensor.detect called with time={time}, current_time_step={current_time_step}")

        if current_time_step is None:
            if hasattr(time, 'current_time'):
                current_time_step = time.current_time
                logger.info(
                    f"[detect] Using time resolution: {getattr(time, 'time_unit', 'unknown')} — current_time_step = {current_time_step}"
                )
                print(f"[🧪 DEBUG] Using time.current_time: {current_time_step}")
            else:
                current_time_step = time  # Assume time is passed directly as time step
                print(f"[🧪 DEBUG] Using time directly as time step: {current_time_step}")

        # Update references to ensure we're using the latest data
        if gas_field is not None:
            print(f"[🧪 DEBUG] Updating gas_field reference")
            self.gas_field = gas_field

        if site_met_data is not None:
            print(
                f"[🧪 DEBUG] Processing site_met_data with keys: {list(site_met_data.keys()) if isinstance(site_met_data, dict) else 'Not a dict'}")
            logger.info(
                f"[PathLengthSensor.detect] site_met_data passed in has keys: {list(site_met_data.keys()) if isinstance(site_met_data, dict) else 'Not a dict'}"
            )
            self.site_met_data = site_met_data
            logger.info(
                f"[PathLengthSensor.detect] self.site_met_data keys after assignment: {list(self.site_met_data.keys()) if isinstance(self.site_met_data, dict) else 'Not a dict'}"
            )

        # Check emissions
        if emissions is not None:
            print(f"[🧪 DEBUG] Emissions data provided: {type(emissions)}")
            if isinstance(emissions, pd.DataFrame):
                print(f"[🧪 DEBUG] Storing emissions DataFrame with {len(emissions)} rows")
                self.emissions_df = emissions

        # Store the repair object if provided
        if repair is not None:
            self.repair = repair
            logger.info(f"[detect] 🔧 Stored repair object in PathLengthSensor: ID={id(repair)}")
            print(f"[🧪 DEBUG] Stored repair object with ID {id(repair)}")

        # Run detection
        print(f"[🧪 DEBUG] Calling detect_emissions at time step {current_time_step}")
        logger.info(f"[detect] Calling detect_emissions at time step {current_time_step}")

        return self.detect_emissions(current_time_step, repair=repair)

    def action(self, results=None, time=None, current_time_step=None, emit_inds=None, site_met_data=None):
        """
        Take action based on detection results (dispatch repairs) for path length sensors.
        Required for framework compatibility.

        Args:
            results (dict, optional): Detection results from previous detection
            time (object, optional): Time object
            current_time_step (float, optional): Current simulation time step
            emit_inds (list, optional): Emission indices to dispatch
            site_met_data (dict, optional): Meteorological data for sites
        """
        logger = logging.getLogger(__name__)

        equipment_components = defaultdict(list)

        # Critical logging for tracking method entry
        logger.critical(f"[EQUIPMENT_DISPATCH] action() called at t={current_time_step}, emit_inds={emit_inds}")

        # Update site meteorological data if provided
        if hasattr(self, 'site_met_data') and isinstance(site_met_data, dict):
            self.site_met_data = site_met_data

        # Determine current time step
        if current_time_step is None and time is not None and hasattr(time, 'current_time'):
            current_time_step = time.current_time

        # Logging for action method
        logger.info(f"[PathLengthSensor.action] Action called at time step {current_time_step}")
        logger.info(f"[PathLengthSensor.action] Results provided: {results is not None}")

        # Check dispatch object availability
        has_dispatch = hasattr(self, 'dispatch_object') and self.dispatch_object is not None
        logger.info(f"[PathLengthSensor.action] Has dispatch_object: {has_dispatch}")
        if has_dispatch:
            logger.info(f"[PathLengthSensor.action] Dispatch object type: {type(self.dispatch_object)}")

            # Perform detection if no results provided
            if results is None:
                logger.info(f"[PathLengthSensor.action] No results provided, performing detection")
                results = self.detect(
                    time=time,
                    gas_field=self.gas_field,
                    site_met_data=site_met_data,
                    current_time_step=current_time_step
                )

                detected_sites = results.get('detected_sites', [])
                detected_comps = results.get('detected_components', {})
                logger.info(
                    f"[PathLengthSensor.action] Detection performed, "
                    f"{len(detected_sites)} site(s), "
                    f"{sum(len(v) for v in detected_comps.values())} component(s) detected"
                )

            # Prepare emission indices
            emit_inds = emit_inds or []
            if results:
                for comp_list in results.get('detected_components', {}).values():
                    emit_inds.extend(comp_list)

            logger.debug(f"[PathLengthSensor.action] 🔍 Emission indices to dispatch: {emit_inds}")

        # Wind logging for all sites
        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]
            met_data = getattr(site_obj, 'site_met_data', {})

            # Fixed wind data access with cyclic indexing
            wind_speed_data = met_data.get("wind_speed", [])
            wind_dir_data = met_data.get("wind_direction", [])

            if len(wind_speed_data) == 0:
                wind_speed, wind_dir = 0.0, 0.0
                idx = int(current_time_step)
            else:
                idx = int(current_time_step) % len(wind_speed_data)
                wind_speed = wind_speed_data[idx]
                wind_dir = wind_dir_data[idx]

            if not hasattr(self, "wind_logs"):
                self.wind_logs = {}
            if site_name not in self.wind_logs:
                self.wind_logs[site_name] = []

            self.wind_logs[site_name].append({
                "timestep_sec": idx,
                "wind_speed_mps": wind_speed,
                "wind_direction_deg": wind_dir
            })

        # Equipment-level dispatching logic
        if emit_inds and self.dispatch_object is not None:
            logger.info(f"[PathLengthSensor.action] 🔍 Starting beam-level dispatch diagnostics")
            logger.critical(f"[EQUIPMENT_DISPATCH] emit_inds contains: {emit_inds}")
            logger.critical(f"[EQUIPMENT_DISPATCH] Number of components to repair: {len(emit_inds)}")

            # STEP 1: Count components per equipment for diagnostics
            equipment_component_count = defaultdict(int)
            for comp_key in emit_inds:
                for site_name, site_data in self.sitedict.items():
                    site_obj = site_data["parameters"]
                    site_df = site_obj.emissions_df
                    match = site_df[site_df["comp_key"] == comp_key]

                    if not match.empty:
                        equipment_name = match.iloc[0]["equipment_name"]
                        equipment_component_count[equipment_name] += 1
                        break

            logger.critical(f"[EQUIPMENT_DISPATCH] Components per equipment: {dict(equipment_component_count)}")
            logger.critical(
                f"[EQUIPMENT_DISPATCH] Total equipment with components: {len(equipment_component_count)}")

            # STEP 2: Group components by equipment with full details
            logger.critical(f"[EQUIPMENT_DISPATCH] Starting equipment-level grouping...")

            for comp_key in emit_inds:
                for site_name, site_data in self.sitedict.items():
                    site_obj = site_data["parameters"]
                    site_df = site_obj.emissions_df
                    match = site_df[site_df["comp_key"] == comp_key]

                    if not match.empty:
                        row = match.iloc[0]
                        equipment_name = row["equipment_name"]

                        equipment_components[equipment_name].append({
                            'comp_key': comp_key,
                            'site_name': site_name,
                            'emission_idx': match.index[0],
                            'row': row
                        })
                        break

            logger.critical(f"[EQUIPMENT_DISPATCH] Grouped into {len(equipment_components)} equipment:")
            for equipment_name, components in equipment_components.items():
                comp_keys = [c['comp_key'] for c in components]
                logger.critical(
                    f"[EQUIPMENT_DISPATCH] - {equipment_name}: {len(components)} components {comp_keys}")

        # STEP 3: Equipment-level persistence checking and repair
        logger.critical(f"[EQUIPMENT_DISPATCH] Starting equipment-level persistence checking...")

        for equipment_name, components in equipment_components.items():
            logger.critical(
                f"[EQUIPMENT_DISPATCH] Processing equipment={equipment_name} with {len(components)} components")

            # Check persistence ONCE per equipment (not per component)
            equip_history = self.equipment_attribution_history.get(equipment_name, deque())
            persistence_window_seconds = self.persistence_window_seconds
            dt_seconds = self.time.delta_t
            required_timesteps = max(1, int(persistence_window_seconds / dt_seconds))
            is_persistent = equip_history.count(True) >= required_timesteps

            if is_persistent and equipment_name not in self.equipment_persistent_timestep:
                self.equipment_persistent_timestep[equipment_name] = current_time_step
                logger.info(
                    f"[DetectionTime] Equipment '{equipment_name}' passed persistence threshold at timestep {current_time_step}")

            logger.critical(
                f"[EQUIPMENT_DISPATCH] Equipment {equipment_name}: persistent={is_persistent}, history={equip_history.count(True)}/{required_timesteps}")

            if is_persistent:
                # Compare detected vs all active components for diagnostics
                all_active_components = self.find_all_active_components_for_equipment(equipment_name,
                                                                                      current_time_step)
                detected_comp_keys = [c['comp_key'] for c in components]
                all_active_comp_keys = [c['comp_key'] for c in all_active_components]

                logger.critical(
                    f"[EQUIPMENT_DISPATCH] {equipment_name} - Detected: {len(components)} {detected_comp_keys}")
                logger.critical(
                    f"[EQUIPMENT_DISPATCH] {equipment_name} - All Active: {len(all_active_components)} {all_active_comp_keys}")

                # Process ALL active components (not just detected ones)
                logger.critical(
                    f"[EQUIPMENT_DISPATCH] Processing ALL {len(all_active_components)} active components for {equipment_name}")

                repaired_count = 0
                for comp_info in all_active_components:
                    comp_key = comp_info['comp_key']
                    site_name = comp_info['site_name']
                    emission_idx = comp_info['emission_idx']
                    row = comp_info['row']

                    logger.critical(f"[EQUIPMENT_DISPATCH] - Processing component {comp_key}")

                    # Components from find_all_active_components are already filtered for:
                    # - active, not repaired, reparable
                    # Just check if has puffs (emission actually exists in simulation)
                    site_puffs = self.active_puffs.get(site_name, [])
                    has_puffs = any(puff.get("comp_key") == comp_key for puff in site_puffs)

                    if not has_puffs:
                        logger.warning(f"[EQUIPMENT_DISPATCH] ❌ Skipping {comp_key} - no puffs in simulation")
                        continue

                    logger.critical(
                        f"[BABY_STEP_22] 🚨 Dispatch repair object ID at time {current_time_step}: {id(self.dispatch_object)}")

                    # Attempt repair
                    try:
                        repaired = self.dispatch_object.repair_emission_by_index(
                            site_key=site_name,
                            emission_idx=emission_idx,
                            current_time=current_time_step
                        )

                        if repaired:
                            dispatch_record = {
                                'timestep': current_time_step,
                                'site': site_name,
                                'equipment': equipment_name,
                                'comp_key': comp_key,
                                'emission_idx': emission_idx,
                                'repair_successful': True
                            }
                            self.repair_dispatches.append(dispatch_record)
                            repaired_count += 1
                            logger.critical(f"[EQUIPMENT_DISPATCH] ✅ Repaired {comp_key}")
                        else:
                            logger.warning(f"[EQUIPMENT_DISPATCH] ❌ Repair failed for {comp_key}")

                    except Exception as e:
                        logger.error(f"[EQUIPMENT_DISPATCH] Error repairing {comp_key}: {e}")

                logger.critical(
                    f"[EQUIPMENT_DISPATCH] Equipment {equipment_name}: Successfully repaired {repaired_count}/{len(all_active_components)} components")
            else:
                logger.warning(
                    f"[EQUIPMENT_DISPATCH] ❌ Skipping equipment '{equipment_name}' - lacks persistence")

        # Finalize dispatch process
        logger.info(
            f"[PathLengthSensor.action] ✅ Equipment-level dispatch completed at time step {current_time_step}")

        # Check for actual repairs this timestep
        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]
            site_df = site_obj.emissions_df

            new_repairs = site_df[(site_df['end_time'] == current_time_step) & (site_df['repaired'] == True)]
            if not new_repairs.empty:
                logger.critical(
                    f"[DEBUG_ACTUAL_REPAIRS] t={current_time_step}: Found {len(new_repairs)} actual repairs in site {site_name}")
                for _, repair_row in new_repairs.iterrows():
                    logger.critical(
                        f"[DEBUG_ACTUAL_REPAIRS] → {repair_row['comp_key']}: start={repair_row['start_time']}, repair={repair_row['end_time']}")

        # Return empty dictionary to maintain framework compatibility
        return {}

    def _export_time_to_detection_summary(self):
        """
        Export time to detection summary for path length sensors.
        Tracks how long it took to detect equipment based on beam signals.
        """
        logger.info("[DEBUG] 🔍 Entered _export_time_to_detection_summary()")

        logger.critical(f"[DEBUG_EXPORT] Exporting CSV with program_name='{self.program_name}', mc_num={self.mc_num}'")

        records = []
        logger.info(f"[DEBUG] Contents of equipment_persistent_timestep: {self.equipment_persistent_timestep}")

        for site_name, site_data in self.sitedict.items():
            emissions_df = site_data["parameters"].emissions_df

            # Loop through equipment that were actually selected (i.e., have persistent detections)
            for equipment, persistent_time in self.equipment_persistent_timestep.items():
                # Filter all components from this equipment
                comp_df = emissions_df[emissions_df["equipment_name"] == equipment]

                if comp_df.empty:
                    continue

                # Get the first emitting component (for attribution)
                first_idx = comp_df["start_time"].idxmin()
                first_comp_row = comp_df.loc[first_idx]

                first_comp_key = first_comp_row["comp_key"]
                first_start_time = first_comp_row["start_time"]

                if persistent_time >= first_start_time:
                    time_to_detect = persistent_time - first_start_time

                    # Construct attribution window
                    persistence_window_seconds = self.persistence_window_seconds
                    persistent_time = int(persistent_time)  # Ensure integer
                    attribution_window = list(
                        range(persistent_time - persistence_window_seconds + 1, persistent_time + 1)
                    )

                    records.append({
                        "site": site_name,
                        "equipment": equipment,
                        "first_contributing_component": first_comp_key,
                        "component_start_time": first_start_time,
                        "equipment_selected_time": persistent_time,
                        "time_to_detection_seconds": int(time_to_detect),
                        "attribution_window": attribution_window,
                        "attribution_count": len(attribution_window),
                        "persistence_window_seconds": persistence_window_seconds,
                        # Add beam-specific metadata
                        "detection_method": "path_length_sensor",
                        "beam_count": len(self.site_beams.get(site_name, [])),
                        "total_beam_signal_ppb_m": max(
                            beam_data.get('_total_cpl', 0.0)
                            for beam_data in self.beam_eq_signal.get(site_name, {}).values()
                            if not str(beam_data).startswith('_')
                        )
                    })

        logger.info(f"[DEBUG] Records found for export: {len(records)}")

        # Export
        if records:
            df = pd.DataFrame(records)
            output_dir = os.path.join(
                "PostSimulationDebugAndAnalysis",
                "time_to_detection_summary",
                self.program_name,
                f"MC_{self.mc_num}"
            )
            os.makedirs(output_dir, exist_ok=True)
            df.to_csv(os.path.join(output_dir, "time_to_detection.csv"), index=False)
            logger.info(f"[EXPORT] Exported time to detection for {len(df)} equipment detections.")

    def export_wind_logs(self, output_dir):
        """
        [export_wind_logs] Save wind speed and direction logs per site to CSV for path length sensors.

        Args:
            output_dir (str): Directory path to save wind log CSV files
        """
        if not hasattr(self, "wind_logs"):
            logger.warning("[PathLengthSensor.export_wind_logs] ⚠️ No wind logs found.")
            return

        os.makedirs(output_dir, exist_ok=True)

        for site_name, log_entries in self.wind_logs.items():
            df = pd.DataFrame(log_entries)
            filename = f"wind_log_{site_name}_path_length.csv"
            filepath = os.path.join(output_dir, filename)
            df.to_csv(filepath, index=False)
            logger.info(f"[PathLengthSensor.export_wind_logs] 💨 Saved wind log for {site_name} → {filepath}")

    def write_batch_debug_data(self):
        """[write_batch_debug_data] Write all collected debug data efficiently at simulation end for path length sensors."""
        logger.info(f"[write_batch_debug_data] Writing batch debug data for MC {self.mc_num}")

        # Write puff snapshots as single compressed file
        if hasattr(self, '_puff_snapshots') and self._puff_snapshots:
            puff_records = []
            for record in self._puff_snapshots:
                for puff in record['data']:
                    puff_record = {**puff, 'timestep': record['timestep'], 'site': record['site']}
                    puff_records.append(puff_record)

            if puff_records:
                puff_df = pd.DataFrame(puff_records)
                output_dir = f"PostSimulationDebugAndAnalysis/debug_puffs/{self.program_name}/MC_{self.mc_num}"
                os.makedirs(output_dir, exist_ok=True)

                # Use CSV for now (can switch to parquet later if needed)
                puff_df.to_csv(f"{output_dir}/all_puffs_MC_{self.mc_num}.csv", index=False)
                logger.info(f"[write_batch_debug_data] Saved {len(puff_df)} puff records to CSV")

        # Write coverage records as single file
        if hasattr(self, '_coverage_records') and self._coverage_records:
            coverage_df = pd.DataFrame(self._coverage_records)
            output_dir = f"PostSimulationDebugAndAnalysis/beam_coverage_summary/{self.program_name}/MC_{self.mc_num}"
            os.makedirs(output_dir, exist_ok=True)

            coverage_df.to_csv(f"{output_dir}/beam_coverage_MC_{self.mc_num}.csv", index=False)
            logger.info(f"[write_batch_debug_data] Saved {len(coverage_df)} beam coverage records to CSV")

        # Write site coverage as single file
        if hasattr(self, '_site_coverage_records') and self._site_coverage_records:
            site_df = pd.DataFrame(self._site_coverage_records)
            output_dir = f"PostSimulationDebugAndAnalysis/site_temporal_coverage/{self.program_name}/MC_{self.mc_num}"
            os.makedirs(output_dir, exist_ok=True)

            site_df.to_csv(f"{output_dir}/site_coverage_MC_{self.mc_num}.csv", index=False)
            logger.info(f"[write_batch_debug_data] Saved {len(site_df)} site coverage records to CSV")

        # Write beam activation summary for temporal coverage analysis
        if hasattr(self, "beam_activation_counts"):
            logger.critical(
                f"[TIMESTEP_RANGE_DEBUG] beam_activation_counts keys: {sorted(self.beam_activation_counts.keys())}")
            logger.critical(f"[TIMESTEP_RANGE_DEBUG] total count: {sum(self.beam_activation_counts.values())}")

            output_dir = f"PostSimulationDebugAndAnalysis/temporal_coverage_summary/{self.program_name}/MC_{self.mc_num}"
            os.makedirs(output_dir, exist_ok=True)

            total_timesteps = sum(self.beam_activation_counts.values())
            timesteps_with_1_or_more = sum(v for k, v in self.beam_activation_counts.items() if k > 0)
            deployment_fraction = self.deployed_beams / self.simulation_total_sensors if self.simulation_total_sensors > 0 else 0.0
            temporal_coverage = (
                                        timesteps_with_1_or_more / total_timesteps
                                ) * deployment_fraction if total_timesteps > 0 else 0.0

            # Create a summary table
            rows = [{"beams_above_background": k, "timestep_count": v}
                    for k, v in sorted(self.beam_activation_counts.items())]

            # Add total and summary info
            rows.append({"beams_above_background": "TOTAL_TIMESTEPS", "timestep_count": total_timesteps})
            rows.append({"beams_above_background": "DEPLOYED_BEAMS", "timestep_count": self.deployed_beams})
            rows.append(
                {"beams_above_background": "SIM_TOTAL_SENSORS", "timestep_count": self.simulation_total_sensors})
            rows.append({"beams_above_background": "TEMPORAL_COVERAGE_PCT",
                         "timestep_count": round(temporal_coverage * 100, 3)})

            df_summary = pd.DataFrame(rows)
            df_summary.to_csv(os.path.join(output_dir, "beam_activation_counts.csv"), index=False)

            # Write the final one-row summary to its own CSV
            coverage_summary = {
                "mc_run": self.mc_num,
                "program_name": self.program_name,
                "total_timesteps": total_timesteps,
                "timesteps_with_beam_coverage": timesteps_with_1_or_more,
                "deployed_beams": self.deployed_beams,
                "simulation_total_sensors": self.simulation_total_sensors,
                "deployment_fraction_pct": round(deployment_fraction * 100, 2),
                "temporal_coverage_pct": round(temporal_coverage * 100, 3)
            }

            df_cov = pd.DataFrame([coverage_summary])
            df_cov.to_csv(os.path.join(output_dir, "temporal_coverage_summary.csv"), index=False)

            logger.info("[write_batch_debug_data] ✅ Wrote temporal_coverage_summary.csv")
            logger.info(
                f"[write_batch_debug_data] ✅ Wrote beam_activation_counts.csv with temporal coverage = {temporal_coverage:.4f}")

    def clear_debug_data(self):
        """[clear_debug_data] Clear collected debug data to free memory for path length sensor."""
        for attr in [
            '_puff_snapshots',
            '_coverage_records',
            '_site_coverage_records',
            '_beam_diagnostics'  # Added beam-specific diagnostic attribute
        ]:
            if hasattr(self, attr):
                delattr(self, attr)
        logger.info(f"[PathLengthSensor.clear_debug_data] Cleared debug data for MC {self.mc_num}")

    def export_dispatch_frequency_analysis(self):
        """
        Analyze and export dispatch frequency metrics at simulation end for path length sensors.
        Calculates detection-to-dispatch rates and detection-to-repair conversion rates.
        """
        logger.info("[PathLengthSensor.export_dispatch_frequency_analysis] 🔍 Computing dispatch frequency metrics")

        # Close any remaining episodes
        final_time = max([ts['timestep'] for ts in self.detection_timesteps], default=0)
        for site_name, episode in self.current_episodes.items():
            episode['end_timestep'] = final_time
            episode['duration'] = episode['end_timestep'] - episode['start_timestep'] + 1
            self.detection_episodes.append(episode)
            logger.debug(f"[PathLengthSensor.export_dispatch_frequency_analysis] Closed final episode for {site_name}")

        # Calculate metrics
        total_episodes = len(self.detection_episodes)
        total_timesteps = len(self.detection_timesteps)
        total_dispatches = len(self.repair_dispatches)

        # Episodes that led to repair
        episodes_with_repair = 0
        for episode in self.detection_episodes:
            episode_start = episode['start_timestep']
            episode_end = episode['end_timestep']
            site = episode['site']

            # Check if any repair happened during this episode (no grace period)
            repair_in_episode = any(
                dispatch['site'] == site and
                episode_start <= dispatch['timestep'] <= episode_end
                for dispatch in self.repair_dispatches
            )

            if repair_in_episode:
                episodes_with_repair += 1

        # Calculate rates
        dispatch_per_episode = total_dispatches / total_episodes if total_episodes > 0 else 0
        dispatch_per_timestep = total_dispatches / total_timesteps if total_timesteps > 0 else 0
        conversion_rate = episodes_with_repair / total_episodes if total_episodes > 0 else 0

        # Summary metrics
        summary = {
            'total_detection_episodes': total_episodes,
            'total_detection_timesteps': total_timesteps,
            'total_repair_dispatches': total_dispatches,
            'episodes_leading_to_repair': episodes_with_repair,
            'avg_dispatches_per_episode': round(dispatch_per_episode, 2),
            'dispatches_per_detection_timestep': round(dispatch_per_timestep, 2),
            'detection_to_repair_conversion_rate': f"{round(conversion_rate * 100, 2)}%",
            'simulation_program': self.program_name,
            'monte_carlo_run': self.mc_num,
            # Add beam-specific metadata
            'total_beams': len(self.site_beams),
            'beams_above_background': sum(
                len([b for b in beams if b.total_concentration > 0])
                for beams in self.site_beams.values()
            )
        }

        # Export detailed data
        output_dir = os.path.join(
            "PostSimulationDebugAndAnalysis",
            "dispatch_frequency_analysis",
            self.program_name,
            f"MC_{self.mc_num}"
        )
        os.makedirs(output_dir, exist_ok=True)

        # Save episodes
        if self.detection_episodes:
            episodes_df = pd.DataFrame(self.detection_episodes)
            episodes_df.to_csv(f"{output_dir}/detection_episodes.csv", index=False)

        # Save timesteps
        if self.detection_timesteps:
            timesteps_df = pd.DataFrame(self.detection_timesteps)
            timesteps_df.to_csv(f"{output_dir}/detection_timesteps.csv", index=False)

        # Save dispatches
        if self.repair_dispatches:
            dispatches_df = pd.DataFrame(self.repair_dispatches)
            dispatches_df.to_csv(f"{output_dir}/repair_dispatches.csv", index=False)

        # Save summary
        summary_df = pd.DataFrame([summary])
        summary_df.to_csv(f"{output_dir}/dispatch_frequency_summary.csv", index=False)

        logger.info(
            f"[PathLengthSensor.export_dispatch_frequency_analysis] ✅ Exported dispatch frequency analysis to {output_dir}")
        logger.info(
            f"[DISPATCH METRICS] Episodes: {total_episodes}, Dispatches: {total_dispatches}, Conversion: {conversion_rate:.1%}")

        return summary




