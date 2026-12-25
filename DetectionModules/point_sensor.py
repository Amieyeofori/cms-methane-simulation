# !/usr/bin/env python
# -*- coding: utf-8 -*-

"""
point_sensor.py

This module implements a point sensor detection method for continuous methane monitoring.
Point sensors measure methane concentration at a single point in space and
trigger when concentration exceeds a threshold.
"""

import os
import time
import copy
import glob
import torch
import logging
import numpy as np
import pandas as pd
import traceback
from collections import Counter
from collections import defaultdict, deque


def create_attribution_deque():
    return deque(maxlen=15)


def create_equipment_deque():
    return deque(maxlen=30)


from EmissionSimModules.methane_gas_dispersion import gaussian_puff_concentration_torch_point_batch
from EmissionSimModules.methane_gas_dispersion import determine_stability_class_vectorized_moderate_day
from EmissionSimModules.methane_gas_dispersion import safe_item
from DetectionModules.abstract_detection_method import DetectionMethod
from DetectionModules.site_monitor_utils import Sensor

# Configure logger
logger = logging.getLogger(__name__)


# # Uncomment if you want to see all the logs
# logger.setLevel(logging.DEBUG)      # ✅ Add this
# logger.propagate = True             # ✅ Add this (optional but good practice)
# logger.debug("✅ This DEBUG log from point_sensor.py is working!")
# # Uncomment if you want to see all the logs

def logistic_detection_probability(enhancement_ppb, lod_ppb, steepness=0.1):
    """
    Compute the probability of detection using a logistic curve.

    Parameters:
        enhancement_ppb (float): The net methane enhancement above background.
        lod_ppb (float): Limit of detection (LOD) threshold.
        steepness (float): Controls the curve steepness (default: 0.01).

    Returns:
        float: Probability between 0 and 1.
    """
    delta = enhancement_ppb - lod_ppb
    return 1 / (1 + np.exp(-steepness * delta))


class PointSensor(DetectionMethod):

    def __init__(self, time, parameters, gas_field, sitedict, dispatch_object, mc_num=None, program_name=None,
                 tech_params=None, persistence_window_seconds=20):
        """
        Initialize the PointSensor detection method for continuous monitoring.

        Args:
            time: Time object controlling simulation time tracking
            parameters: Dictionary of sensor-specific settings from JSON configuration
            gas_field: GasField object containing emissions and meteorological info
            sitedict: Dictionary of all Site objects (site_name -> site_object)
            dispatch_object: Repair dispatcher (required) for triggering repairs
            mc_num: Monte Carlo iteration number (optional)
            program_name: Name of this LDAR program (required)
        """
        super().__init__(time=time)
        self.time = time
        self.parameters = parameters
        self.gas_field = gas_field
        self.sitedict = sitedict
        self.site_met_data = gas_field.site_met_data  # Per-site wind, temp, etc.

        self.verbose_debug = self.parameters.get("verbose_debug", False)
        # If global logging is DEBUG, flip verbose_debug ON
        if logging.getLogger().level <= logging.DEBUG:
            self.verbose_debug = True

        self.tech_params = tech_params

        if self.tech_params is None:
            raise ValueError("[PointSensor.__init__] ❌ Missing required argument: 'tech_params'")
        # Debugging purposes...

        logger.info(
            f"[PointSensor.__init__] Initialized for {len(self.sitedict)} sites "
            f"with site_met_data keys: {list(self.site_met_data.keys())}"
        )

        # === Validate basic sensor setup ===
        required_keys = [
            "sensor_count",
            "sensor_detection_threshold_ppb",
            "ophrs",
            "op_envelope",
            "sensor_positions"
        ]
        for key in required_keys:
            if key not in self.parameters:
                raise ValueError(f"[PointSensor.__init__] Missing required parameter: '{key}'")

        # === Core detection parameters ===
        self.sensor_count = int(self.parameters["sensor_count"])
        logger.warning(f"[__init__] 🚨 sensor_count passed in config: {self.sensor_count}")

        # This is to determine site-level detection
        self.detection_threshold_ppb = float(self.parameters["sensor_detection_threshold_ppb"])
        logger.critical(f"[__init__] 🔍 Detection threshold (LOD) set to {self.detection_threshold_ppb:.2f} ppb")

        # # This is to determine site-level detection
        # # Site-level detection decision using percentage-based threshold
        # self.detection_enhancement_percentage = 0.20  # Hardcoded for now, 20% of background

        # === Define sensor operation window ===
        self.operating_hours = {
            "begin": int(self.parameters["ophrs"]["begin"]),
            "end": int(self.parameters["ophrs"]["end"])
        }
        self.operating_envelope = self.parameters["op_envelope"]

        # === Dispatcher for triggering repairs (required) ===
        self.dispatch_object = dispatch_object
        if self.dispatch_object is None:
            logger.error("[PointSensor.__init__] ❌ 'dispatch_object' is None — cannot schedule repairs")
            raise ValueError("[PointSensor.__init__] Missing required argument: 'dispatch_object'")
        logger.info(f"[PointSensor.__init__] Assigned dispatch object: {self.dispatch_object}")

        # === Deploy sensors across each site ===
        self.sensor_locations_list = self._initialize_sensor_locations(self.sensor_count)
        # self.sensor_locations = {site_name: self.sensor_locations_list for site_name in self.sitedict}

        # Added 09/16/2025 AT 9:30 AM
        self.sensor_locations = {site_name: copy.deepcopy(self.sensor_locations_list) for site_name in self.sitedict}

        # Debugging only
        for site_name, sensors in self.sensor_locations.items():
            print(f"[DEBUG_INIT] Site '{site_name}' initialized with {len(sensors)} sensors")
            for idx, s in enumerate(sensors):
                print(f"  - Sensor {idx + 1}: x={s.x_coord}, y={s.y_coord}, z={s.z_coord}")
        # Debugging only

        self.mc_num = mc_num
        self.program_name = program_name

        # Base directory for all outputs
        self.base_output_dir = os.path.join(os.getcwd(), "PostSimulationDebugAndAnalysis")

        logger.warning(f"[INIT] 🛰️ Program: {self.program_name} | Sensors per site: {self.sensor_count}")
        if self.program_name is None:
            raise ValueError("[PointSensor.__init__] ❌ Missing 'program_name' — must be passed explicitly")

        self.per_sensor_equipment_detection = {}  # site_name -> sensor_id -> set(equipment)

        self.temporal_coverage_summary = {}  # Will only be populated for timesteps with detections

        for site_name, sensors in self.sensor_locations.items():
            pos_list = [(s.x_coord, s.y_coord, s.z_coord) for s in sensors]
            logger.warning(
                f"[PointSensor.__init__] 🛰️ Sensor positions for MC={self.mc_num}, Site={site_name}: {pos_list}"
            )

        self.num_sensors_per_site = self.sensor_count
        self.sensors = {}

        self.signal_history = {site: {} for site in self.sitedict}

        self._deploy_sensors()
        # logger.info(f"[PointSensor.__init__] Deployed {self.sensor_count} sensors per site")

        ####################################
        # === Initialize state tracking for puff dispersion and signal processing ===
        self.active_puffs = {site: [] for site in self.sitedict}  # Active puffs per site
        self.active_emission_indices = {site: {} for site in self.sitedict}

        # Added
        # === Centralized static metadata for emissions (memory optimization) ===
        self.emission_metadata = {}
        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]

            site_meta = {}
            for comp_key, comp_info in site_obj.comp_dict.items():
                pos = comp_info["position"]
                equip_name = comp_info["equipment_name"]

                # Store *static* info here — flux, wind_speed, and wind_direction
                # will be updated dynamically during simulation
                site_meta[comp_key] = {
                    "pos": pos,
                    "equipment_name": equip_name,
                    "flux_g_s": None,
                    "wind_speed": None,
                    "wind_direction": None,
                }

            self.emission_metadata[site_name] = site_meta

        logger.info(f"[PointSensor.__init__] ✅ Initialized emission_metadata for {len(self.emission_metadata)} sites")

        # Added

        # self.temporal_coverage_log = {}
        self.temporal_coverage_component = {}  # for per-component detection info
        self.temporal_coverage_equipment = {}  # for sensor/equipment diagnostics

        self.puff_history = {}  # Optional long-term puff tracking
        self.background_estimate = {}  # Site/sensor -> rolling percentile baseline

        self.temporal_coverage_tracker = {}
        self.detection_diagnostics = {}

        self.site_detection_tracker = {}

        # === Dynamically set z-score threshold ===
        unique_equipment_counts = {
            site_name: len(set(comp["equipment_name"] for comp in site_data["parameters"].comp_dict.values()))
            for site_name, site_data in self.sitedict.items()
        }

        max_equipments = max(unique_equipment_counts.values())
        self.z_score_threshold = 0.0 if max_equipments == 1 else 1.0

        logger.info(
            f"[PointSensor.__init__] 🚦 z_score_threshold set to {self.z_score_threshold} (max equipment count = {max_equipments})")

        self.program_name = program_name

        if self.program_name is None:
            raise ValueError(
                "[PointSensor.__init__] ❌ Missing 'program_name' — must be passed explicitly during initialization")

        # === Rolling window configuration based on time resolution ===
        # The "window" parameter is currently not in use. It is only the "background" parameter that is in use
        # It means the last number of timesteps
        time_unit_multipliers = {
            "second": {"window": 10, "background": 300},
            "minute": {"window": 30, "background": 5},
            "hour": {"window": 30, "background": 5}
        }

        config = time_unit_multipliers.get(self.time.time_resolution, time_unit_multipliers["hour"])
        self.rolling_window_size = config["window"]
        self.background_min_history = config["background"]
        self.time_unit = self.time.time_resolution

        logger.info(
            f"[__init__] Time resolution: {self.time.time_resolution}, "
            f"rolling_window: {self.rolling_window_size} {self.time_unit}s, "
            f"background_threshold: {self.background_min_history} {self.time_unit}s"
        )

        # self.sensor_baseline = defaultdict(lambda: defaultdict(lambda: deque(maxlen=self.rolling_window_size)))
        self.sensor_baseline = {}

        logger.info(
            f"[PointSensor.__init__] Rolling window: {self.rolling_window_size} readings, background threshold: {self.background_min_history} readings for {self.time.time_resolution} resolution")

        self.sensor_equipment_signals = []  # stores detailed per-sensor methane readings

        # === Site-level and Equipment-level Temporal Coverage Records ===
        self._site_coverage_records = []
        self._coverage_records = []

        # === Defensive check to ensure met data is loaded properly ===
        if not isinstance(self.site_met_data, dict) or not self.site_met_data:
            raise ValueError("[PointSensor.__init__] site_met_data is missing or malformed")

        # This is total point sensor network -- the one that we will be making comparison with
        self.simulation_total_sensors = 10  # or 10 or whatever number of sensor deployments that you intend to estimate

        self.persistence_window_seconds = persistence_window_seconds
        # Optimize PyTorch for CPU multi-threading
        torch.set_num_threads(4)
        # torch.set_num_threads(os.cpu_count())  # use all available CPU cores
        logger.info(f"[PointSensor.__init__] ✅ PyTorch now using {torch.get_num_threads()} threads for CPU operations")

        # self.attribution_history = defaultdict(lambda: deque(maxlen=15))  # or any threshold you want
        # self.attribution_history = {}
        self.attribution_history = defaultdict(create_attribution_deque)
        self.equipment_attribution_history = defaultdict(create_equipment_deque)

        # Set this to match or exceed the persistence requirement
        # self.equipment_attribution_history = defaultdict(lambda: deque(maxlen=30))
        # self.equipment_attribution_history = {}

        self.equipment_persistent_timestep = {}

        # Phase 1: Temporal coverage tracking
        self.sensor_activation_counts = Counter()  # Track how many sensors above background per timestep
        self.deployed_sensors = self.sensor_count  # Store for formula calculation

        logger.info(
            f"[PHASE1_INIT] Temporal coverage tracking initialized: deployed={self.deployed_sensors}, total={self.simulation_total_sensors}")

        # === NEW: Dispatch frequency tracking ===
        self.detection_episodes = []  # List of detection episodes for repair analysis
        self.detection_timesteps = []  # List of individual detection timesteps for temporal coverage
        self.repair_dispatches = []  # List of actual repair crew dispatches
        self.current_episodes = {}  # Dict tracking ongoing episodes per site {site_name: episode_info}
        logger.info("[PointSensor.__init__] ✅ Initialized dispatch frequency tracking variables")

        # Verify thread setting
        logger.info(f"[PointSensor.__init__] PyTorch using {torch.get_num_threads()} threads for CPU operations")

        # Added 08/02/2025 AT 1:55PM
        # Phase 2: Episode-based detection tracking
        # self.site_episodes = {}  # Track ongoing episodes per site: {site_name: episode_info}
        self.sensor_episodes = {}
        self.completed_episodes = []  # Store completed detection episodes

        # Episode persistence threshold: A sensor must maintain enhancement ≥ detection_threshold_ppb
        # for this many consecutive timesteps before it's considered "persistent" and can trigger
        # site-level detection. This prevents false positives from single-timestep noise spikes.
        # Example: threshold=2 means sensor must detect at for example, t=100 AND t=101 to trigger site detection at t=101
        self.episode_threshold_timesteps = 2

        logger.info(
            f"[PHASE2_INIT] Episode-based detection initialized: threshold={self.episode_threshold_timesteps} timesteps")

        # Change this to True if you want to see the CSV files in the PostSimulationDebugAndAnalysis
        self.write_outputs = True  # 🚀 This line is for the printing of CSV files in the PostSimulationDebugAndAnalysis

    def find_all_active_components_for_equipment(self, equipment_name, current_time_step):
        """Find ALL active, repairable components for an equipment (not just detected ones)"""
        all_components = []

        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]
            site_df = site_obj.emissions_df

            # All rows for this equipment (before filtering)
            eq_rows = site_df[site_df["equipment_name"] == equipment_name]
            print(f"[DEBUG:FIND_ACTIVE] Checking equipment={equipment_name} at timestep={current_time_step}",
                  flush=True)
            print(f"[DEBUG:FIND_ACTIVE] site={site_name}, equipment={equipment_name}, total_rows={len(eq_rows)}",
                  flush=True)

            # 🔍 Row-level diagnostics BEFORE filtering
            for idx, row in eq_rows.iterrows():
                print(
                    f"[DEBUG:PRE_FILTER] comp_key={row['comp_key']}, start={row['start_time']}, "
                    f"end={row['end_time']}, repaired={row['repaired']}, reparable={row['reparable']}, "
                    f"current_t={current_time_step}",
                    flush=True
                )

            # Apply filtering
            equipment_emissions = eq_rows[
                (eq_rows["start_time"] <= current_time_step) &
                (eq_rows["end_time"] > current_time_step) &
                (eq_rows["repaired"] == False) &
                (eq_rows["reparable"] == True)
                ]
            print(f"[DEBUG:FIND_ACTIVE] site={site_name}, active_rows={len(equipment_emissions)}", flush=True)

            for idx, row in equipment_emissions.iterrows():
                all_components.append({
                    'comp_key': row["comp_key"],
                    'site_name': site_name,
                    'emission_idx': idx,
                    'row': row
                })

        print(f"[DEBUG:FIND_ACTIVE] equipment={equipment_name}, returning {len(all_components)} components", flush=True)
        return all_components

    def _create_puffs_from_emissions(self, site_name, site_obj, current_time):
        """
        Generate new Gaussian puffs for all active emissions at a given site and timestep.

        Args:
            site_name (str): Name of the site
            site_obj (Site): Site object with emissions and component data
            current_time (float): Current simulation time in native time units
        """
        logger.info(f"[_create_puffs_from_emissions] 🏭 Site: {site_name} — t = {current_time:.2f} {self.time_unit}")

        new_puffs = []
        skip_reason = None

        # Get emissions data
        emissions_df = site_obj.emissions_df
        if emissions_df.empty:
            skip_reason = "no emissions data available"
        else:
            if self.verbose_debug:
                logger.debug(
                    f"[_create_puffs_from_emissions] Found {len(emissions_df)} total emissions, checking for active at t={current_time}"
                )

        # Get meteorological data with safe indexing
        if not skip_reason:
            met_data = site_obj.site_met_data
            met_data_len = len(met_data["wind_speed"])
            time_idx = int(current_time) % met_data_len

            if self.verbose_debug:
                logger.debug(
                    f"[_create_puffs_from_emissions] Time indexing: current_time={current_time}, "
                    f"time_idx={time_idx}, met_data_len={met_data_len}"
                )

            wind_speed = met_data["wind_speed"][time_idx]
            wind_direction = met_data["wind_direction"][time_idx]

            if self.verbose_debug:
                logger.debug(
                    f"[_create_puffs_from_emissions] Met conditions: wind_speed={wind_speed:.2f} m/s, "
                    f"wind_direction={wind_direction:.1f}°"
                )

        # Check wind conditions
        if not skip_reason and wind_speed <= 0:
            skip_reason = f"wind speed is zero or negative ({wind_speed:.2f})"

        # Get active emissions
        if not skip_reason:
            start_times = emissions_df["start_time"].to_numpy()
            end_times = emissions_df["end_time"].to_numpy()
            repaired_flags = emissions_df["repaired"].to_numpy()

            mask = (start_times <= current_time) & (end_times > current_time) & (~repaired_flags)

            if not np.any(mask):
                skip_reason = f"no active emissions at t={current_time}"
                active_emissions = pd.DataFrame()  # fallback for safety
            else:
                active_emissions = emissions_df.loc[mask]

        # Get puff timing parameters
        if not skip_reason:
            puff_dt = self.site_puff_dt.get(site_name)
            if puff_dt is None:
                skip_reason = f"missing puff_dt for site"

        # Exit early if any condition failed
        if skip_reason:
            logger.warning(f"[_create_puffs_from_emissions] 🚫 Skipping puff creation for {site_name}: {skip_reason}")
        else:
            if self.verbose_debug:
                logger.debug(f"[_create_puffs_from_emissions] Processing {len(active_emissions)} active emissions")

            for _, row in active_emissions.iterrows():
                comp_key = row["comp_key"]
                flux = row["flux"]

                if comp_key not in site_obj.comp_dict:
                    logger.error(f"[_create_puffs_from_emissions] Missing component: {comp_key}")
                    continue

                pos = site_obj.comp_dict[comp_key]["position"]
                equip_name = site_obj.comp_dict[comp_key]["equipment_name"]
                comp_index = site_obj.comp_dict[comp_key]["parameters"].comp_index

                if pd.isna(equip_name) or equip_name is None:
                    if self.verbose_debug:
                        logger.debug(
                            f"[_create_puffs_from_emissions] Found nan equipment_name for comp_key={comp_key}, pos={pos}"
                        )
                    continue

                # Calculate number of puffs needed
                n_puffs = int(np.ceil(self.time.delta_t / puff_dt))

                # # From here
                # # ✅ Step 1: Cap puff explosion
                # MAX_PUFFS_PER_STEP = 20
                # if n_puffs > MAX_PUFFS_PER_STEP:
                #     if self.verbose_debug:
                #         logger.debug(
                #             f"[_create_puffs_from_emissions] ⚠️ Requested {n_puffs} puffs, "
                #             f"capping to {MAX_PUFFS_PER_STEP} (delta_t={self.time.delta_t}, puff_dt={puff_dt})"
                #         )
                #     n_puffs = MAX_PUFFS_PER_STEP
                #
                # # ✅ Step 2: Adaptive rule (wind-speed dependent cap)
                # if wind_speed > 5:  # strong wind, allow up to 15
                #     n_puffs = min(n_puffs, 15)
                # elif wind_speed < 1:  # very calm wind, fewer puffs needed
                #     n_puffs = min(n_puffs, 8)
                #
                # logger.info(f"[_create_puffs_from_emissions] 🔄 {comp_key} → {n_puffs} puffs (flux={flux} g/s)")
                # # From here

                if n_puffs == 0:
                    if self.verbose_debug:
                        logger.debug(
                            f"[_create_puffs_from_emissions] No puffs created - puff_dt ({puff_dt:.4f}s) > delta_t ({self.time.delta_t:.3f}s)"
                        )
                    continue

                # === Vectorized puff creation ===
                i_vals = np.arange(n_puffs, dtype=float)
                puff_t0_vals = current_time - i_vals * puff_dt
                puff_ids = [f"{comp_key}__{int(round(current_time))}_{i}" for i in range(n_puffs)]

                # Mass emitted
                if self.time.time_resolution == "second":
                    q_kg_vals = np.full(n_puffs, flux / 1000 * puff_dt, dtype=float)
                else:
                    q_kg_vals = np.full(n_puffs, flux / 1000 * puff_dt * 60, dtype=float)

                # ✅ Store shared metadata once
                self.emission_metadata[site_name][comp_key] = {
                    "flux_g_s": flux,
                    "equipment_name": equip_name,
                    "comp_index": comp_index,
                    "wind_speed": wind_speed,
                    "wind_direction": wind_direction,
                    "pos": pos,
                }

                # === Compute stability index once for this emission ===
                stab_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5}
                # returns something like ['C'] because it’s vectorized
                stab_class = determine_stability_class_vectorized_moderate_day(torch.tensor([wind_speed]))[0]
                stab_idx = torch.tensor(stab_map[stab_class], dtype=torch.long)

                # ✅ Lightweight puff dicts
                puffs = [
                    {
                        "x0": pos[0], "y0": pos[1], "z0": pos[2],
                        "q": q_kg,
                        "q_kg": q_kg,  # 👈 keep new key
                        "t0": t0, "t0_sec": t0,
                        "puff_id": pid,
                        "comp_key": comp_key,  # reference metadata
                        "stab_idx": int(stab_idx.item())  # ✅ store as plain int
                    }
                    for q_kg, t0, pid in zip(q_kg_vals, puff_t0_vals, puff_ids)
                    if pid not in {p["puff_id"] for p in self.active_puffs.get(site_name, [])}
                ]

                # ✅ Debugging block
                if puffs:
                    for puff in puffs:
                        logger.critical(
                            f"[DEBUG_PUFF_CREATE] Puff keys={list(puff.keys())}, stab_idx={puff['stab_idx']}")
                    self.active_emission_indices[site_name][comp_key] = row.name
                    new_puffs.extend(puffs)

                # # ✅ Lightweight puff dicts
                # puffs = [
                #     {
                #         "x0": pos[0], "y0": pos[1], "z0": pos[2],
                #         "q": q_kg,
                #         "q_kg": q_kg,  # 👈 keep new key
                #         "t0": t0, "t0_sec": t0,
                #         "puff_id": pid,
                #         "comp_key": comp_key,  # reference metadata
                #         "stab_idx": stab_idx
                #     }
                #
                #
                #     for q_kg, t0, pid in zip(q_kg_vals, puff_t0_vals, puff_ids)
                #     if pid not in {p["puff_id"] for p in self.active_puffs.get(site_name, [])}
                # ]

                if puffs:
                    self.active_emission_indices[site_name][comp_key] = row.name
                    new_puffs.extend(puffs)

        # Append new puffs
        self.active_puffs.setdefault(site_name, []).extend(new_puffs)


    def _expire_old_puffs(self, site_name, current_time, max_distance_m=250):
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

        if self.verbose_debug:
            logger.debug(f"[_expire_old_puffs] Evaluating {len(active)} puffs for site '{site_name}'")

        # logger.debug(f"[_expire_old_puffs] Evaluating {len(active)} puffs for site '{site_name}'")

        for puff in active:
            # t_elapsed = current_time - puff["t0"]

            t_elapsed = current_time - puff["t0"]
            # if abs(t_elapsed - round(t_elapsed)) > 0.001:  # Only log fractional ages
            #     logger.critical(
            #         f"[DEBUG_FRACTIONAL] puff_id={puff['puff_id']}, t0={puff['t0']}, current_time={current_time}, t_elapsed={t_elapsed}")

            # Convert elapsed time to seconds for physics calculations
            if self.time.time_resolution == "second":
                t_elapsed_s = t_elapsed
            elif self.time.time_resolution == "minute":
                t_elapsed_s = t_elapsed * 60
            else:  # hour
                t_elapsed_s = t_elapsed * 3600

            # Uncomment this when you have debugged below
            # puff["puff_age_seconds"] = t_elapsed  # Store in native units

            # Debugging Only!
            if self.verbose_debug:
                logger.debug(f"[DEBUG_PUFF_AGE] t_elapsed = {t_elapsed} (type: {type(t_elapsed)})")

            puff["puff_age_seconds"] = t_elapsed  # Store in native units
            # logger.critical(f"[DEBUG_PUFF_AGE] t_elapsed = {t_elapsed} (type: {type(t_elapsed)})")
            # puff["puff_age_seconds"] = t_elapsed  # Store in native units
            # Debugging Only!

            # Puff not released yet — do not expire or simulate
            if t_elapsed < 0:
                puff["expired"] = False
                if self.verbose_debug:
                    logger.debug(f"[_expire_old_puffs] Puff {puff['puff_id']} not yet released (age={t_elapsed:.2f} {self.time_unit}) — skipping expiration"
                )
                # logger.debug(
                #     f"[_expire_old_puffs] Puff {puff['puff_id']} not yet released (age={t_elapsed:.2f} {self.time_unit}) — skipping expiration"
                # )
                continue

            # Calculate puff position and distance using seconds
            # wind_speed = puff["wind_speed"]
            # wind_dir_rad = np.deg2rad(puff["wind_direction"])

            # Added
            comp_key = puff["comp_key"]
            meta = self.emission_metadata[site_name][comp_key]

            wind_speed = meta["wind_speed"]
            wind_dir_rad = np.deg2rad(meta["wind_direction"])
            # Added

            x_disp = puff["x0"] + wind_speed * t_elapsed_s * np.cos(wind_dir_rad)
            y_disp = puff["y0"] + wind_speed * t_elapsed_s * np.sin(wind_dir_rad)
            z_disp = puff["z0"]

            dx, dy, dz = x_disp - puff["x0"], y_disp - puff["y0"], z_disp - puff["z0"]
            distance = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

            puff["puff_distance_m"] = distance
            puff["expired"] = wind_speed == 0 or distance > max_distance_m

            if self.verbose_debug:
                logger.debug(f"[_expire_old_puffs] Puff {puff['puff_id']} — age={t_elapsed:.2f} {self.time_unit}, "
                f"distance={distance:.2f} m, expired={puff['expired']}"
            )

            # logger.debug(
            #     f"[_expire_old_puffs] Puff {puff['puff_id']} — age={t_elapsed:.2f} {self.time_unit}, "
            #     f"distance={distance:.2f} m, expired={puff['expired']}"
            # )

        # Drop expired puffs
        self.active_puffs[site_name] = [p for p in active if not p.get("expired", False)]

    # After Vectorization:
    def _compute_sensor_equipment_signal_matrix(self, site_name, current_time):
        sensor_eq_signal = defaultdict(lambda: defaultdict(float))
        active_puffs = self.active_puffs.get(site_name, [])
        sensors = self.sensor_locations.get(site_name, [])

        if not active_puffs or not sensors:
            return sensor_eq_signal

        # --- Build puff tensors ---
        puff_tensor_dict = {
            "x0": torch.tensor([p["x0"] for p in active_puffs], dtype=torch.float32),
            "y0": torch.tensor([p["y0"] for p in active_puffs], dtype=torch.float32),
            "z0": torch.tensor([p["z0"] for p in active_puffs], dtype=torch.float32),
            "t0": torch.tensor([p["t0"] for p in active_puffs], dtype=torch.float32),
            "q": torch.tensor([p["q"] for p in active_puffs], dtype=torch.float32),
            "wind_speed": torch.tensor(
                [self.emission_metadata[site_name][p["comp_key"]]["wind_speed"] for p in active_puffs],
                dtype=torch.float32,
            ),
            "wind_direction": torch.tensor(
                [self.emission_metadata[site_name][p["comp_key"]]["wind_direction"] for p in active_puffs],
                dtype=torch.float32,
            ),
            "stab_idx": torch.tensor([int(p["stab_idx"]) for p in active_puffs], dtype=torch.long),
        }

        equipment_list = [
            self.emission_metadata[site_name][p["comp_key"]]["equipment_name"]
            for p in active_puffs
        ]

        # Age filter: keep only puffs released >=1s ago
        age = current_time - puff_tensor_dict["t0"]
        valid_mask = (age >= 1.0)
        if valid_mask.sum().item() == 0:
            logger.debug(f"[DEBUG] No valid puffs at t={current_time}")
            return sensor_eq_signal

        filtered_puff_dict = {k: v[valid_mask] for k, v in puff_tensor_dict.items()}
        filtered_equipment = [equipment_list[i] for i in range(len(equipment_list)) if valid_mask[i]]

        # --- Build sensor tensor ---
        sensor_tensor = {
            "x": torch.tensor([s.x_coord for s in sensors], dtype=torch.float32),
            "y": torch.tensor([s.y_coord for s in sensors], dtype=torch.float32),
            "z": torch.tensor([s.z_coord for s in sensors], dtype=torch.float32),
        }

        # --- Dispersion calculation ---
        c_ppb_matrix, meta_dict, dispersion_valid_mask = gaussian_puff_concentration_torch_point_batch(
            filtered_puff_dict, sensor_tensor, current_time
        )

        # --- Attribution ---
        unique_equipment, equip_idx = np.unique(filtered_equipment, return_inverse=True)
        c_ppb_np = c_ppb_matrix.numpy()

        for s_idx, sensor in enumerate(sensors):
            # ✅ Ensure IDs are unique and consistent across the whole pipeline
            sensor_id = getattr(sensor, "name", f"{site_name}_S{s_idx + 1}")

            sensor_contrib = np.bincount(
                equip_idx,
                weights=c_ppb_np[s_idx, :],
                minlength=len(unique_equipment)
            )
            for eq_name, contrib in zip(unique_equipment, sensor_contrib):
                if contrib > 0:
                    sensor_eq_signal[sensor_id][eq_name] += contrib
            sensor_eq_signal[sensor_id]["_total_methane"] = float(sensor_contrib.sum())

        return sensor_eq_signal


    def save_sensor_equipment_signals(self, output_dir, timestep_min):
        """
        Save per-sensor methane readings to CSV for debugging.

        Args:
            output_dir (str): Path to folder where CSV will be saved
            timestep_min (float): Current simulation time (used for file naming)
        """

        df = pd.DataFrame(self.sensor_equipment_signals)

        if df.empty:
            logger.warning("[save_sensor_equipment_signals] ⚠️ No sensor-equipment readings to save.")
            return

        os.makedirs(output_dir, exist_ok=True)

        filename = f"sensor_equipment_signals_t{int(timestep_min)}.csv"
        filepath = os.path.join(output_dir, filename)

        # df.to_csv(filepath, index=False)
        # logger.info(f"[save_sensor_equipment_signals] ✅ Saved sensor-equipment readings to {filepath}")

        if self.write_outputs:
            df.to_csv(filepath, index=False)
            logger.info(f"[save_sensor_equipment_signals] ✅ Saved sensor-equipment readings → {filepath}")
        else:
            logger.info(
                f"[save_sensor_equipment_signals] ⏩ Skipped writing sensor-equipment readings (write_outputs=False)")

    def compute_dmin_across_sites(self):
        """
        Compute the minimum horizontal (2D) distance between any sensor and any component across all sites.

        Returns:
            float: Minimum source-sensor distance (d_min) in meters
        """
        min_distance = float('inf')

        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]
            components = site_obj.comp_dict.values()
            sensors = self.sensor_locations.get(site_name, [])

            for comp in components:
                comp_pos = comp.get("position")
                if comp_pos is None:
                    continue
                cx, cy = comp_pos[:2]

                for sensor in sensors:
                    dx = sensor.x_coord - cx
                    dy = sensor.y_coord - cy
                    dist = (dx ** 2 + dy ** 2) ** 0.5
                    if dist < min_distance:
                        min_distance = dist

        logger.info(f"[compute_dmin_across_sites] ✅ Minimum source-sensor distance: d_min = {min_distance:.2f} m")
        return min_distance

    def compute_dmin_per_site(self, site_obj, site_name):
        """
        Compute the minimum sensor-to-component distance for a single site.

        Args:
            site_obj (Site): Site object containing comp_dict and metadata
            site_name (str): Name of the site for logging

        Returns:
            float: Minimum source-sensor distance for the site in meters
        """
        min_distance = float("inf")
        sensors = self.sensor_locations.get(site_name, [])
        components = site_obj.comp_dict.values()

        for comp in components:
            comp_pos = comp.get("position")
            if comp_pos is None:
                continue
            cx, cy = comp_pos[:2]

            for sensor in sensors:
                dx = sensor.x_coord - cx
                dy = sensor.y_coord - cy
                dist = (dx ** 2 + dy ** 2) ** 0.5
                if dist < min_distance:
                    min_distance = dist

        logger.info(f"[compute_dmin_per_site] 🏭 Site '{site_name}' → d_min = {min_distance:.2f} m")
        return min_distance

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

    def _initialize_sensor_locations(self, sensor_count):
        """
        Initializes sensor locations from the JSON configuration file.
        Expects a list of (x, y, z) tuples or strings in the format "x, y, z".

        Returns:
            list: List of Sensor objects

        Raises:
            ValueError: If sensor positions are missing or improperly defined
        """
        sensor_objects = []

        # === Log site dimensions for reference ===
        site_data = list(self.sitedict.values())[0]  # Assumes uniform site layout

        site_dims = site_data["site_dimensions"]
        assert isinstance(site_dims, tuple) and len(site_dims) == 2, \
            f"[PointSensor] site_dimensions must be (width, height) tuple, got: {site_dims}"

        site_width, site_height = site_dims  # ✅ unpack tuple

        logger.info(
            f"[PointSensor._initialize_sensor_locations] Site dimensions: width={site_width}, height={site_height}")

        # === Load sensor positions from JSON ===
        positions = self.parameters.get("sensor_positions", [])
        print(f"[DEBUG_JSON_LOAD] Number of positions in loaded config = {len(positions)}")

        if not positions or len(positions) < sensor_count:
            raise ValueError(
                f"[PointSensor._initialize_sensor_locations] JSON must contain at least {sensor_count} sensor positions"
            )

        logger.info(f"[PointSensor._initialize_sensor_locations] Loading {sensor_count} sensor positions from JSON")

        for i, pos in enumerate(positions[:sensor_count]):
            try:
                if isinstance(pos, (list, tuple)):
                    x, y = float(pos[0]), float(pos[1])
                    z = float(pos[2]) if len(pos) > 2 else 2.0
                elif isinstance(pos, str) and ',' in pos:
                    parts = [float(p.strip()) for p in pos.split(',')]
                    x, y = parts[0], parts[1]
                    z = parts[2] if len(parts) > 2 else 2.0
                else:
                    raise ValueError(f"Invalid format for position: {pos}")

                # sensor = Sensor(name=f"Sensor_{i + 1}", x_coord=x, y_coord=y, z_coord=z)

                sensor = Sensor(
                    name=f"Sensor_{i + 1}",
                    x_coord=x,
                    y_coord=y,
                    z_coord=z,
                    sensor_type="point",
                    detection_threshold_ppb=self.detection_threshold_ppb
                )

                sensor.site = None  # Will be set during deployment
                sensor_objects.append(sensor)

            except Exception as e:
                raise ValueError(f"[PointSensor._initialize_sensor_locations] Failed to parse sensor {i + 1}: {e}")

        return sensor_objects

    def _deploy_sensors(self):
        """
        Deploy point sensors to each site in the sitedict based on the configured sensor_locations_list.
        Each sensor is cloned for every site and renamed using the site name and sensor index.

        Raises:
            ValueError: If sensor_locations_list is missing or empty.
        """
        if not hasattr(self, 'sensor_locations_list') or not self.sensor_locations_list:
            raise ValueError("[PointSensor._deploy_sensors] sensor_locations_list is missing or empty")

        logger.info("[PointSensor._deploy_sensors] 🚀 Deploying sensors using preloaded configuration")

        # # Added
        # print(f"[DEBUG_INIT_SENSOR_LIST] Loaded {len(self.sensor_locations_list)} sensor positions from configuration:")
        # for j, s in enumerate(self.sensor_locations_list):
        #     print(f"   Sensor {j + 1}: ({s.x_coord}, {s.y_coord}, {s.z_coord})")
        # # Added

        for site_name in self.sitedict:
            sensor_clones = []

            for i, sensor in enumerate(self.sensor_locations_list):
                cloned_sensor = Sensor(
                    name=f"{site_name}_S{i + 1}",
                    x_coord=sensor.x_coord,
                    y_coord=sensor.y_coord,
                    z_coord=sensor.z_coord,
                    sensor_type="point",
                    detection_threshold_ppb=self.detection_threshold_ppb
                )

                cloned_sensor.site = site_name
                sensor_clones.append(cloned_sensor)

                # 📊 Initialize rolling signal history per sensor
                self.signal_history.setdefault(site_name, {})[cloned_sensor.name] = []

                if self.verbose_debug:
                    logger.debug(f"[PointSensor._deploy_sensors] ✅ Created sensor '{cloned_sensor.name}' at ({cloned_sensor.x_coord:.2f}, "
                    f"{cloned_sensor.y_coord:.2f}, {cloned_sensor.z_coord:.2f})"
                )

                # logger.debug(
                #     f"[PointSensor._deploy_sensors] ✅ Created sensor '{cloned_sensor.name}' at ({cloned_sensor.x_coord:.2f}, "
                #     f"{cloned_sensor.y_coord:.2f}, {cloned_sensor.z_coord:.2f})"
                # )

            self.sensors[site_name] = sensor_clones
            self.sensor_locations[site_name] = sensor_clones # Added 11/10/2025 AT 10:25AM
            logger.info(
                f"[PointSensor._deploy_sensors] 🏭 Deployed {len(sensor_clones)} sensors to site '{site_name}'"
            )
            print(f"[DEBUG_DEPLOY] After deployment: {len(sensor_clones)} sensors assigned to site '{site_name}'")

    def _locate_probable_equipment(
            self,
            site_name,
            site_obj,
            rounded_time_min,
            sensor_eq_signal,
            site_signal_ppb,
            background_ppb
    ):
        """
        Locate probable equipment sources based on proximity and wind direction.
        MODIFIED: Only considers equipment that actually contributed methane signal.

        Criteria:
        1. Signal Contribution: Equipment must have contributed >0 ppb signal
        2. Proximity: Equipment close to sensors (especially max signal sensor)
        3. Wind Direction: Equipment upwind of sensors

        Returns:
            log_rows (list): CSV-formatted rows per equipment
            detected_comp_keys (list): component keys to repair
            equipment_sensor_coverage (dict): coverage data for temporal coverage
        """
        logger = logging.getLogger(__name__)
        logger.info(
            f"[ProbableEquipment] Site '{site_name}' already detected — now attributing equipment using signal + proximity + wind criteria")

        # =============================================================================
        # STEP 0: FILTER BY SIGNAL CONTRIBUTION (NEW)
        # =============================================================================

        # NEW: Only consider equipment that actually contributed signal
        equipment_with_signal = set()
        for sensor_id, eq_signals in sensor_eq_signal.items():
            for equipment_name, signal_ppb in eq_signals.items():
                if equipment_name != "_total_methane" and signal_ppb > 0:  # Actually contributed signal
                    equipment_with_signal.add(equipment_name)

        logger.info(f"[ProbableEquipment] Equipment with actual signal contributions: {equipment_with_signal}")

        if not equipment_with_signal:
            logger.warning(
                f"[ProbableEquipment] No equipment contributed signal at {site_name} - no attribution possible")
            return [], [], defaultdict(set)

        # =============================================================================
        # CONFIGURATION OPTIONS - Comment/uncomment to test different approaches
        # =============================================================================

        # OPTION 1: Proximity thresholds (choose one)
        # proximity_threshold_m = 50  # Option A: Close proximity
        # proximity_threshold_m = 100   # Option B: Medium proximity
        proximity_threshold_m = 150   # Option C: Wide proximity

        # OPTION 2: Wind direction sectors (choose one)
        # wind_sector_degrees = 30  # Option A: ±30° upwind sector
        # wind_sector_degrees = 15      # Option B: ±15° narrow upwind sector
        # wind_sector_degrees = 45      # Option C: ±45° wide upwind sector
        wind_sector_degrees = 90      # Option D: ±90° very wide sector

        # OPTION 3: Sensor selection method (choose one)
        # sensor_method = "max_signal"  # Option A: Use sensor with maximum signal
        sensor_method = "all_above_bg" # Option B: Use all sensors above background
        # sensor_method = "all_sensors"  # Option C: Use all sensors regardless

        # OPTION 4: Multiple candidates handling (choose one)
        candidate_method = "all"  # Option A: Select all qualifying equipment
        # candidate_method = "closest"  # Option B: Select closest equipment only
        # candidate_method = "top3"     # Option C: Select top 3 by combined score

        # =============================================================================
        # Get current wind direction and sensor positions
        # =============================================================================

        # Get current wind direction for the site
        wind_direction = self._get_current_wind_direction(site_name, rounded_time_min)
        if wind_direction is None:
            logger.warning(f"[ProbableEquipment] No wind data for {site_name} at t={rounded_time_min}")
            return [], [], defaultdict(set)

        # Get sensor positions and select target sensors based on method
        target_sensors = self._select_target_sensors(
            site_name, sensor_eq_signal, background_ppb, sensor_method
        )

        if not target_sensors:
            logger.warning(f"[ProbableEquipment] No target sensors found for {site_name}")
            return [], [], defaultdict(set)

        logger.info(f"[ProbableEquipment] Using {len(target_sensors)} target sensors: {list(target_sensors.keys())}")

        # =============================================================================
        # Get all equipment positions at the site (FILTERED BY SIGNAL)
        # =============================================================================

        equipment_positions = self._get_equipment_positions(site_name, site_obj)
        if not equipment_positions:
            logger.warning(f"[ProbableEquipment] No equipment found for {site_name}")
            return [], [], defaultdict(set)

        # FILTER: Only keep equipment that contributed signal
        equipment_positions = {
            name: pos for name, pos in equipment_positions.items()
            if name in equipment_with_signal
        }
        # Added
        excluded_signal = set(self._get_equipment_positions(site_name, site_obj).keys()) - equipment_with_signal
        for name in excluded_signal:
            logger.info(f"[AttributionExclusion] ❌ '{name}' excluded: no signal contribution at t={rounded_time_min}")

        # Added

        if not equipment_positions:
            logger.warning(f"[ProbableEquipment] No signal-contributing equipment found for {site_name}")
            return [], [], defaultdict(set)

        logger.info(
            f"[ProbableEquipment] Filtered to {len(equipment_positions)} signal-contributing equipment: {list(equipment_positions.keys())}")

        # =============================================================================
        # Apply proximity and wind direction criteria
        # =============================================================================

        candidate_equipment = []

        for equipment_name, equip_pos in equipment_positions.items():
            equip_scores = []

            # Check criteria against each target sensor
            for sensor_id, sensor_pos in target_sensors.items():

                # Criterion 1: Proximity check
                distance = self._calculate_distance(equip_pos, sensor_pos)
                proximity_ok = distance <= proximity_threshold_m

                # Criterion 2: Wind direction check
                wind_ok = self._is_upwind(equip_pos, sensor_pos, wind_direction, wind_sector_degrees)

                # Combined criteria
                if proximity_ok and wind_ok:
                    score = self._calculate_equipment_score(distance, wind_direction, equip_pos, sensor_pos)
                    equip_scores.append({
                        'sensor_id': sensor_id,
                        'distance': distance,
                        'score': score,
                        'proximity_ok': proximity_ok,
                        'wind_ok': wind_ok
                    })

            # If equipment passes criteria for any sensor, add as candidate
            if equip_scores:
                best_score = max(equip_scores, key=lambda x: x['score'])
                candidate_equipment.append({
                    'equipment_name': equipment_name,
                    'position': equip_pos,
                    'best_score': best_score['score'],
                    'min_distance': min(s['distance'] for s in equip_scores),
                    'sensor_matches': len(equip_scores),
                    'details': equip_scores
                })

        # Added
        # Added: Log exclusions based on proximity or wind mismatch
        contributing_but_excluded = equipment_with_signal - set(
            c['equipment_name'] for c in candidate_equipment)
        for name in contributing_but_excluded:
            logger.info(
                f"[AttributionExclusion] ⚠️ '{name}' excluded: did not meet proximity or wind criteria at t={rounded_time_min}")
        # Added
        # =============================================================================
        # Select final equipment based on candidate method
        # =============================================================================

        if candidate_method == "all":
            selected_equipment = [c['equipment_name'] for c in candidate_equipment]
        elif candidate_method == "closest":
            if candidate_equipment:
                closest = min(candidate_equipment, key=lambda x: x['min_distance'])
                selected_equipment = [closest['equipment_name']]
            else:
                selected_equipment = []
        elif candidate_method == "top3":
            sorted_candidates = sorted(candidate_equipment, key=lambda x: x['best_score'], reverse=True)
            selected_equipment = [c['equipment_name'] for c in sorted_candidates[:3]]

        logger.info(f"[ProbableEquipment] Selected equipment: {selected_equipment}")

        # =============================================================================
        # Build output data structures
        # =============================================================================

        log_rows = []
        equipment_sensor_coverage = defaultdict(set)
        detected_comp_keys = []

        # MODIFIED: Create log entries for ALL equipment in site (not just signal-contributing)
        # This maintains full logging for analysis purposes
        all_site_equipment = set(self._get_equipment_positions(site_name, site_obj).keys())

        for equipment_name in all_site_equipment:
            is_selected = equipment_name in selected_equipment
            contributed_signal = equipment_name in equipment_with_signal

            # Find candidate info if available
            candidate_info = next((c for c in candidate_equipment if c['equipment_name'] == equipment_name), None)

            if candidate_info:
                min_distance = candidate_info['min_distance']
                sensor_matches = candidate_info['sensor_matches']
                best_score = candidate_info['best_score']
            else:
                min_distance = float('inf')
                sensor_matches = 0
                best_score = 0.0

            # Calculate total signal contribution for this equipment
            total_signal_contribution = 0.0
            for sensor_id, eq_signals in sensor_eq_signal.items():
                total_signal_contribution += eq_signals.get(equipment_name, 0.0)

            log_rows.append({
                "site": site_name,
                "time_min": rounded_time_min,
                "equipment": equipment_name,
                "selected": int(is_selected),
                "contributed_signal": int(contributed_signal),  # NEW: Track if equipment contributed signal
                "total_signal_contribution_ppb": round(total_signal_contribution, 4),
                # NEW: Total signal from this equipment
                "proximity_threshold_m": proximity_threshold_m,
                "wind_sector_degrees": wind_sector_degrees,
                "sensor_method": sensor_method,
                "candidate_method": candidate_method,
                "min_distance_m": min_distance if min_distance != float('inf') else None,
                "sensor_matches": sensor_matches,
                "combined_score": best_score,
                "wind_direction": wind_direction,
                "sensor_fraction": sensor_matches / len(target_sensors) if target_sensors else 0.0,
                "equipment_name": equipment_name,
                "site_name": site_name,
                # ADD THESE MISSING COLUMNS:
                "sensor_id": "ALL_SENSORS",  # Since we're using proximity+wind, not individual sensors
                "signal_ppb": total_signal_contribution,  # NOW: Actual signal contribution instead of placeholder
                "site_signal_ppb": site_signal_ppb,
                "z_score": None  # Not applicable for proximity+wind method
            })

            # Add to coverage data if selected
            if is_selected:
                for sensor_id in target_sensors:
                    equipment_sensor_coverage[equipment_name].add(sensor_id)

        # Map selected equipment to component keys
        for equipment_name in selected_equipment:
            comp_keys = self._get_component_keys_for_equipment(site_obj, equipment_name, rounded_time_min)
            detected_comp_keys.extend(comp_keys)

        logger.info(f"[ProbableEquipment] Final component keys: {detected_comp_keys}")
        logger.info(
            f"[ProbableEquipment] Signal filter eliminated {len(all_site_equipment) - len(equipment_with_signal)} non-contributing equipment")

        return log_rows, detected_comp_keys, equipment_sensor_coverage

    def _locate_probable_equipment_adaptive(
            self,
            site_name,
            site_obj,
            rounded_time_min,
            sensor_eq_signal,
            site_signal_ppb,
            background_ppb,
            persistent_sensors,
            temporal_coverage
    ):
        """
        PHASE 3: Adaptive attribution using pure site-specific parameters.
        """
        logger.info(
            f"[PHASE3] Adaptive attribution: {len(persistent_sensors)} persistent sensors, coverage={temporal_coverage:.3f}")

        # Calculate parameters from actual site conditions only

        # 1. Proximity bounds from actual sensor-equipment distances
        min_proximity = self.compute_dmin_per_site(site_obj, site_name)  # Closest sensor-equipment distance

        # Maximum proximity = furthest sensor-equipment distance at this site
        max_distance = 0
        sensors = self.sensor_locations.get(site_name, [])
        for comp in site_obj.comp_dict.values():
            comp_pos = comp.get("position")
            if comp_pos is None:
                continue
            cx, cy = comp_pos[:2]

            for sensor in sensors:
                distance = ((sensor.x_coord - cx) ** 2 + (sensor.y_coord - cy) ** 2) ** 0.5
                if distance > max_distance:
                    max_distance = distance

        max_proximity = max_distance

        # 2. Wind sector bounds from site geometry
        site_dims = self.sitedict[site_name]["site_dimensions"]
        site_width, site_height = site_dims

        # Minimum wind sector = narrowest angle needed to cover site width from furthest sensor
        min_wind_sector = np.degrees(np.arctan(min(site_width, site_height) / max_distance))

        # Maximum wind sector = widest angle needed to cover full site from closest sensor
        max_wind_sector = np.degrees(np.arctan(max(site_width, site_height) / min_proximity))

        # Linear scaling based on temporal coverage
        proximity_threshold_m = min_proximity + (temporal_coverage * (max_proximity - min_proximity))
        wind_sector_degrees = min_wind_sector + (temporal_coverage * (max_wind_sector - min_wind_sector))

        logger.critical(
            f"[PHASE3] Site: {site_width}×{site_height}m, distances: {min_proximity:.1f}-{max_proximity:.1f}m")
        logger.critical(
            f"[PHASE3] Calculated parameters: proximity={proximity_threshold_m:.1f}m, wind_sector={wind_sector_degrees:.1f}°")

        # [Continue with equipment selection logic...]

        # Copy the core logic from _locate_probable_equipment but use our calculated parameters
        equipment_with_signal = set()
        for sensor_id, eq_signals in sensor_eq_signal.items():
            for equipment_name, signal_ppb in eq_signals.items():
                if equipment_name != "_total_methane" and signal_ppb > 0:
                    equipment_with_signal.add(equipment_name)

        if not equipment_with_signal:
            logger.warning(f"[PHASE3] No equipment contributed signal at {site_name}")
            return [], [], defaultdict(set)

        # Get wind direction
        wind_direction = self._get_current_wind_direction(site_name, rounded_time_min)
        if wind_direction is None:
            logger.warning(f"[PHASE3] No wind data for {site_name}")
            return [], [], defaultdict(set)

        # Use only persistent sensors for attribution
        target_sensors = {}
        for sensor_id in persistent_sensors:
            sensor_pos = self._get_sensor_position(site_name, sensor_id)
            if sensor_pos:
                target_sensors[sensor_id] = sensor_pos

        # Get equipment positions
        equipment_positions = self._get_equipment_positions(site_name, site_obj)
        equipment_positions = {
            name: pos for name, pos in equipment_positions.items()
            if name in equipment_with_signal
        }

        # Apply proximity and wind criteria with CALCULATED parameters
        candidate_equipment = []
        for equipment_name, equip_pos in equipment_positions.items():
            for sensor_id, sensor_pos in target_sensors.items():
                distance = self._calculate_distance(equip_pos, sensor_pos)
                proximity_ok = distance <= proximity_threshold_m
                wind_ok = self._is_upwind(equip_pos, sensor_pos, wind_direction, wind_sector_degrees)

                if proximity_ok and wind_ok:
                    candidate_equipment.append(equipment_name)
                    break

        selected_equipment = list(set(candidate_equipment))
        logger.critical(f"[PHASE3] Selected with calculated parameters: {selected_equipment}")

        # Map to component keys
        detected_comp_keys = []
        for equipment_name in selected_equipment:
            comp_keys = self._get_component_keys_for_equipment(site_obj, equipment_name, rounded_time_min)
            detected_comp_keys.extend(comp_keys)

        # Build return data
        equipment_sensor_coverage = defaultdict(set)
        for equipment_name in selected_equipment:
            for sensor_id in target_sensors:
                equipment_sensor_coverage[equipment_name].add(sensor_id)

        return [], detected_comp_keys, equipment_sensor_coverage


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
            logger.error(f"[_get_current_wind_direction] Error getting wind data: {e}")
            return None

    def _select_target_sensors(self, site_name, sensor_eq_signal, background_ppb, method):
        """Select which sensors to use for attribution based on method."""
        target_sensors = {}

        if method == "max_signal":
            # Find sensor with maximum total signal
            sensor_totals = {sid: sum(vals.values()) for sid, vals in sensor_eq_signal.items()}
            if sensor_totals:
                max_sensor_id = max(sensor_totals, key=sensor_totals.get)
                sensor_pos = self._get_sensor_position(site_name, max_sensor_id)
                if sensor_pos:
                    target_sensors[max_sensor_id] = sensor_pos

        elif method == "all_above_bg":
            # Use all sensors with signal above background
            for sid, eq_sigs in sensor_eq_signal.items():
                total_signal = sum(eq_sigs.values())
                if total_signal > background_ppb:
                    sensor_pos = self._get_sensor_position(site_name, sid)
                    if sensor_pos:
                        target_sensors[sid] = sensor_pos

        elif method == "all_sensors":
            # Use all sensors regardless of signal level
            for sid in sensor_eq_signal.keys():
                sensor_pos = self._get_sensor_position(site_name, sid)
                if sensor_pos:
                    target_sensors[sid] = sensor_pos

        return target_sensors

    def _get_sensor_position(self, site_name, sensor_id):
        """Get position of specific sensor."""
        try:
            logger.critical(f"[DEBUG_SENSOR_ID] Received sensor_id={sensor_id} (site={site_name})")
            sensors = self.sensor_locations.get(site_name, [])

            # # Normalize variations: Sensor_8 → 8, S8 → 8
            # sensor_num_str = sensor_id.replace("Sensor_", "").replace("S", "")
            # sensor_idx = int(sensor_num_str) - 1

            # Extract the numeric index from the end of sensor_id safely
            parts = str(sensor_id).split("_")
            for part in reversed(parts):
                if part.lstrip("S").isdigit():
                    sensor_num_str = part.lstrip("S")
                    break
            else:
                raise ValueError(f"Cannot extract sensor number from '{sensor_id}'")

            sensor_idx = int(sensor_num_str) - 1

            if 0 <= sensor_idx < len(sensors):
                sensor = sensors[sensor_idx]
                return (sensor.x_coord, sensor.y_coord, sensor.z_coord)
            return None

        except Exception as e:
            logger.error(f"[_get_sensor_position] Error getting sensor position: {e}")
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
            logger.error(f"[_get_equipment_positions] Error getting equipment positions: {e}")

        return equipment_positions

    def _calculate_distance(self, pos1, pos2):
        """Calculate 2D distance between two positions."""
        dx = pos1[0] - pos2[0]
        dy = pos1[1] - pos2[1]
        return (dx ** 2 + dy ** 2) ** 0.5

    def _is_upwind(self, equipment_pos, sensor_pos, wind_direction, sector_degrees):
        """Check if equipment is upwind of sensor within sector."""
        # Calculate angle from equipment to sensor
        dx = sensor_pos[0] - equipment_pos[0]
        dy = sensor_pos[1] - equipment_pos[1]

        equipment_to_sensor_angle = (np.degrees(np.arctan2(dy, dx)) + 360) % 360

        # Check if wind direction aligns with equipment-to-sensor direction
        angle_diff = abs(equipment_to_sensor_angle - wind_direction)
        angle_diff = min(angle_diff, 360 - angle_diff)  # Handle wrap-around

        return angle_diff <= sector_degrees

    def _calculate_equipment_score(self, distance, wind_direction, equipment_pos, sensor_pos):
        """Calculate combined score for equipment (higher = better candidate)."""
        # Proximity score (closer = higher score)
        proximity_score = 1000 / (distance + 1)  # Avoid division by zero

        # Wind alignment score (better alignment = higher score)
        dx = sensor_pos[0] - equipment_pos[0]
        dy = sensor_pos[1] - equipment_pos[1]
        equipment_to_sensor_angle = (np.degrees(np.arctan2(dy, dx)) + 360) % 360

        angle_diff = abs(equipment_to_sensor_angle - wind_direction)
        angle_diff = min(angle_diff, 360 - angle_diff)

        wind_score = 90 - angle_diff  # Perfect alignment = 90, perpendicular = 0

        # Combined score
        return proximity_score + wind_score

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

    def write_equipment_coverage_csv(self, current_time_min, coverage_records):
        """
        Save per-sensor equipment coverage at the current timestep to a CSV file.
        Only writes the file if coverage_records is not empty.
        """
        if not coverage_records:
            logger.warning(f"[write_equipment_coverage_csv] ⛔ No equipment coverage at t={current_time_min}")
            return

        # ✅ INSERT THIS LOG
        logger.info(
            f"[write_equipment_coverage_csv] Saving equipment coverage for program_name={self.program_name}, MC={self.mc_num}, timestep={current_time_min}"
        )

        df = pd.DataFrame(coverage_records)
        output_dir = os.path.join(
            self.base_output_dir,
            "equipment_coverage_summary",
        # output_dir = os.path.join(
        #     "PostSimulationDebugAndAnalysis",
        #     "equipment_coverage_summary",
            self.program_name,
            f"MC_{self.mc_num}"
        )
        os.makedirs(output_dir, exist_ok=True)

        # filename = f"equipment_coverage_summary_t{int(current_time_min)}.csv"
        filename = f"equipment_level_temporal_coverage_t{int(current_time_min)}.csv"
        filepath = os.path.join(output_dir, filename)
        df.to_csv(filepath, index=False)

        logger.info(f"[write_equipment_coverage_csv] ✅ Saved coverage summary with {len(df)} rows → {filepath}")

    def _deploy_sensors_at_site(self, site_name):
        """
        Deploy sensors at a specific site using configuration or algorithmic placement.

        Args:
            site_name (str): Name of the site to deploy sensors at
        """
        # Initialize the sensor list for this site
        self.sensors[site_name] = []

        # Determine number of sensors to place
        sensor_count = self.num_sensors_per_site
        if sensor_count == 0:
            logger.warning(f"[PointSensor._deploy_sensors_at_site] No sensors to position for site {site_name}")
            return

        # Create sensor objects using the initialize function
        sensor_objects = self._initialize_sensor_locations(sensor_count)

        # Rename sensors to include site name for clarity
        for i, sensor in enumerate(sensor_objects):
            sensor.name = f"{site_name}_S{i + 1}"

            sensor.site = site_name

        # Assign to this site
        self.sensors[site_name] = sensor_objects

        logger.info(
            f"[PointSensor._deploy_sensors_at_site] Deployed {len(sensor_objects)} sensors at site {site_name}")

    def reset_signal_processing(self):
        """Reset signal processing state to initial values."""
        logger.info("[reset_signal_processing] Resetting background estimates and signal smoothers")
        self.active_puffs = {site: [] for site in self.sitedict}
        self.active_emission_indices = {site: {} for site in self.sitedict}

        self.puff_history = {}
        self.background_estimate = {}
        self.signal_smoother = {}

    def _export_puff_snapshot(self, df_debug, site_name, current_time_min, rounded_time_min):

        """
        Saves the current snapshot of all active puffs at a site to CSV.
        """
        if self.verbose_debug:
            logger.debug(f"[export_puff_snapshot] Writing puff snapshot for site={site_name} at t={current_time_min} min")

        # logger.debug(f"[export_puff_snapshot] Writing puff snapshot for site={site_name} at t={current_time_min} min")

        df_debug["snapshot_time_min"] = current_time_min + 1
        df_debug["puff_age_sec"] = df_debug.get("puff_age_seconds", np.nan)
        df_debug["site"] = site_name
        df_debug.drop(columns=["puff_age_seconds"], inplace=True, errors="ignore")
        # df_debug.sort_values(by="puff_start_min", inplace=True)
        df_debug["puff_start_time"] = df_debug.get("t0", np.nan)
        df_debug.sort_values(by="puff_start_time", inplace=True)

        # debug_dir = f"PostSimulationDebugAndAnalysis/debug_puffs/{self.program_name}/MC_{self.mc_num}"
        debug_dir = os.path.join(self.base_output_dir, "debug_puffs", self.program_name, f"MC_{self.mc_num}")

        os.makedirs(debug_dir, exist_ok=True)

        # file_path = f"{debug_dir}/debug_puffs_t{int(current_time_min) + 1}_{site_name}.csv"
        file_path = f"{debug_dir}/debug_puffs_t{rounded_time_min + 1}_{site_name}.csv"

        df_debug.to_csv(file_path, index=False)

        logger.info(f"[export_puff_snapshot] 🧪 Exported {len(df_debug)} puffs to: {file_path}")

    def _export_site_temporal_coverage(self, site_name, current_time_min, sensor_totals, background_ppb):
        """
        PHASE 1: Export site-level temporal coverage with proper sensor activation counting.
        - Count how many sensors had total signal > background
        - Track these counts globally for temporal coverage calculation
        """
        if self.verbose_debug:
            logger.debug(f"[PHASE1_COVERAGE] Processing site: {site_name} at t={current_time_min}")

        # logger.debug(f"[PHASE1_COVERAGE] Processing site: {site_name} at t={current_time_min}")

        # Count sensors above background
        sensor_ids_above_bg = [sid for sid, val in sensor_totals.items() if val > background_ppb]
        num_above_bg = len(sensor_ids_above_bg)

        # ✅ ADD THIS DEBUG LINE:
        logger.critical(
            f"[DEBUG_ACTIVATION] t={current_time_min}, site={site_name}, num_above_bg={num_above_bg}, before_update={dict(self.sensor_activation_counts)}")

        # ✅ PHASE 1: Track sensor activation counts globally (not per site)
        self.sensor_activation_counts[num_above_bg] += 1

        # ✅ ADD THIS DEBUG LINE:
        logger.critical(f"[DEBUG_ACTIVATION] after_update={dict(self.sensor_activation_counts)}")
        if self.verbose_debug:
            logger.debug(f"[PHASE1_COVERAGE] t={current_time_min}: {num_above_bg} sensors above background, running total: {dict(self.sensor_activation_counts)}")

        # logger.debug(
        #     f"[PHASE1_COVERAGE] t={current_time_min}: {num_above_bg} sensors above background, running total: {dict(self.sensor_activation_counts)}")

        # Continue with existing per-site export for debugging
        if num_above_bg == 0:
            if self.verbose_debug:
                logger.debug(f"[PHASE1_COVERAGE] No sensors above background at t={current_time_min} for {site_name}")
            return

            # logger.debug(f"[PHASE1_COVERAGE] No sensors above background at t={current_time_min} for {site_name}")
            # return

        total_sensors = self.simulation_total_sensors
        fraction = round(num_above_bg / total_sensors, 4) if total_sensors > 0 else 0.0

        record = {
            "timestep_min": int(current_time_min),
            "site_name": site_name,
            "sensors_above_background": num_above_bg,
            "total_sensors": total_sensors,
            "fraction": fraction,
            "sensor_ids_above_background": ",".join(sensor_ids_above_bg),
            "sensor_ids_total": ",".join(sensor_totals.keys())
        }

        # Export per-timestep file (existing functionality)
        output_dir = os.path.join(
            self.base_output_dir,
            "site_temporal_coverage",
        # output_dir = os.path.join(
        #     "PostSimulationDebugAndAnalysis",
        #     "site_temporal_coverage",

            self.program_name,
            f"MC_{self.mc_num}"
        )
        os.makedirs(output_dir, exist_ok=True)

        # out_path = os.path.join(output_dir, f"site_level_temporal_coverage_t{int(current_time_min)}.csv")
        # pd.DataFrame([record]).to_csv(out_path, index=False)

        out_path = os.path.join(output_dir, f"site_level_temporal_coverage_t{int(current_time_min)}.csv")
        print(f"[DEBUG] Writing site-level temporal coverage CSV to: {out_path}")

        if self.write_outputs:
            pd.DataFrame([record]).to_csv(out_path, index=False)
            logger.info(f"[PHASE1_COVERAGE] ✅ Saved to {out_path}")
        else:
            logger.info(f"[PHASE1_COVERAGE] ⏩ Skipped writing site-level temporal coverage (write_outputs=False)")

        # logger.debug(f"[PHASE1_COVERAGE] ✅ Saved to {out_path}")
        if self.verbose_debug:
            logger.debug(f"[PHASE1_COVERAGE] ✅ Saved to {out_path}")

    def _export_detection_log(self, detection_log, current_time_min):
        """
        Saves site-level detection diagnostics at a timestep to CSV.
        Each row represents one equipment at a site with aggregate sensor data.
        """
        if self.verbose_debug:
            logger.debug(f"[export_detection_log] Saving site-level detection log at t={current_time_min} min")
        # logger.debug(f"[export_detection_log] Saving site-level detection log at t={current_time_min} min")

        if not detection_log:
            logger.warning(f"[export_detection_log] No detections to log at t={current_time_min}")
            return

        log_dir = os.path.join(
            self.base_output_dir,
            "equipment_detection_diagnostics",
        # log_dir = os.path.join(
        #     "PostSimulationDebugAndAnalysis",
        #     # "detection_validation",
        #     "equipment_detection_diagnostics",

            f"{self.program_name}_threshold_{int(self.detection_threshold_ppb)}ppb",
            # self.program_name,
            f"MC_{self.mc_num}"
        )
        os.makedirs(log_dir, exist_ok=True)

        # out_path = os.path.join(log_dir, f"detection_log_t{int(current_time_min + 1)}.csv")
        #
        # df = pd.DataFrame(detection_log)
        # # df["sensor_fraction"] = df["sensor_fraction"].round(3)  # Ensure consistent formatting
        # if "sensor_fraction" in df.columns:
        #     df["sensor_fraction"] = df["sensor_fraction"].round(3)
        # else:
        #     logger.warning(
        #         f"[export_detection_log] ⚠️ 'sensor_fraction' column not found in detection_log at t={current_time_min}")
        #
        # df.to_csv(out_path, index=False)
        #
        # logger.info(f"[export_detection_log] 🧾 Site-level detection log exported: {out_path}")

        out_path = os.path.join(log_dir, f"detection_log_t{int(current_time_min + 1)}.csv")

        df = pd.DataFrame(detection_log)
        if "sensor_fraction" in df.columns:
            df["sensor_fraction"] = df["sensor_fraction"].round(3)

        if self.write_outputs:
            df.to_csv(out_path, index=False)
            logger.info(f"[export_detection_log] 🧾 Site-level detection log exported: {out_path}")
        else:
            logger.info(f"[export_detection_log] ⏩ Skipped writing detection log (write_outputs=False)")

        for row in detection_log:
            debug_msg = f"[export_detection_log] Site={row.get('site_name')}, Equipment={row.get('equipment_name')}, "

            if "sensors_above_background" in row and "sensor_count" in row:
                debug_msg += f"Sensors={row['sensors_above_background']} / {row['sensor_count']}, "

            # if "sensor_fraction" in row:
            #     debug_msg += f"Fraction={row['sensor_fraction']:.2f}, "

            if "total_signal_ppb" in row:
                debug_msg += f"Signal={row['total_signal_ppb']:.2f}, "

            if "net_enhancement_ppb" in row:
                debug_msg += f"Enhancement={row['net_enhancement_ppb']:.2f}, "

            debug_msg += f"→ Detected={row.get('detected')}"

            # logger.debug(debug_msg)

    def _export_site_detection_summary(self, detected_sites, current_time_min):
        """
        Saves a summary CSV listing which sites had detections at the given timestep.
        """

        if self.verbose_debug:
            logger.debug(f"[PointSensor._export_site_detection_summary] Logging site detections at t={current_time_min} sec"
        )
        # logger.debug(
        #     f"[PointSensor._export_site_detection_summary] Logging site detections at t={current_time_min} sec"
        # )

        if not detected_sites:
            logger.info(
                f"[PointSensor._export_site_detection_summary] Skipping CSV at t={current_time_min} — no site detections"
            )
            return  # ⛔ Skip empty export

        output_dir = os.path.join(
            self.base_output_dir,
            "site_detection_summary",

        # output_dir = os.path.join(
        #     "PostSimulationDebugAndAnalysis",
        #     "site_detection_summary",

            # self.program_name,
            f"{self.program_name}_threshold_{int(self.detection_threshold_ppb)}ppb",
            f"MC_{self.mc_num}"
        )
        os.makedirs(output_dir, exist_ok=True)

        df = pd.DataFrame({
            "timestep_sec": [current_time_min] * len(detected_sites),
            "site_name": detected_sites
        })

        # out_path = os.path.join(output_dir, f"site_detection_t{int(current_time_min)}.csv")
        # df.to_csv(out_path, index=False)
        #
        # logger.info(f"[PointSensor._export_site_detection_summary] 🗂 Saved site detection summary to {out_path}")

        out_path = os.path.join(output_dir, f"site_detection_t{int(current_time_min)}.csv")

        if self.write_outputs:
            df.to_csv(out_path, index=False)
            logger.info(f"[PointSensor._export_site_detection_summary] 🗂 Saved site detection summary to {out_path}")
        else:
            logger.info(
                f"[PointSensor._export_site_detection_summary] ⏩ Skipped site detection summary (write_outputs=False)")

    # Commented 08/01/2025 AT 11:02AM
    def save_site_detection_summary(self, total_timesteps):
        """
        Summarize how often each site was detected across all timesteps.
        Output is a CSV with one row per site showing its temporal coverage.

        Args:
            total_timesteps (int): Total number of timesteps in the simulation
        """
        logger.info("[PointSensor.save_site_detection_summary] 🧾 Computing site-level temporal coverage summary")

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
            logger.warning("[PointSensor.save_site_detection_summary] ⚠️ No site detections were recorded")
            return

        output_dir = os.path.join(
            self.base_output_dir,
            "site_temporal_coverage",
        # output_dir = os.path.join(
        #     "PostSimulationDebugAndAnalysis",
        #     "site_temporal_coverage",

            self.program_name,
            f"MC_{self.mc_num}"
        )
        os.makedirs(output_dir, exist_ok=True)

        # out_path = os.path.join(output_dir, "site_detection_summary.csv")
        # pd.DataFrame(rows).to_csv(out_path, index=False)
        #
        # logger.info(f"[PointSensor.save_site_detection_summary] ✅ Site detection summary saved to: {out_path}")

        out_path = os.path.join(output_dir, "site_detection_summary.csv")

        if self.write_outputs:
            pd.DataFrame(rows).to_csv(out_path, index=False)
            logger.info(f"[PointSensor.save_site_detection_summary] ✅ Site detection summary saved to: {out_path}")
        else:
            logger.info(
                f"[PointSensor.save_site_detection_summary] ⏩ Skipped site detection summary (write_outputs=False)")

    # def save_equipment_sensor_positions(self):
    #     """
    #     Export equipment and sensor positions to CSV for spatial analysis and plotting.
    #     Creates a comprehensive mapping of all equipment and sensor locations within each site.
    #     """
    #     logger.info(
    #         f"[save_equipment_sensor_positions] Exporting spatial layout for program '{self.program_name}', MC {self.mc_num}"
    #     )
    #
    #     position_records = []
    #
    #     for site_name, site_data in self.sitedict.items():
    #         site_obj = site_data["parameters"]
    #
    #         # ✅ Validate and unpack site dimensions (no fallback)
    #         site_dims = site_data["site_dimensions"]
    #         assert isinstance(site_dims, tuple) and len(site_dims) == 2, \
    #             f"[save_equipment_sensor_positions] site_dimensions must be a (width, height) tuple, got: {site_dims}"
    #         site_width, site_height = site_dims
    #
    #         # Export equipment positions
    #         if hasattr(site_obj, 'comp_dict') and site_obj.comp_dict:
    #
    #             for comp_key, comp_data in site_obj.comp_dict.items():
    #                 position = comp_data.get("position", [0, 0, 0])
    #                 equipment_name = comp_data.get("equipment_name", "unknown")
    #                 comp_type = comp_data.get("type", "unknown")
    #
    #                 position_records.append({
    #                     "site_name": site_name,
    #                     "site_width": site_width,
    #                     "site_height": site_height,
    #                     "object_type": "equipment",
    #                     "object_name": equipment_name,
    #                     "component_key": comp_key,
    #                     "component_type": comp_type,
    #                     "x_coord": position[0],
    #                     "y_coord": position[1],
    #                     "z_coord": position[2],
    #                     "sensor_id": None,
    #                     "detection_threshold_ppb": None
    #                 })
    #
    #         # Export sensor positions
    #         sensors = self.sensor_locations.get(site_name, [])
    #         for sensor_idx, sensor in enumerate(sensors):
    #             sensor_id = f"S{sensor_idx + 1}"
    #
    #             position_records.append({
    #                 "site_name": site_name,
    #                 "site_width": site_width,
    #                 "site_height": site_height,
    #                 "object_type": "sensor",
    #                 "object_name": f"{site_name}_{sensor_id}",
    #                 "component_key": None,
    #                 "component_type": "point_sensor",
    #                 "x_coord": sensor.x_coord,
    #                 "y_coord": sensor.y_coord,
    #                 "z_coord": sensor.z_coord,
    #                 # "sensor_id": sensor_id,
    #                 "sensor_id": f"{site_name}_{sensor_id}",
    #                 "detection_threshold_ppb": self.detection_threshold_ppb
    #             })
    #
    #     # Create output directory with MC number in the folder name
    #     output_dir = os.path.join(
    #         "PostSimulationDebugAndAnalysis",
    #         "spatial_layout",
    #         f"{self.program_name}_MC_{self.mc_num}"
    #     )
    #     os.makedirs(output_dir, exist_ok=True)
    #
    #     # Save to CSV with unique filename
    #     df = pd.DataFrame(position_records)
    #     filename = f"equipment_sensor_positions_MC_{self.mc_num}.csv"
    #     filepath = os.path.join(output_dir, filename)
    #     df.to_csv(filepath, index=False)
    #
    #     logger.info(f"[save_equipment_sensor_positions] ✅ Saved {len(position_records)} position records to {filepath}")
    #
    #     # Log summary statistics
    #     equipment_names = df[df["object_type"] == "equipment"]["object_name"].unique()
    #     equipment_count = len(equipment_names)
    #     sensor_count = len(df[df["object_type"] == "sensor"])
    #     logger.info(
    #         f"[save_equipment_sensor_positions] Summary: {equipment_count} equipment, {sensor_count} sensors across {len(self.sitedict)} sites"
    #     )

    def save_equipment_sensor_positions(self):
        """
        Export equipment and sensor positions to CSV for spatial analysis and plotting.
        Creates a comprehensive mapping of all equipment and sensor locations within each site.
        """
        logger.info(
            f"[save_equipment_sensor_positions] Exporting spatial layout for program '{self.program_name}', MC {self.mc_num}"
        )

        position_records = []

        # # Added
        # # --- DEBUG: how many sensors per site are present right now? ---
        # print("\n[DEBUG] sensor_locations overview:")
        # try:
        #     print("  sites:", list(self.sensor_locations.keys()))
        #     for sname, sensors in self.sensor_locations.items():
        #         print(f"  {sname}: {len(sensors)} sensors")
        # except Exception as e:
        #     print(f"  (could not inspect sensor_locations) {e}")
        # print("[DEBUG] end overview\n")
        # # ---------------------------------------------------------------
        # # Added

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

            # Export sensor positions
            sensors = self.sensor_locations.get(site_name, [])
            for sensor_idx, sensor in enumerate(sensors):
                sensor_id = f"S{sensor_idx + 1}"

                position_records.append({
                    "site_name": site_name,
                    "site_width": site_width,
                    "site_height": site_height,
                    "object_type": "sensor",
                    "object_name": f"{site_name}_{sensor_id}",
                    "component_key": None,
                    "component_type": "point_sensor",
                    "x_coord": sensor.x_coord,
                    "y_coord": sensor.y_coord,
                    "z_coord": sensor.z_coord,
                    "sensor_id": f"{site_name}_{sensor_id}",
                    "detection_threshold_ppb": self.detection_threshold_ppb
                })

        # Create output directory with MC number in the folder name
        output_dir = os.path.join(
            self.base_output_dir,
            "spatial_layout",
        # output_dir = os.path.join(
        #     "PostSimulationDebugAndAnalysis",
        #     "spatial_layout",

            f"{self.program_name}_MC_{self.mc_num}"
        )
        os.makedirs(output_dir, exist_ok=True)

        df = pd.DataFrame(position_records)
        filename = f"equipment_sensor_positions_MC_{self.mc_num}.csv"
        filepath = os.path.join(output_dir, filename)

        # 🔹 Only write if outputs are enabled
        if self.write_outputs:
            df.to_csv(filepath, index=False)
            logger.info(
                f"[save_equipment_sensor_positions] ✅ Saved {len(position_records)} position records to {filepath}")
        else:
            logger.info(
                f"[save_equipment_sensor_positions] ⏩ Skipped writing equipment/sensor positions (write_outputs=False)")

        # Log summary statistics (always log, even if skipped writing)
        equipment_names = df[df["object_type"] == "equipment"]["object_name"].unique()
        equipment_count = len(equipment_names)
        sensor_count = len(df[df["object_type"] == "sensor"])
        logger.info(
            f"[save_equipment_sensor_positions] Summary: {equipment_count} equipment, {sensor_count} sensors across {len(self.sitedict)} sites"
        )

    def save_sensor_contributions(self, current_time_min):
        """
        Vectorized + chunked version:
        For each sensor at each site, estimate methane concentration from each active puff.
        Results are buffered in memory as NumPy structured arrays (chunked per site).
        """
        start = time.perf_counter()

        # Predefine dtype ONCE (outside loops)
        dtype = [
            ("timestep_sec", "f4"),
            ("sensor_id", "U20"),
            ("site", "U20"),
            ("puff_id", "U30"),
            ("comp_key", "U30"),
            ("q_kg", "f4"),
            ("flux_g_s", "f4"),
            ("sensor_x", "f4"),
            ("sensor_y", "f4"),
            ("sensor_z", "f4"),
            ("source_x", "f4"),
            ("source_y", "f4"),
            ("source_z", "f4"),
            ("c_ppb", "f4"),
            ("sensor_quadrant", "i1"),
            ("wind_sector_alignment", "f4"),
            ("distance_m", "f4"),
            ("x_rot", "f4"),
            ("y_rot", "f4"),
            ("dz", "f4"),
            ("sigma_y", "f4"),
            ("sigma_z", "f4"),
            ("wind_speed", "f4"),
            ("t_elapsed_hr", "f4"),
            ("puff_age_sec", "f4"),
            ("puff_start_time_sec", "f4"),
            ("wind_direction", "f4"),
            ("episode_duration", "f4"),
            ("stability_class", "f4"),
        ]

        for site_name, site_data in self.sitedict.items():
            active_puffs = self.active_puffs.get(site_name, [])
            if not active_puffs:
                continue

            # === Puff tensors ===
            puff_tensor_dict = {
                "x0": torch.tensor([p["x0"] for p in active_puffs], dtype=torch.float32),
                "y0": torch.tensor([p["y0"] for p in active_puffs], dtype=torch.float32),
                "z0": torch.tensor([p["z0"] for p in active_puffs], dtype=torch.float32),
                "t0": torch.tensor([p["t0"] for p in active_puffs], dtype=torch.float32),
                "q": torch.tensor([p["q"] for p in active_puffs], dtype=torch.float32),
                "wind_speed": torch.tensor(
                    [self.emission_metadata[site_name][p["comp_key"]]["wind_speed"] for p in active_puffs],
                    dtype=torch.float32,
                ),
                "wind_direction": torch.tensor(
                    [self.emission_metadata[site_name][p["comp_key"]]["wind_direction"] for p in active_puffs],
                    dtype=torch.float32,
                ),
                "stab_idx": torch.tensor([int(p["stab_idx"]) for p in active_puffs], dtype=torch.long),
            }

            logger.critical(
                f"[DEBUG_STAB_SAVE] site={site_name}, puff_tensor_dict keys={list(puff_tensor_dict.keys())}")

            sensors = self.sensor_locations.get(site_name, [])

            # # Debugging only
            # print(f"[DEBUG] Site '{site_name}' has {len(sensors)} sensors at export time")
            # for idx, s in enumerate(sensors):
            #     print(f"  - Sensor {idx + 1}: x={s.x_coord}, y={s.y_coord}, z={s.z_coord}")
            # # Debugging only

            if not sensors:
                continue

            sensor_tf = {
                "x": torch.tensor([s.x_coord for s in sensors], dtype=torch.float32),
                "y": torch.tensor([s.y_coord for s in sensors], dtype=torch.float32),
                "z": torch.tensor([s.z_coord for s in sensors], dtype=torch.float32),
            }

            # === Batched dispersion ===
            c_ppb_tensor, meta_dict, valid_mask = gaussian_puff_concentration_torch_point_batch(
                puff_tensor_dict, sensor_tf, current_time_min
            )

            # Always force IDs to simple S1, S2, ...
            sensor_ids = [f"S{i + 1}" for i, _ in enumerate(sensors)]

            # Get valid pairs
            sensor_indices, puff_indices = np.where(valid_mask.cpu().numpy())
            n_pairs = len(sensor_indices)
            if n_pairs == 0:
                continue

            # === Chunked block allocation ===
            chunk_size = 1000  # prevent large allocations
            for start_idx in range(0, n_pairs, chunk_size):
                end_idx = min(start_idx + chunk_size, n_pairs)
                idx_s = sensor_indices[start_idx:end_idx]
                idx_p = puff_indices[start_idx:end_idx]

                rows = np.zeros(end_idx - start_idx, dtype=dtype)

                # Fill vectorized fields
                rows["timestep_sec"] = current_time_min + 1
                rows["sensor_id"] = np.array([sensor_ids[s] for s in idx_s])
                rows["site"] = site_name
                rows["puff_id"] = np.array([active_puffs[p].get("puff_id", "-1") for p in idx_p])
                rows["comp_key"] = np.array([active_puffs[p].get("comp_key", "") for p in idx_p])
                rows["q_kg"] = np.array([active_puffs[p].get("q_kg", 0.0) for p in idx_p])

                # Lookup metadata
                flux_vals, wind_speeds, wind_dirs, pos_x, pos_y, pos_z = [], [], [], [], [], []
                for p in idx_p:
                    comp_key = active_puffs[p]["comp_key"]
                    meta = self.emission_metadata[site_name][comp_key]
                    flux_vals.append(meta["flux_g_s"])
                    wind_speeds.append(meta["wind_speed"])
                    wind_dirs.append(meta["wind_direction"])
                    pos_x.append(meta["pos"][0])
                    pos_y.append(meta["pos"][1])
                    pos_z.append(meta["pos"][2])

                rows["flux_g_s"] = np.array(flux_vals)
                rows["source_x"] = np.array(pos_x)
                rows["source_y"] = np.array(pos_y)
                rows["source_z"] = np.array(pos_z)

                # Sensor positions
                rows["sensor_x"] = np.array([sensors[s].x_coord for s in idx_s])
                rows["sensor_y"] = np.array([sensors[s].y_coord for s in idx_s])
                rows["sensor_z"] = np.array([sensors[s].z_coord for s in idx_s])

                # Concentrations and meta
                rows["c_ppb"] = c_ppb_tensor[idx_s, idx_p].cpu().numpy()
                rows["distance_m"] = meta_dict["distance_3d_m"][idx_s, idx_p].cpu().numpy()
                rows["x_rot"] = meta_dict["x_rot"][idx_s, idx_p].cpu().numpy()
                rows["y_rot"] = meta_dict["y_rot"][idx_s, idx_p].cpu().numpy()
                rows["dz"] = meta_dict["dz"][idx_s, idx_p].cpu().numpy()
                rows["sigma_y"] = meta_dict["sigma_y"][idx_s, idx_p].cpu().numpy()
                rows["sigma_z"] = meta_dict["sigma_z"][idx_s, idx_p].cpu().numpy()
                rows["wind_speed"] = np.array(wind_speeds)
                rows["wind_direction"] = np.array(wind_dirs)
                rows["t_elapsed_hr"] = meta_dict["t_elapsed_hr"][0, idx_p].cpu().numpy()
                rows["stability_class"] = meta_dict["stability_class"][0, idx_p].cpu().numpy()

                # Derived fields
                dx = rows["sensor_x"] - rows["source_x"]
                dy = rows["sensor_y"] - rows["source_y"]
                angle_to_sensor = (np.degrees(np.arctan2(dy, dx)) + 360) % 360
                alignment = (angle_to_sensor - rows["wind_direction"] + 360) % 360
                rows["wind_sector_alignment"] = np.minimum(alignment, 360 - alignment)
                rows["sensor_quadrant"] = (
                        ((dx >= 0) & (dy >= 0)).astype(int) * 1 +
                        ((dx >= 0) & (dy < 0)).astype(int) * 2 +
                        ((dx < 0) & (dy < 0)).astype(int) * 3 +
                        ((dx < 0) & (dy >= 0)).astype(int) * 4
                )
                rows["puff_age_sec"] = current_time_min + 1 - np.array([active_puffs[p].get("t0", 0) for p in idx_p])
                rows["puff_start_time_sec"] = np.array([active_puffs[p].get("t0_sec", np.nan) for p in idx_p])
                rows["episode_duration"] = np.array([
                    self.sensor_episodes.get(site_name, {}).get(sensor_ids[s], {}).get("duration", 0)
                    for s in idx_s
                ])

                # === Buffer each chunk ===
                if not hasattr(self, "_sensor_contrib_buffer"):
                    self._sensor_contrib_buffer = []
                self._sensor_contrib_buffer.append(rows)

                # Flush if buffer too big
                total_rows = sum(len(arr) for arr in self._sensor_contrib_buffer)
                if total_rows >= 5000:
                    self._flush_sensor_contrib_buffer(current_time_min)

        end = time.perf_counter()
        if self.verbose_debug:
            logger.debug(f"[save_sensor_contributions] ⏱ Vectorized time = {end - start:.4f} seconds")

    def _flush_sensor_contrib_buffer(self, current_time_min=None, output_dir=None):
    # def _flush_sensor_contrib_buffer(self, current_time_min=None, output_dir="PostSimulationDebugAndAnalysis"):
        """
        Flush the in-memory buffer to disk as Parquet files and clear it.
        Each chunk in the buffer is written separately (no np.concatenate).
        """
        if not hasattr(self, "_sensor_contrib_buffer") or not self._sensor_contrib_buffer:
            return 0  # nothing to flush

        # flush_dir = os.path.join(output_dir, "sensor_contributions", self.program_name, f"MC_{self.mc_num}")

        if output_dir is None:
            output_dir = self.base_output_dir
        flush_dir = os.path.join(output_dir, "sensor_contributions", self.program_name, f"MC_{self.mc_num}")


        os.makedirs(flush_dir, exist_ok=True)

        if not hasattr(self, "_flush_counter"):
            self._flush_counter = 0

        total_rows = 0
        for i, arr in enumerate(self._sensor_contrib_buffer):
            self._flush_counter += 1
            df = pd.DataFrame(arr)

            if current_time_min is None:
                filename = f"sensor_contrib_flush{self._flush_counter}_chunk{i}_FINAL.parquet"
            else:
                filename = f"sensor_contrib_flush{self._flush_counter}_chunk{i}_t{int(current_time_min)}.parquet"

            filepath = os.path.join(flush_dir, filename)
            df.to_parquet(filepath, index=False)

            total_rows += len(df)
            logger.info(f"[save_sensor_contributions] 💾 Flushed {len(df)} rows to {filepath}")

        self._sensor_contrib_buffer = []  # clear memory
        return total_rows

    # Commented 09/19/2025 AT 1:00 AM
    # def save_sensor_contributions(self, current_time_min):
    #     """
    #     Vectorized version:
    #     For each sensor at each site, estimate methane concentration from each active puff.
    #     Results are buffered in memory as a NumPy structured array (batch insert per site).
    #     """
    #     start = time.perf_counter()
    #
    #     # Predefine dtype ONCE (outside loops)
    #     dtype = [
    #         ("timestep_sec", "f4"),
    #         ("sensor_id", "U20"),  # "site_1_S12" easily fits
    #         ("site", "U20"),
    #         ("puff_id", "U30"),  # shorter
    #         ("comp_key", "U30"),
    #         ("q_kg", "f4"),
    #         ("flux_g_s", "f4"),
    #         ("sensor_x", "f4"),
    #         ("sensor_y", "f4"),
    #         ("sensor_z", "f4"),
    #         ("source_x", "f4"),
    #         ("source_y", "f4"),
    #         ("source_z", "f4"),
    #         ("c_ppb", "f4"),
    #         ("sensor_quadrant", "i1"),
    #         ("wind_sector_alignment", "f4"),
    #         ("distance_m", "f4"),
    #         ("x_rot", "f4"),
    #         ("y_rot", "f4"),
    #         ("dz", "f4"),
    #         ("sigma_y", "f4"),
    #         ("sigma_z", "f4"),
    #         ("wind_speed", "f4"),
    #         ("t_elapsed_hr", "f4"),
    #         ("puff_age_sec", "f4"),
    #         ("puff_start_time_sec", "f4"),
    #         ("wind_direction", "f4"),
    #         ("episode_duration", "f4"),
    #         ("stability_class", "f4"),
    #     ]
    #
    #     for site_name, site_data in self.sitedict.items():
    #         active_puffs = self.active_puffs.get(site_name, [])
    #         if not active_puffs:
    #             continue
    #
    #         # === Puff tensors ===
    #         puff_tensor_dict = {
    #             "x0": torch.tensor([p["x0"] for p in active_puffs], dtype=torch.float32),
    #             "y0": torch.tensor([p["y0"] for p in active_puffs], dtype=torch.float32),
    #             "z0": torch.tensor([p["z0"] for p in active_puffs], dtype=torch.float32),
    #             "t0": torch.tensor([p["t0"] for p in active_puffs], dtype=torch.float32),
    #             "q": torch.tensor([p["q"] for p in active_puffs], dtype=torch.float32),
    #             "wind_speed": torch.tensor(
    #                 [self.emission_metadata[site_name][p["comp_key"]]["wind_speed"] for p in active_puffs],
    #                 dtype=torch.float32,
    #             ),
    #             "wind_direction": torch.tensor(
    #                 [self.emission_metadata[site_name][p["comp_key"]]["wind_direction"] for p in active_puffs],
    #                 dtype=torch.float32,
    #             ),
    #             "stab_idx": torch.tensor(
    #                 [int(p["stab_idx"]) for p in active_puffs],
    #                 dtype=torch.long,
    #             ),
    #         }
    #
    #         logger.critical(
    #             f"[DEBUG_STAB_SAVE] site={site_name}, puff_tensor_dict keys={list(puff_tensor_dict.keys())}"
    #         )
    #
    #         sensors = self.sensor_locations.get(site_name, [])
    #         if not sensors:
    #             continue
    #
    #         sensor_tf = {
    #             "x": torch.tensor([s.x_coord for s in sensors], dtype=torch.float32),
    #             "y": torch.tensor([s.y_coord for s in sensors], dtype=torch.float32),
    #             "z": torch.tensor([s.z_coord for s in sensors], dtype=torch.float32),
    #         }
    #
    #         # === Batched dispersion ===
    #         c_ppb_tensor, meta_dict, valid_mask = gaussian_puff_concentration_torch_point_batch(
    #             puff_tensor_dict, sensor_tf, current_time_min
    #         )
    #
    #         # ✅ Use the globally unique sensor names assigned at deployment
    #         # sensor_ids = [getattr(s, "name", f"{site_name}_S{i + 1}") for i, s in enumerate(sensors)]
    #
    #         # 🔹 Always force IDs to simple S1, S2, ...
    #         sensor_ids = [f"S{i + 1}" for i, _ in enumerate(sensors)]
    #
    #         # Get valid pairs
    #         sensor_indices, puff_indices = np.where(valid_mask.cpu().numpy())
    #         n_pairs = len(sensor_indices)
    #         if n_pairs == 0:
    #             continue
    #
    #         # === Preallocate all rows in one block ===
    #         rows = np.zeros(n_pairs, dtype=dtype)
    #
    #         # Fill vectorized fields
    #         rows["timestep_sec"] = current_time_min + 1
    #         rows["sensor_id"] = np.array([sensor_ids[s] for s in sensor_indices])
    #         rows["site"] = site_name
    #         rows["puff_id"] = np.array([active_puffs[p].get("puff_id", "-1") for p in puff_indices])
    #         rows["comp_key"] = np.array([active_puffs[p].get("comp_key", "") for p in puff_indices])
    #         rows["q_kg"] = np.array([active_puffs[p].get("q_kg", 0.0) for p in puff_indices])
    #
    #         # ... (rest of your method unchanged)
    #         # At the bottom, buffering + flushing remain the same
    #         # ✅ Lookup metadata ONCE per puff
    #         flux_vals, wind_speeds, wind_dirs, pos_x, pos_y, pos_z = [], [], [], [], [], []
    #         for p in puff_indices:
    #             comp_key = active_puffs[p]["comp_key"]
    #             meta = self.emission_metadata[site_name][comp_key]
    #             flux_vals.append(meta["flux_g_s"])
    #             wind_speeds.append(meta["wind_speed"])
    #             wind_dirs.append(meta["wind_direction"])
    #             pos_x.append(meta["pos"][0])
    #             pos_y.append(meta["pos"][1])
    #             pos_z.append(meta["pos"][2])
    #
    #         rows["flux_g_s"] = np.array(flux_vals)
    #         rows["source_x"] = np.array(pos_x)
    #         rows["source_y"] = np.array(pos_y)
    #         rows["source_z"] = np.array(pos_z)
    #
    #         # Sensor positions
    #         rows["sensor_x"] = np.array([sensors[s].x_coord for s in sensor_indices])
    #         rows["sensor_y"] = np.array([sensors[s].y_coord for s in sensor_indices])
    #         rows["sensor_z"] = np.array([sensors[s].z_coord for s in sensor_indices])
    #
    #         # Concentrations and meta
    #         rows["c_ppb"] = c_ppb_tensor[sensor_indices, puff_indices].cpu().numpy()
    #         rows["distance_m"] = meta_dict["distance_3d_m"][sensor_indices, puff_indices].cpu().numpy()
    #         rows["x_rot"] = meta_dict["x_rot"][sensor_indices, puff_indices].cpu().numpy()
    #         rows["y_rot"] = meta_dict["y_rot"][sensor_indices, puff_indices].cpu().numpy()
    #         rows["dz"] = meta_dict["dz"][sensor_indices, puff_indices].cpu().numpy()
    #         rows["sigma_y"] = meta_dict["sigma_y"][sensor_indices, puff_indices].cpu().numpy()
    #         rows["sigma_z"] = meta_dict["sigma_z"][sensor_indices, puff_indices].cpu().numpy()
    #
    #         # Broadcast meta values with shape (1, n_puffs)
    #         rows["wind_speed"] = np.array(wind_speeds)
    #         rows["wind_direction"] = np.array(wind_dirs)
    #         rows["t_elapsed_hr"] = meta_dict["t_elapsed_hr"][0, puff_indices].cpu().numpy()
    #         rows["stability_class"] = meta_dict["stability_class"][0, puff_indices].cpu().numpy()
    #
    #         # Derived values (quadrant, alignment, age, etc.)
    #         dx = rows["sensor_x"] - rows["source_x"]
    #         dy = rows["sensor_y"] - rows["source_y"]
    #         angle_to_sensor = (np.degrees(np.arctan2(dy, dx)) + 360) % 360
    #         alignment = (angle_to_sensor - rows["wind_direction"] + 360) % 360
    #         rows["wind_sector_alignment"] = np.minimum(alignment, 360 - alignment)
    #         rows["sensor_quadrant"] = (
    #                 ((dx >= 0) & (dy >= 0)).astype(int) * 1 +
    #                 ((dx >= 0) & (dy < 0)).astype(int) * 2 +
    #                 ((dx < 0) & (dy < 0)).astype(int) * 3 +
    #                 ((dx < 0) & (dy >= 0)).astype(int) * 4
    #         )
    #
    #         rows["puff_age_sec"] = current_time_min + 1 - np.array([active_puffs[p].get("t0", 0) for p in puff_indices])
    #         rows["puff_start_time_sec"] = np.array([active_puffs[p].get("t0_sec", np.nan) for p in puff_indices])
    #         rows["episode_duration"] = np.array([
    #             self.sensor_episodes.get(site_name, {}).get(sensor_ids[s], {}).get("duration", 0)
    #             for s in sensor_indices
    #         ])
    #
    #         # === Buffer ===
    #         if not hasattr(self, "_sensor_contrib_buffer"):
    #             self._sensor_contrib_buffer = []
    #         self._sensor_contrib_buffer.append(rows)
    #
    #         # === Flush if buffer too big ===
    #         total_rows = sum(len(arr) for arr in self._sensor_contrib_buffer)
    #         if total_rows >= 5000:
    #         # if total_rows >= 50000:
    #             self._flush_sensor_contrib_buffer(current_time_min)
    #
    #     end = time.perf_counter()
    #     if self.verbose_debug:
    #         logger.debug(f"[save_sensor_contributions] ⏱ Vectorized time = {end - start:.4f} seconds")
    #
    # def _flush_sensor_contrib_buffer(self, current_time_min=None, output_dir="PostSimulationDebugAndAnalysis"):
    #     """
    #     Flush the in-memory buffer to disk as Parquet files and clear it.
    #     Writes each chunk separately instead of concatenating all at once.
    #     """
    #
    #     if not hasattr(self, "_sensor_contrib_buffer") or not self._sensor_contrib_buffer:
    #         return 0  # nothing to flush
    #
    #     # Build folder path
    #     flush_dir = os.path.join(output_dir, "sensor_contributions", self.program_name, f"MC_{self.mc_num}")
    #     os.makedirs(flush_dir, exist_ok=True)
    #
    #     if not hasattr(self, "_flush_counter"):
    #         self._flush_counter = 0
    #
    #     total_rows = 0
    #     for i, arr in enumerate(self._sensor_contrib_buffer):
    #         self._flush_counter += 1
    #         df = pd.DataFrame(arr)
    #
    #         if current_time_min is None:
    #             filename = f"sensor_contrib_flush{self._flush_counter}_chunk{i}_FINAL.parquet"
    #         else:
    #             filename = f"sensor_contrib_flush{self._flush_counter}_chunk{i}_t{int(current_time_min)}.parquet"
    #
    #         filepath = os.path.join(flush_dir, filename)
    #         df.to_parquet(filepath, index=False)
    #
    #         total_rows += len(df)
    #         logger.info(f"[save_sensor_contributions] 💾 Flushed {len(df)} rows to {filepath}")
    #
    #     # Clear memory after writing all chunks
    #     self._sensor_contrib_buffer = []
    #
    #     return total_rows

    # # Commented 9/18/2025 AT 9:07 PM
    # # This forces all arrays in the buffer into one giant array, which is what blew up with your Unable to allocate 2.80 MiB error.
    #
    # def _flush_sensor_contrib_buffer(self, current_time_min=None, output_dir="PostSimulationDebugAndAnalysis"):
    #     """
    #     Flush the in-memory buffer to disk as a Parquet file and clear it.
    #
    #     Args:
    #         current_time_min (int | float | None): Timestep for naming the file.
    #             If None, this is the final flush at simulation end.
    #         output_dir (str): Base directory for output files.
    #
    #     Returns:
    #         int: Number of rows flushed
    #     """
    #     if not hasattr(self, "_sensor_contrib_buffer") or not self._sensor_contrib_buffer:
    #         return 0  # nothing to flush
    #
    #     # Concatenate all buffered arrays
    #     df = pd.DataFrame(np.concatenate(self._sensor_contrib_buffer))
    #
    #     # Build folder path
    #     flush_dir = os.path.join(output_dir, "sensor_contributions", self.program_name, f"MC_{self.mc_num}")
    #     os.makedirs(flush_dir, exist_ok=True)
    #
    #     # File name includes flush counter + timestep
    #     if not hasattr(self, "_flush_counter"):
    #         self._flush_counter = 0
    #     self._flush_counter += 1
    #
    #     if current_time_min is None:  # Final flush case
    #         filename = f"sensor_contrib_flush{self._flush_counter}_FINAL.parquet"
    #     else:
    #         filename = f"sensor_contrib_flush{self._flush_counter}_t{int(current_time_min)}.parquet"
    #
    #     filepath = os.path.join(flush_dir, filename)
    #     df.to_parquet(filepath, index=False)
    #
    #     logger.info(f"[save_sensor_contributions] 💾 Flushed {len(df)} rows to {filepath}")
    #
    #     # Clear memory
    #     self._sensor_contrib_buffer = []
    #
    #     return len(df)  # ✅ return number of rows flushed


    def finalize_sensor_contributions(self):
        """
        Flush any remaining buffered sensor contributions at the end of a run.
        """
        n_rows = self._flush_sensor_contrib_buffer(current_time_min=None)
        logger.info(
            f"[PointSensor.finalize_sensor_contributions] 🏁 Final flush completed — wrote {n_rows} rows total."
        )


    def finalize_outputs(self, total_timesteps):
        """
        Ensure all post-simulation outputs are written.
        """
        logger.info("[finalize_outputs] 🚀 Finalizing all outputs")

        # 1. Flush contributions
        self.finalize_sensor_contributions()

        # 2. Save site detection coverage
        self.save_site_detection_summary(total_timesteps)

        # # Debugging
        # print("\n[DEBUG_PRE_EXPORT] Sensor count before export:")
        # for site_name, sensors in self.sensor_locations.items():
        #     print(f"  - Site '{site_name}': {len(sensors)} sensors")
        #     for idx, s in enumerate(sensors):
        #         print(f"    • Sensor {idx + 1}: x={s.x_coord}, y={s.y_coord}, z={s.z_coord}")
        # # Debugging

        # 3. Save equipment/sensor positions
        self.save_equipment_sensor_positions()

        # 4. Export batch debug (puffs, coverage, temporal coverage)
        # self.write_batch_debug_data()  # uncomment when you want to see puff details in csv #Commented 11/15/2025

        # 5. Export time-to-detection summary
        self._export_time_to_detection_summary()

        # 6. Export dispatch frequency analysis
        self.export_dispatch_frequency_analysis()

        # 7. Export wind logs
        self.export_wind_logs(
            # os.path.join("PostSimulationDebugAndAnalysis", "wind_logs", self.program_name, f"MC_{self.mc_num}")
            os.path.join(self.base_output_dir, "wind_logs", self.program_name, f"MC_{self.mc_num}")
        )

        logger.info("[finalize_outputs] ✅ All outputs finalized")

    def detect_emissions(self, current_time, repair=None):
        """
        Main detection routine executed each timestep.
        - Builds puffs from active emissions
        - Tracks puff aging and expiration
        - Computes site-level concentration using sensor-equipment signal matrix
        - Applies detection based on site signal enhancement over background
        - Logs and returns detection results

        Args:
            current_time (float): Current simulation time in native time units
        """

        # ADD THIS AS THE VERY FIRST LINE:
        # logger.critical(f"[BABY_STEP_10] detect_emissions() called at t={current_time}, repair={repair is not None}")

        # ADD THIS NEW DEBUG LINE RIGHT HERE:
        # logger.critical(f"[TIMESTEP_COUNT_DEBUG] t={current_time}, rounded={int(round(current_time))}")

        # # Debugging purposes only!
        # # ADD THIS NEW DEBUG LINE:
        # if current_time >= 297:
        #     logger.critical(f"[LAST_TIMESTEPS_DEBUG] Near end: t={current_time}")
        # # Debugging purposes only!

        logger.info(f"[detect_emissions] Running site-level detection at t={current_time:.2f} {self.time.time_unit}")
        start = time.perf_counter()

        # Initialize all return variables at the start to avoid scope issues
        detected_sites = []
        detected_components = {}
        detected_equipment = {}

        # ========================================================================================
        # STEP 1: Initialize simulation parameters on first timestep
        # ========================================================================================
        if int(current_time) == 0:
            self.site_puff_dt = {}
            # Use the background_min_history we set in __init__ for consistency
            self.site_signal_history = {site_name: deque(maxlen=self.background_min_history) for site_name in
                                        self.sitedict}

            logger.info(
                f"[detect_emissions] Initialized site signal history with maxlen={self.background_min_history} for {self.time.time_resolution} resolution")

        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]

            dmin = self.compute_dmin_per_site(site_obj, site_name)
            wind_array = np.array(self.site_met_data[site_name]["wind_speed"])

            # Research-based criteria from Jia et al. (2023)
            # Criterion 1: CMS resolution constraint
            cms_dt = self.time.delta_t  # Our simulation timestep resolution

            # Criterion 2: Geometric constraint (using 90th percentile instead of max for robustness)
            u_90 = np.percentile(wind_array, 90)
            geometric_dt = dmin / (2 * u_90)
            # logger.critical(
            #     f"[DEBUG_GEOMETRIC] dmin={dmin}, u_90={u_90}, geometric_dt = {dmin}/(2*{u_90}) = {geometric_dt}")

            # Select the more restrictive (smaller) constraint
            # puff_dt = min(cms_dt, geometric_dt)

            puff_dt = min(cms_dt, geometric_dt)

            self.site_puff_dt[site_name] = puff_dt
            logger.info(
                f"[detect_emissions] 🧭 Site={site_name} → dmin={dmin:.2f} m, u_90={u_90:.2f} m/s → puff_dt={puff_dt:.4f} {self.time.time_unit}")

        # ========================================================================================
        # STEP 2: Prepare detection variables and loop initialization
        # ========================================================================================
        rounded_time = int(round(current_time))
        self.active_emission_indices = {site: {} for site in self.sitedict}

        # ========================================================================================
        # STEP 3: Puff generation, aging, and management for each site
        # ========================================================================================
        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]
            t0 = time.perf_counter()
            self._create_puffs_from_emissions(site_name, site_obj, current_time)
            logger.warning(
                f"[puff_debug] At t={current_time}, site={site_name}, #puffs created: {len(self.active_puffs[site_name])}")
            self._expire_old_puffs(site_name, current_time)
            logger.debug(f"[TIMING] Puff lifecycle: {time.perf_counter() - t0:.3f}s")

            df_debug = pd.DataFrame(self.active_puffs[site_name])
            if "expired" not in df_debug.columns:
                df_debug["expired"] = False
            df_debug["status"] = df_debug["expired"].apply(lambda x: "expired" if x else "active")

            # Store puff data in memory instead of writing immediately
            if not hasattr(self, '_puff_snapshots'):
                self._puff_snapshots = []
            self._puff_snapshots.append({
                'timestep': rounded_time,
                'site': site_name,
                'data': df_debug.to_dict('records')
            })

            self.active_puffs[site_name] = [
                puff for puff in self.active_puffs[site_name]
                if not puff.get("expired", False)
            ]

        # ========================================================================================
        # STEP 4: Compute sensor contributions for dispersion modeling
        # ========================================================================================
        # t1 = time.perf_counter()
        self.save_sensor_contributions(current_time)
        # logger.debug(f"[TIMING] Sensor contributions: {time.perf_counter() - t1:.3f}s")

        # ========================================================================================
        # STEP 5: Site-level detection loop - process each site for detection
        # ========================================================================================
        detection_log = []
        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]

            t2 = time.perf_counter()
            sensor_eq_signal = self._compute_sensor_equipment_signal_matrix(site_name, current_time)
            logger.debug(f"[TIMING] Sensor-equipment signal: {time.perf_counter() - t2:.3f}s")

            sensor_totals = {
                sid: sum(vals.values())
                for sid, vals in sensor_eq_signal.items()
            }
            # ADD THIS DEBUG LINE RIGHT HERE (before any if-statements):
            # logger.critical(f"[BABY_STEP_4] t={current_time}, Site={site_name}, sensor_totals={sensor_totals}")

            # logger.critical(f"[SENSOR_CHECK] t={current_time:.1f}, Site={site_name}, sensor_totals={sensor_totals}")

            if not sensor_totals:
                logger.warning(
                    f"[detect_emissions] ⛔ No sensor signals for site '{site_name}' at t={current_time:.2f} — skipping detection")
                background_ppb = 0.0
                continue

            # ========================================================================================
            # STEP 6: Calculate site-level signal and background baseline
            # ========================================================================================
            # Calculate site-level signal (10th percentile of sensor readings)
            # site_signal_ppb = np.percentile(list(sensor_totals.values()), 10)

            # SEPARATE: Max signal for comparison vs Average signal for background building
            site_max_signal = max(sensor_totals.values())  # For signal comparison (sensitive)
            site_avg_signal = np.mean(list(sensor_totals.values()))  # For background (representative)

            # Build background history using AVERAGE values (not max)
            self.site_signal_history[site_name].append(site_avg_signal)

            # Calculate background using time-resolution-aware history requirement
            history_len = len(self.site_signal_history[site_name])
            # background_ppb = np.percentile(self.site_signal_history[site_name],
            #                                10) if history_len >= self.background_min_history else 0.0
            background_ppb = np.mean(
                self.site_signal_history[site_name]) if history_len >= self.background_min_history else 0.0

            # logger.critical(f"[BACKGROUND_DEBUG] Site={site_name}, History_len={history_len}, "
            #                 f"Min_required={self.background_min_history}, Background={background_ppb:.2f}")
            print(f"DEBUG: t={current_time:.0f}, site={site_name}")
            print(f"  sensor_totals={sensor_totals}")
            print(f"  site_max_signal={site_max_signal:.2f}")
            print(f"  site_avg_signal={site_avg_signal:.2f}")
            print(f"  background_ppb={background_ppb:.2f}")
            print(f"  temporal_coverage ={site_max_signal > background_ppb}")

            if self.verbose_debug:
                logger.debug( f"[detect_emissions] Background calculation: time_resolution={self.time.time_resolution}, "
                f"history_len={history_len}, min_required={self.background_min_history}, background_ppb={background_ppb:.2f}")

            # logger.debug(
            #     f"[detect_emissions] Background calculation: time_resolution={self.time.time_resolution}, "
            #     f"history_len={history_len}, min_required={self.background_min_history}, background_ppb={background_ppb:.2f}")

            ##############################################
            # # Skip temporal coverage export if background is not ready
            # if background_ppb == 0.0:
            #     logger.warning(
            #         f"[coverage_check] 🚫 Skipping site-level temporal coverage export at t={rounded_time} — background is 0")
            #     continue  # Skip to next site
            # ✅ ALWAYS call temporal coverage export (even when background = 0)
            # logger.critical(f"[DEBUG_CALLING] About to call _export_site_temporal_coverage for {site_name}")
            # self._export_site_temporal_coverage(site_name, current_time, sensor_totals, background_ppb)
            self._export_site_temporal_coverage(site_name, rounded_time, sensor_totals, background_ppb)
            # logger.critical(f"[DEBUG_CALLING] Finished _export_site_temporal_coverage")

            # Skip DETECTION logic if background is not ready, but continue with coverage tracking
            if background_ppb == 0.0:
                logger.warning(
                    f"[coverage_check] 🚫 Skipping DETECTION at t={rounded_time} — background is 0, but coverage was tracked")
                continue  # Skip to next site
            ################################################

            # ========================================================================================
            # STEP 7: Build temporal coverage data (site and equipment level)
            # ========================================================================================
            # Store site coverage in memory
            # ✅ SITE-LEVEL TEMPORAL COVERAGE (not per-sensor)
            temporal_coverage = site_max_signal > background_ppb

            # ✅ Count how many sensors were above background
            sensor_ids_above_bg = [
                sid for sid, eq_signals in sensor_eq_signal.items()
                if eq_signals.get("_total_methane", 0) > background_ppb
            ]
            num_above_bg = len(sensor_ids_above_bg)

            # Always record coverage data for complete temporal analysis
            self._site_coverage_records.append({
                # "timestep": int(current_time),
                "timestep": int(current_time) + 1,  # Make it 1-based indexing
                "site_name": site_name,
                # "site_signal_ppb": round(site_signal_ppb, 3),
                "site_max_signal_ppb": round(site_max_signal, 3),
                "site_avg_signal_ppb": round(site_avg_signal, 3),
                "background_ppb": round(background_ppb, 3),
                "temporal_coverage": temporal_coverage,  # True when enhanced, False when not
                "sensors_detecting_above_background": num_above_bg,
                "sensors_deployed": self.sensor_count,
                "network_total_sensors": self.simulation_total_sensors
            })

            # Build equipment coverage data (point sensor logic - site level)
            equipment_sensor_coverage = defaultdict(set)
            site_has_elevated_signal = False

            equipment_sensor_coverage = defaultdict(set)

            if site_max_signal > background_ppb:
                for sid, eq_sigs in sensor_eq_signal.items():
                    # Attribute only to equipment that contributed to sensor
                    for equip_name, contrib_ppb in eq_sigs.items():
                        if equip_name != "_total_methane" and contrib_ppb > 0:
                            equipment_sensor_coverage[equip_name].add(sid)
            if self.verbose_debug:
                logger.debug(f"[detect_emissions] Site {site_name}: site_has_elevated_signal={site_has_elevated_signal}, "
                f"equipment_coverage={dict(equipment_sensor_coverage)}"
            )

            # logger.debug(
            #     f"[detect_emissions] Site {site_name}: site_has_elevated_signal={site_has_elevated_signal}, "
            #     f"equipment_coverage={dict(equipment_sensor_coverage)}"
            # )

            coverage_records = []
            for equip_name, sensors_set in equipment_sensor_coverage.items():
                if not isinstance(sensors_set, set):
                    raise TypeError(f"[detect_emissions] ❌ sensors_set for equipment '{equip_name}' is not a set")

                fraction = len(sensors_set) / self.simulation_total_sensors

                coverage_records.append({
                    "timestep": rounded_time,
                    "site_name": site_name,
                    "equipment_name": equip_name,
                    "sensors_above_background": len(sensors_set),
                    "total_sensors": len(self.sensor_locations[site_name]),
                    "simulation_total_sensors": self.simulation_total_sensors,
                    "fraction": round(fraction, 4),
                    "sensor_ids_above_background": ",".join(sorted(sensors_set)),
                    "sensor_ids_total": ",".join(sorted(sensor_eq_signal.keys())),
                })

            # Store coverage data in memory
            if not hasattr(self, '_coverage_records'):
                self._coverage_records = []
            self._coverage_records.extend(coverage_records)

            # ========================================================================================
            # STEP 8: PHASE 2 - Per-Sensor Episode-based Detection
            # ========================================================================================

            # Initialize per-site sensor episode tracking if not exists
            if site_name not in self.sensor_episodes:
                self.sensor_episodes[site_name] = {}

            # Calculate enhancement per sensor and check detection threshold
            detecting_sensors = {}
            for sensor_id, eq_signals in sensor_eq_signal.items():
                total_signal = eq_signals.get("_total_methane", 0.0)
                enhancement = max(0.0, total_signal - background_ppb)

                if enhancement >= self.detection_threshold_ppb:
                    detecting_sensors[sensor_id] = enhancement

            # logger.critical(f"[PHASE2] t={current_time}, Site={site_name}: {len(detecting_sensors)} sensors detecting")

            # Track episodes for detecting sensors
            for sensor_id, enhancement in detecting_sensors.items():
                if sensor_id not in self.sensor_episodes[site_name]:
                    # Start new episode
                    self.sensor_episodes[site_name][sensor_id] = {
                        'start_timestep': current_time,
                        'duration': 1,
                        'max_enhancement': enhancement
                    }
                    logger.info(f"[PHASE2] Started new episode for {sensor_id} at t={current_time}")
                else:
                    # Continue episode
                    episode = self.sensor_episodes[site_name][sensor_id]
                    episode['duration'] += 1
                    episode['max_enhancement'] = max(episode['max_enhancement'], enhancement)
                    # logger.debug(f"[PHASE2] Continued episode for {sensor_id}, duration={episode['duration']}")
                    if self.verbose_debug:
                        logger.debug(f"[PHASE2] Continued episode for {sensor_id}, duration={episode['duration']}")

            # End episodes for sensors no longer detecting
            sensors_to_remove = []
            for sensor_id in self.sensor_episodes[site_name]:
                if sensor_id not in detecting_sensors:
                    # Complete this episode
                    episode = self.sensor_episodes[site_name][sensor_id]
                    self.completed_episodes.append({
                        'site': site_name,
                        'sensor_id': sensor_id,
                        'start_timestep': episode['start_timestep'],
                        'end_timestep': current_time - 1,
                        'duration': episode['duration'],
                        'max_enhancement': episode['max_enhancement'],
                        'triggered_detection': episode['duration'] >= self.episode_threshold_timesteps
                    })
                    sensors_to_remove.append(sensor_id)
                    if self.verbose_debug:
                        logger.debug(f"[PHASE2] Ended episode for {sensor_id}: duration={episode['duration']}")
                    # logger.debug(f"[PHASE2] Ended episode for {sensor_id}: duration={episode['duration']}")

            # Remove ended episodes
            for sensor_id in sensors_to_remove:
                del self.sensor_episodes[site_name][sensor_id]

            # Find persistent sensors
            persistent_sensors = []
            for sensor_id, episode in self.sensor_episodes[site_name].items():
                if episode['duration'] >= self.episode_threshold_timesteps:
                    persistent_sensors.append(sensor_id)

            # Site detection decision: at least 1 persistent sensor
            detected = len(persistent_sensors) >= 1

            # logger.critical(
            #     f"[PHASE2] Final decision: {site_name} detected={detected}, persistent_sensors={persistent_sensors}")

            # ========================================================================================
            # STEP 9: Equipment attribution and repair scheduling (only if site detected)
            # ========================================================================================
            if detected:
                detected_sites.append(site_name)
                # ADD THIS DEBUG LINE HERE:
                # logger.critical(
                #     f"[BABY_STEP_3] t={current_time}, Site={site_name} DETECTED - signal={site_max_signal:.2f}, background={background_ppb:.2f}, enhancement={enhancement:.2f}")

                # ADD THESE 4 LINES HERE:
                total_timesteps = sum(self.sensor_activation_counts.values())
                timesteps_with_coverage = sum(v for k, v in self.sensor_activation_counts.items() if k > 0)
                deployment_fraction = self.deployed_sensors / self.simulation_total_sensors if self.simulation_total_sensors > 0 else 0.0
                temporal_coverage = (
                                                timesteps_with_coverage / total_timesteps) * deployment_fraction if total_timesteps > 0 else 0.0

                # logger.critical(f"[PHASE3] t={current_time}, temporal_coverage={temporal_coverage:.3f}")

                # Filter out already repaired equipment BEFORE attribution
                for sensor_id in list(sensor_eq_signal.keys()):
                    sensor_eq_signal[sensor_id] = {
                        equip: sig for equip, sig in sensor_eq_signal[sensor_id].items()
                        if site_obj.emissions_df.loc[
                            site_obj.emissions_df["equipment_name"] == equip, "repaired"
                        ].eq(False).any()
                    }
                # t3 = time.perf_counter()

                log_rows, detected_comp_keys, equipment_sensor_coverage = self._locate_probable_equipment(
                    site_name=site_name,
                    site_obj=site_obj,
                    rounded_time_min=rounded_time,
                    sensor_eq_signal=sensor_eq_signal,
                    site_signal_ppb=site_max_signal,
                    background_ppb=background_ppb
                )

                # Commented 10/09/2025 AT 7:59 AM
                # log_rows, detected_comp_keys, equipment_sensor_coverage = self._locate_probable_equipment_adaptive(
                #     site_name=site_name,
                #     site_obj=site_obj,
                #     rounded_time_min=rounded_time,
                #     sensor_eq_signal=sensor_eq_signal,
                #     site_signal_ppb=site_max_signal,
                #     background_ppb=background_ppb,
                #     persistent_sensors=persistent_sensors,
                #     temporal_coverage=temporal_coverage
                # )
                # logger.debug(f"[TIMING] Attribution: {time.perf_counter() - t3:.3f}s")

                # Mark attribution history
                for comp_key in detected_comp_keys:
                    # if comp_key not in self.attribution_history:
                    #     self.attribution_history[comp_key] = create_attribution_deque()
                    self.attribution_history[comp_key].append(True)

                site_obj = self.sitedict[site_name]["parameters"]
                for comp_key in site_obj.comp_dict:
                    if comp_key not in detected_comp_keys:
                        self.attribution_history[comp_key].append(False)

                # Track attribution persistence at the equipment level
                for equipment_name in equipment_sensor_coverage:
                    # if equipment_name not in self.equipment_attribution_history:
                    #     self.equipment_attribution_history[equipment_name] = create_equipment_deque()
                    self.equipment_attribution_history[equipment_name].append(True)
                    # ADD THIS DEBUG LINE RIGHT BEFORE IT:
                    # logger.critical(f"[BABY_STEP_2] t={current_time}, Equipment={equipment_name} - DETECTED NOW")

                for equipment_name in equipment_sensor_coverage:
                    if equipment_name not in self.equipment_persistent_timestep:
                        self.equipment_persistent_timestep[equipment_name] = rounded_time
                        # logger.critical(
                        #     f"[NO PERSISTENCE] Equipment '{equipment_name}' recorded for detection at t={rounded_time}")

                all_equipment_names = {
                    comp["equipment_name"]
                    for comp in site_obj.comp_dict.values()
                }

                for equipment_name in all_equipment_names:
                    if equipment_name not in equipment_sensor_coverage:
                        self.equipment_attribution_history[equipment_name].append(False)

                # Filter out already repaired components
                site_em_df = self.sitedict[site_name]["parameters"].emissions_df
                detected_comp_keys = [
                    c for c in detected_comp_keys
                    if site_em_df.loc[site_em_df["comp_key"] == c, "repaired"].eq(False).any()
                ]

                if detected_comp_keys:
                    detected_components[site_name] = detected_comp_keys

                    # LOOK FOR REPAIR CODE HERE - ADD DEBUG:
                    # logger.critical(
                    #     f"[BABY_STEP_7] About to call repair for {detected_comp_keys} - BYPASSING PERSISTENCE!")
                    # ADD THIS SINGLE LINE HERE:
                    # logger.critical(
                    #     f"[BABY_STEP_1] t={current_time}, detected_comp_keys={detected_comp_keys} - NO PERSISTENCE CHECK YET")
                    # logger.info(
                    #     f"[detect_emissions] 🛠️ Site '{site_name}' will undergo attribution and repair evaluation")
                    assert repair is not None, "[FATAL] Repair method is None"
                    assert hasattr(repair, "queue_repair"), "[FATAL] Repair method missing 'queue_repair'"

                detection_log.extend(log_rows)

        # ========================================================================================
        # STEP 10: Export detection logs and results
        # ========================================================================================
        # Export logs if detections occurred
        if detection_log:
            self._export_detection_log(detection_log, current_time)

        self._export_site_detection_summary(detected_sites, current_time)

        # Build detected_equipment from detected_components
        detected_equipment = {
            site: [
                self.sitedict[site]["parameters"].comp_dict[c]["equipment_name"]
                for c in comps
                if c in self.sitedict[site]["parameters"].comp_dict
            ]
            for site, comps in detected_components.items()
        }

        # ========================================================================================
        # STEP 11: Finalize outputs at simulation end
        # ========================================================================================
        final_timestep = self.time.n_timesteps - 1 if hasattr(self, 'time') else 299
        if current_time >= final_timestep:
            # One-stop export for all outputs (ensures 9 folders)
            self.finalize_outputs(total_timesteps=self.time.n_timesteps)

            end = time.perf_counter()
            logger.info(f"[detect_emissions] ⏱ Total time = {end - start:.4f} seconds")

        logger.info(f"[DEBUG] Final persistent equipment list: {self.equipment_persistent_timestep}")

        # At the end of detect_emissions(), before return:
        equipment_persistence = {}
        for equipment_name, history in self.equipment_attribution_history.items():
            required_timesteps = int(self.persistence_window_seconds / self.time.delta_t)
            equipment_persistence[equipment_name] = {
                "persistent": history.count(True) >= required_timesteps,
                "history_count": history.count(True),
                "required": required_timesteps
            }

        # This Debugging Is Important!
        logger.info(
            f"[DETECTION SUMMARY] Threshold: {self.detection_threshold_ppb} ppb, Sites detected: {len(detected_sites)}")
        if len(detected_sites) == 0:
            logger.warning("🚨 [DETECTION SUMMARY] NO DETECTIONS - This is expected with very high sensor thresholds")
        # This Debugging Is Important!

        return {
            "detected_sites": detected_sites,
            "detected_components": detected_components,
            "detected_equipment": detected_equipment,
            "equipment_persistence": equipment_persistence
        }

    def detect(self, time, gas_field=None, emissions=None, site_met_data=None, current_time_step=None, repair=None):

        """
        Args:
            time: Time object or current time step value
            gas_field: Gas field object
            emissions: Emissions data
            site_met_data: Site meteorological data
            current_time_step: Current time step in the simulation

        Returns:
            dict: Dictionary of detection results
        """
        logger.warning(f"[🧪 PointSensor.detect] 🚨 This is the REAL detect() at runtime")

        print(f"[DEBUG] PointSensor.detect called at {current_time_step}")
        print(f"[🧪 DEBUG ENTRY] PointSensor.detect called with time={time}, current_time_step={current_time_step}")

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
                f"[PointSensor.detect] site_met_data passed in has keys: {list(site_met_data.keys()) if isinstance(site_met_data, dict) else 'Not a dict'}"
            )
            self.site_met_data = site_met_data
            logger.info(
                f"[PointSensor.detect] self.site_met_data keys after assignment: {list(self.site_met_data.keys()) if isinstance(self.site_met_data, dict) else 'Not a dict'}"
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
            logger.info(f"[detect] 🔧 Stored repair object in PointSensor: ID={id(repair)}")
            print(f"[🧪 DEBUG] Stored repair object with ID {id(repair)}")

        # Run detection
        print(f"[🧪 DEBUG] Calling detect_emissions at time step {current_time_step}")
        logger.info(f"[detect] Calling detect_emissions at time step {current_time_step}")

        return self.detect_emissions(current_time_step, repair=repair)

        # return self.detect_emissions(current_time_step)

    def action(self, results=None, time=None, current_time_step=None, emit_inds=None, site_met_data=None):
        """
        Take action based on detection results (dispatch repairs).
        Required for framework compatibility.
        """
        logger = logging.getLogger(__name__)
        print(f"[PRINT:DEBUG] PointSensor.action CALLED at timestep={current_time_step}", flush=True)

        if hasattr(self, 'site_met_data') and isinstance(site_met_data, dict):
            self.site_met_data = site_met_data

        if current_time_step is None and time is not None and hasattr(time, 'current_time'):
            current_time_step = time.current_time

        logger.info(f"[PointSensor.action] Action called at time step {current_time_step}")
        logger.info(f"[PointSensor.action] Results provided: {results is not None}")

        has_dispatch = hasattr(self, 'dispatch_object') and self.dispatch_object is not None
        if has_dispatch:
            logger.info(f"[PointSensor.action] Dispatch object type: {type(self.dispatch_object)}")

        if results is None:
            logger.info(f"[PointSensor.action] No results provided, performing detection")
            results = self.detect(
                time=time,
                gas_field=self.gas_field,
                site_met_data=site_met_data,
                current_time_step=current_time_step
            )

        emit_inds = emit_inds or []
        if results:
            for comp_list in results.get('detected_components', {}).values():
                emit_inds.extend(comp_list)

        # ADD THIS DEBUG LINE:
        print(
            f"[DEBUG:EMIT_INDS] t={current_time_step}, Total emit_inds collected: {len(emit_inds)}, emit_inds={emit_inds}",
            flush=True)

        # Wind logging
        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]
            met_data = getattr(site_obj, 'site_met_data', {})

            wind_speed_data = met_data.get("wind_speed", [])
            wind_dir_data = met_data.get("wind_direction", [])
            idx = int(current_time_step) % len(wind_speed_data) if len(wind_speed_data) > 0 else int(current_time_step)

            wind_speed = wind_speed_data[idx] if len(wind_speed_data) > 0 else 0.0
            wind_dir = wind_dir_data[idx] if len(wind_dir_data) > 0 else 0.0

            if not hasattr(self, "wind_logs"):
                self.wind_logs = {}
            if site_name not in self.wind_logs:
                self.wind_logs[site_name] = []

            self.wind_logs[site_name].append({
                "timestep_sec": idx,
                "wind_speed_mps": wind_speed,
                "wind_direction_deg": wind_dir
            })

        ######################################################################
        # EQUIPMENT-LEVEL DISPATCHING LOGIC
        ######################################################################
        # ADD THIS DEBUG LINE:
        print(
            f"[DEBUG:DISPATCH_START] t={current_time_step}, emit_inds={emit_inds}, has_dispatch={self.dispatch_object is not None}",
            flush=True)

        if emit_inds and self.dispatch_object is not None:
            print(f"[DEBUG:DISPATCH_START] Processing {len(emit_inds)} components for dispatch", flush=True)
            equipment_components = defaultdict(list)

            # STEP 1: Group detected components by equipment
            for comp_key in emit_inds:
                print(f"[DEBUG:DISPATCH_GROUP] Processing comp_key={comp_key}", flush=True)
                for site_name, site_data in self.sitedict.items():
                    site_obj = site_data["parameters"]
                    site_df = site_obj.emissions_df
                    match = site_df[site_df["comp_key"] == comp_key]

                    if not match.empty:
                        row = match.iloc[0]
                        equipment_name = row["equipment_name"]
                        print(f"[DEBUG:DISPATCH_GROUP] Found {comp_key} belongs to equipment={equipment_name}",
                              flush=True)

                        equipment_components[equipment_name].append({
                            'comp_key': comp_key,
                            'site_name': site_name,
                            'emission_idx': match.index[0],
                            'row': row
                        })
                        break

            print(f"[DEBUG:DISPATCH_GROUP] Grouped into {len(equipment_components)} equipment", flush=True)

            # STEP 2: Check persistence at equipment level
            for equipment_name, components in equipment_components.items():
                print(f"[DEBUG:EQUIP_LOOP] Processing equipment={equipment_name} at t={current_time_step}", flush=True)

                equip_history = self.equipment_attribution_history.get(equipment_name, deque())
                persistence_window_seconds = self.persistence_window_seconds
                dt_seconds = self.time.delta_t
                required_timesteps = max(1, int(persistence_window_seconds / dt_seconds))
                is_persistent = equip_history.count(True) >= required_timesteps

                print(
                    f"[DEBUG:EQUIP_LOOP] Equipment={equipment_name}, history_count={equip_history.count(True)}, required={required_timesteps}, is_persistent={is_persistent}",
                    flush=True)

                if is_persistent and equipment_name not in self.equipment_persistent_timestep:
                    self.equipment_persistent_timestep[equipment_name] = current_time_step
                    print(f"[DEBUG:EQUIP_LOOP] First persistence for {equipment_name} at t={current_time_step}",
                          flush=True)

                if is_persistent:
                    print(f"[DEBUG:EQUIP_LOOP] {equipment_name} IS PERSISTENT - proceeding to repair", flush=True)
                    print(
                        f"[PRINT:PointSensor.action] 🚀 Equipment={equipment_name} crossed persistence at t={current_time_step}")

                    try:
                        repaired_count = self.dispatch_object.repair_equipment(
                            site_key=components[0]['site_name'],  # all share same site
                            equipment_name=equipment_name,
                            current_time=current_time_step
                        )

                        # Debug block to check what actually happened
                        print(
                            f"[DEBUG:BATCH] Equipment={equipment_name} at t={current_time_step}, repaired_count={repaired_count}",
                            flush=True)

                        # Check what emissions are actually scheduled
                        site_df = self.sitedict[components[0]['site_name']]["parameters"].emissions_df
                        equipment_emissions = site_df[
                            (site_df["equipment_name"] == equipment_name) &
                            (site_df["repaired"] == True)
                            ]
                        print(
                            f"[DEBUG:BATCH] Total repaired emissions for {equipment_name}: {len(equipment_emissions)}",
                            flush=True)
                        for idx, row in equipment_emissions.iterrows():
                            print(f"[DEBUG:BATCH]   {row['comp_key']}: end_time={row['end_time']}", flush=True)

                        # Also check active unrepaired
                        active_unrepaired = site_df[
                            (site_df["equipment_name"] == equipment_name) &
                            (site_df["repaired"] == False) &
                            (site_df["start_time"] <= current_time_step) &
                            (site_df["end_time"] > current_time_step)
                            ]
                        print(f"[DEBUG:BATCH] Active unrepaired for {equipment_name}: {len(active_unrepaired)}",
                              flush=True)

                        logger.critical(
                            f"[EQUIPMENT_DISPATCH] ✅ Equipment '{equipment_name}' — scheduled {repaired_count} repairs (WHOLE equipment repaired together)"
                        )
                        print(
                            f"[PRINT:PointSensor.action] ✅ Equipment={equipment_name} scheduled {repaired_count} repairs at t={current_time_step}")

                        # Log all repairs for this equipment
                        for comp_info in self.find_all_active_components_for_equipment(equipment_name,
                                                                                       current_time_step):
                            self.repair_dispatches.append({
                                'timestep': current_time_step,
                                'site': comp_info['site_name'],
                                'equipment': equipment_name,
                                'comp_key': comp_info['comp_key'],
                                'emission_idx': comp_info['emission_idx'],
                                'repair_successful': True
                            })
                            print(
                                f"[PRINT:PointSensor.action] Logged repair for comp_key={comp_info['comp_key']}, equipment={equipment_name}")

                    except Exception as e:
                        logger.error(
                            f"[EQUIPMENT_DISPATCH] ❌ Error scheduling repair for equipment '{equipment_name}': {e}")
                        print(f"[PRINT:PointSensor.action] ERROR scheduling repair for equipment={equipment_name}: {e}")
                else:
                    print(f"[DEBUG:EQUIP_LOOP] {equipment_name} NOT persistent yet - skipping repair", flush=True)
        else:
            print(
                f"[DEBUG:DISPATCH_START] Skipping dispatch: emit_inds empty={not emit_inds}, dispatch_object None={self.dispatch_object is None}",
                flush=True)

        logger.info(f"[PointSensor.action] ✅ Equipment-level dispatch completed at time step {current_time_step}")

        # Final repair confirmation log
        for site_name, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]
            site_df = site_obj.emissions_df

            new_repairs = site_df[
                (site_df['end_time'] == current_time_step) &
                (site_df['repaired'] == True)
                ]
            if not new_repairs.empty:
                logger.critical(
                    f"[DEBUG_ACTUAL_REPAIRS] t={current_time_step}: Found {len(new_repairs)} actual repairs in site {site_name}")
                for _, repair_row in new_repairs.iterrows():
                    logger.critical(
                        f"[DEBUG_ACTUAL_REPAIRS] → {repair_row['comp_key']}: start={repair_row['start_time']}, repair={repair_row['end_time']}")

        return {}


    def _export_time_to_detection_summary(self):
        logger.info("[DEBUG] 🔍 Entered _export_time_to_detection_summary()")

        # logger.critical(f"[DEBUG_EXPORT] Exporting CSV with program_name='{self.program_name}', mc_num={self.mc_num}'")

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
                    # True detection = persistence satisfied
                    detection_time = int(persistent_time)
                    time_to_detect = detection_time - first_start_time

                    persistence_window_seconds = self.persistence_window_seconds
                    attribution_window = list(
                        range(detection_time - persistence_window_seconds + 1, detection_time + 1)
                    )

                    records.append({
                        "site": site_name,
                        "equipment": equipment,
                        "first_contributing_component": first_comp_key,
                        "component_start_time": int(first_start_time),
                        # ✅ Rename for clarity
                        "detection_time_persistence": detection_time,
                        "time_to_detection_seconds": int(time_to_detect),
                        "attribution_window": attribution_window,
                        "attribution_count": len(attribution_window),
                        "persistence_window_seconds": persistence_window_seconds
                    })


        logger.info(f"[DEBUG] Records found for export: {len(records)}")

        # Export
        if records:
            df = pd.DataFrame(records)
            output_dir = os.path.join(
                self.base_output_dir,
                "time_to_detection_summary",
            # output_dir = os.path.join(
            #     "PostSimulationDebugAndAnalysis",
            #     "time_to_detection_summary",

                self.program_name,
                f"MC_{self.mc_num}"
            )
            os.makedirs(output_dir, exist_ok=True)
            # df.to_csv(os.path.join(output_dir, "time_to_detection.csv"), index=False)
            # logger.info(f"[EXPORT] Exported time to detection for {len(df)} equipment detections.")

            if self.write_outputs:
                df.to_csv(os.path.join(output_dir, "time_to_detection.csv"), index=False)
                logger.info(f"[EXPORT] Exported time to detection for {len(df)} equipment detections.")
            else:
                logger.info("[EXPORT] ⏩ Skipped writing time_to_detection.csv (write_outputs=False)")

    def export_wind_logs(self, output_dir):
        """
        [export_wind_logs] Save wind speed and direction logs per site to CSV.
        """

        if not hasattr(self, "wind_logs"):
            logger.warning("[export_wind_logs] ⚠️ No wind logs found.")
            return

        os.makedirs(output_dir, exist_ok=True)

        for site_name, log_entries in self.wind_logs.items():
            df = pd.DataFrame(log_entries)
            filename = f"wind_log_{site_name}.csv"
            filepath = os.path.join(output_dir, filename)

            # df.to_csv(filepath, index=False)
            # logger.info(f"[export_wind_logs] 💨 Saved wind log for {site_name} → {filepath}")
            if self.write_outputs:
                df.to_csv(filepath, index=False)
                logger.info(f"[export_wind_logs] 💨 Saved wind log for {site_name} → {filepath}")
            else:
                logger.info(f"[export_wind_logs] ⏩ Skipped writing wind log for {site_name} (write_outputs=False)")

    def write_batch_debug_data(self):
        """[write_batch_debug_data] Write all collected debug data efficiently at simulation end."""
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
                # ✅ CORRECTED
                output_dir = os.path.join(self.base_output_dir, "debug_puffs", self.program_name, f"MC_{self.mc_num}")
                os.makedirs(output_dir, exist_ok=True)

                if self.write_outputs:
                    puff_df.to_csv(os.path.join(output_dir, f"all_puffs_MC{self.mc_num}.csv"), index=False)
                    logger.info(f"[write_batch_debug_data] Saved {len(puff_df)} puff records to CSV")
                else:
                    logger.info(f"[write_batch_debug_data] ⏩ Skipped puff records (write_outputs=False)")

        # Write coverage records as single file
        if hasattr(self, '_coverage_records') and self._coverage_records:
            coverage_df = pd.DataFrame(self._coverage_records)
            # ✅ CORRECTED - Replace this line:
            output_dir = os.path.join(self.base_output_dir, "equipment_coverage_summary", self.program_name,
                                      f"MC_{self.mc_num}")
            os.makedirs(output_dir, exist_ok=True)

            if self.write_outputs:
                coverage_df.to_csv(os.path.join(output_dir, f"equipment_coverage_MC_{self.mc_num}.csv"), index=False)
                logger.info(f"[write_batch_debug_data] Saved {len(coverage_df)} coverage records to CSV")
            else:
                logger.info(f"[write_batch_debug_data] ⏩ Skipped equipment coverage (write_outputs=False)")

        # Write site coverage as single file
        if hasattr(self, '_site_coverage_records') and self._site_coverage_records:
            site_df = pd.DataFrame(self._site_coverage_records)
            # ✅ CORRECTED - Replace this line:
            output_dir = os.path.join(self.base_output_dir, "site_temporal_coverage", self.program_name,
                                      f"MC_{self.mc_num}")
            os.makedirs(output_dir, exist_ok=True)

            if self.write_outputs:
                site_df.to_csv(os.path.join(output_dir, f"site_coverage_MC_{self.mc_num}.csv"), index=False)
                logger.info(f"[write_batch_debug_data] Saved {len(site_df)} site coverage records to CSV")
            else:
                logger.info(f"[write_batch_debug_data] ⏩ Skipped site coverage (write_outputs=False)")

            # ✅ Write sensor activation summary for temporal coverage analysis
            if hasattr(self, "sensor_activation_counts"):
                logger.critical(
                    f"[TIMESTEP_RANGE_DEBUG] sensor_activation_counts keys: {sorted(self.sensor_activation_counts.keys())}")
                logger.critical(f"[TIMESTEP_RANGE_DEBUG] total count: {sum(self.sensor_activation_counts.values())}")

                # ✅ CORRECTED - Replace this line:
                output_dir = os.path.join(self.base_output_dir, "temporal_coverage_summary", self.program_name,
                                          f"MC_{self.mc_num}")
                os.makedirs(output_dir, exist_ok=True)

                total_timesteps = sum(self.sensor_activation_counts.values())
                timesteps_with_1_or_more = sum(v for k, v in self.sensor_activation_counts.items() if k > 0)
                deployment_fraction = (
                    self.deployed_sensors / self.simulation_total_sensors
                    if self.simulation_total_sensors > 0 else 0.0
                )
                temporal_coverage = (
                    (timesteps_with_1_or_more / total_timesteps) * deployment_fraction
                    if total_timesteps > 0 else 0.0
                )

                # Create a summary table
                rows = [{"sensors_above_background": k, "timestep_count": v}
                        for k, v in sorted(self.sensor_activation_counts.items())]
                rows.append({"sensors_above_background": "TOTAL_TIMESTEPS", "timestep_count": total_timesteps})
                rows.append({"sensors_above_background": "DEPLOYED_SENSORS", "timestep_count": self.deployed_sensors})
                rows.append(
                    {"sensors_above_background": "SIM_TOTAL_SENSORS", "timestep_count": self.simulation_total_sensors})
                rows.append({"sensors_above_background": "TEMPORAL_COVERAGE_PCT",
                             "timestep_count": round(temporal_coverage * 100, 3)})

                if self.write_outputs:
                    df_summary = pd.DataFrame(rows)
                    df_summary.to_csv(os.path.join(output_dir, "sensor_activation_counts.csv"), index=False)

                    coverage_summary = {
                        "mc_run": self.mc_num,
                        "program_name": self.program_name,
                        "total_timesteps": total_timesteps,
                        "timesteps_with_sensor_coverage": timesteps_with_1_or_more,
                        "deployed_sensors": self.deployed_sensors,
                        "simulation_total_sensors": self.simulation_total_sensors,
                        "deployment_fraction_pct": round(deployment_fraction * 100, 2),
                        "temporal_coverage_pct": round(temporal_coverage * 100, 3)
                    }
                    df_cov = pd.DataFrame([coverage_summary])
                    df_cov.to_csv(os.path.join(output_dir, "temporal_coverage_summary.csv"), index=False)

                    logger.info("[write_batch_debug_data] ✅ Wrote temporal_coverage_summary.csv")
                    logger.info(
                        f"[write_batch_debug_data] ✅ Wrote sensor_activation_counts.csv with temporal coverage = {temporal_coverage:.4f}")
                else:
                    logger.info("[write_batch_debug_data] ⏩ Skipped temporal coverage summaries (write_outputs=False)")

    # Commented 11/13/2025 AT 7:00PM
    # def write_batch_debug_data(self):
    #     """[write_batch_debug_data] Write all collected debug data efficiently at simulation end."""
    #     logger.info(f"[write_batch_debug_data] Writing batch debug data for MC {self.mc_num}")
    #
    #     # Write puff snapshots as single compressed file
    #     if hasattr(self, '_puff_snapshots') and self._puff_snapshots:
    #         puff_records = []
    #         for record in self._puff_snapshots:
    #             for puff in record['data']:
    #                 puff_record = {**puff, 'timestep': record['timestep'], 'site': record['site']}
    #                 puff_records.append(puff_record)
    #
    #         if puff_records:
    #             puff_df = pd.DataFrame(puff_records)
    #             # output_dir = f"PostSimulationDebugAndAnalysis/debug_puffs/{self.program_name}/MC_{self.mc_num}"
    #             output_dir = os.path.join(self.base_output_dir, "debug_puffs", self.program_name, f"MC_{self.mc_num}")
    #             os.makedirs(output_dir, exist_ok=True)
    #
    #             if self.write_outputs:
    #                 puff_df.to_csv(f"{output_dir}/all_puffs_MC{self.mc_num}.csv", index=False)
    #                 logger.info(f"[write_batch_debug_data] Saved {len(puff_df)} puff records to CSV")
    #             else:
    #                 logger.info(f"[write_batch_debug_data] ⏩ Skipped puff records (write_outputs=False)")
    #
    #     # Write coverage records as single file
    #     if hasattr(self, '_coverage_records') and self._coverage_records:
    #         coverage_df = pd.DataFrame(self._coverage_records)
    #         output_dir = f"PostSimulationDebugAndAnalysis/equipment_coverage_summary/{self.program_name}/MC_{self.mc_num}"
    #
    #         os.makedirs(output_dir, exist_ok=True)
    #
    #         if self.write_outputs:
    #             coverage_df.to_csv(f"{output_dir}/equipment_coverage_MC_{self.mc_num}.csv", index=False)
    #             logger.info(f"[write_batch_debug_data] Saved {len(coverage_df)} coverage records to CSV")
    #         else:
    #             logger.info(f"[write_batch_debug_data] ⏩ Skipped equipment coverage (write_outputs=False)")
    #
    #     # Write site coverage as single file
    #     if hasattr(self, '_site_coverage_records') and self._site_coverage_records:
    #         site_df = pd.DataFrame(self._site_coverage_records)
    #         output_dir = f"PostSimulationDebugAndAnalysis/site_temporal_coverage/{self.program_name}/MC_{self.mc_num}"
    #         os.makedirs(output_dir, exist_ok=True)
    #
    #         if self.write_outputs:
    #             site_df.to_csv(f"{output_dir}/site_coverage_MC_{self.mc_num}.csv", index=False)
    #             logger.info(f"[write_batch_debug_data] Saved {len(site_df)} site coverage records to CSV")
    #         else:
    #             logger.info(f"[write_batch_debug_data] ⏩ Skipped site coverage (write_outputs=False)")
    #
    #         # ✅ Write sensor activation summary for temporal coverage analysis
    #         if hasattr(self, "sensor_activation_counts"):
    #             logger.critical(
    #                 f"[TIMESTEP_RANGE_DEBUG] sensor_activation_counts keys: {sorted(self.sensor_activation_counts.keys())}")
    #             logger.critical(f"[TIMESTEP_RANGE_DEBUG] total count: {sum(self.sensor_activation_counts.values())}")
    #
    #             output_dir = f"PostSimulationDebugAndAnalysis/temporal_coverage_summary/{self.program_name}/MC_{self.mc_num}"
    #             os.makedirs(output_dir, exist_ok=True)
    #
    #             total_timesteps = sum(self.sensor_activation_counts.values())
    #             timesteps_with_1_or_more = sum(v for k, v in self.sensor_activation_counts.items() if k > 0)
    #             deployment_fraction = (
    #                 self.deployed_sensors / self.simulation_total_sensors
    #                 if self.simulation_total_sensors > 0 else 0.0
    #             )
    #             temporal_coverage = (
    #                 (timesteps_with_1_or_more / total_timesteps) * deployment_fraction
    #                 if total_timesteps > 0 else 0.0
    #             )
    #
    #             # Create a summary table
    #             rows = [{"sensors_above_background": k, "timestep_count": v}
    #                     for k, v in sorted(self.sensor_activation_counts.items())]
    #             rows.append({"sensors_above_background": "TOTAL_TIMESTEPS", "timestep_count": total_timesteps})
    #             rows.append({"sensors_above_background": "DEPLOYED_SENSORS", "timestep_count": self.deployed_sensors})
    #             rows.append(
    #                 {"sensors_above_background": "SIM_TOTAL_SENSORS", "timestep_count": self.simulation_total_sensors})
    #             rows.append({"sensors_above_background": "TEMPORAL_COVERAGE_PCT",
    #                          "timestep_count": round(temporal_coverage * 100, 3)})
    #
    #             if self.write_outputs:
    #                 df_summary = pd.DataFrame(rows)
    #                 df_summary.to_csv(os.path.join(output_dir, "sensor_activation_counts.csv"), index=False)
    #
    #                 coverage_summary = {
    #                     "mc_run": self.mc_num,
    #                     "program_name": self.program_name,
    #                     "total_timesteps": total_timesteps,
    #                     "timesteps_with_sensor_coverage": timesteps_with_1_or_more,
    #                     "deployed_sensors": self.deployed_sensors,
    #                     "simulation_total_sensors": self.simulation_total_sensors,
    #                     "deployment_fraction_pct": round(deployment_fraction * 100, 2),
    #                     "temporal_coverage_pct": round(temporal_coverage * 100, 3)
    #                 }
    #                 df_cov = pd.DataFrame([coverage_summary])
    #                 df_cov.to_csv(os.path.join(output_dir, "temporal_coverage_summary.csv"), index=False)
    #
    #                 logger.info("[write_batch_debug_data] ✅ Wrote temporal_coverage_summary.csv")
    #                 logger.info(
    #                     f"[write_batch_debug_data] ✅ Wrote sensor_activation_counts.csv with temporal coverage = {temporal_coverage:.4f}")
    #             else:
    #                 logger.info("[write_batch_debug_data] ⏩ Skipped temporal coverage summaries (write_outputs=False)")

    # Commented 09/19/2025
    # def write_batch_debug_data(self):
    #     """[write_batch_debug_data] Write all collected debug data efficiently at simulation end."""
    #     logger.info(f"[write_batch_debug_data] Writing batch debug data for MC {self.mc_num}")
    #
    #     # Write puff snapshots as single compressed file
    #     if hasattr(self, '_puff_snapshots') and self._puff_snapshots:
    #         puff_records = []
    #         for record in self._puff_snapshots:
    #             for puff in record['data']:
    #                 puff_record = {**puff, 'timestep': record['timestep'], 'site': record['site']}
    #                 puff_records.append(puff_record)
    #
    #         if puff_records:
    #             puff_df = pd.DataFrame(puff_records)
    #             output_dir = f"PostSimulationDebugAndAnalysis/debug_puffs/{self.program_name}/MC_{self.mc_num}"
    #             os.makedirs(output_dir, exist_ok=True)
    #
    #             # # Use CSV for now (can switch to parquet later if needed)
    #             # puff_df.to_csv(f"{output_dir}/all_puffs_MC{self.mc_num}.csv", index=False)
    #             # logger.info(f"[write_batch_debug_data] Saved {len(puff_df)} puff records to CSV")
    #
    #             if self.write_outputs:
    #                 puff_df.to_csv(f"{output_dir}/all_puffs_MC{self.mc_num}.csv", index=False)
    #                 logger.info(f"[write_batch_debug_data] Saved {len(puff_df)} puff records to CSV")
    #             else:
    #                 logger.info(f"[write_batch_debug_data] ⏩ Skipped puff records (write_outputs=False)")
    #
    #     # Write coverage records as single file
    #     if hasattr(self, '_coverage_records') and self._coverage_records:
    #         coverage_df = pd.DataFrame(self._coverage_records)
    #         output_dir = f"PostSimulationDebugAndAnalysis/equipment_coverage_summary/{self.program_name}/MC_{self.mc_num}"
    #         os.makedirs(output_dir, exist_ok=True)
    #
    #         # coverage_df.to_csv(f"{output_dir}/equipment_coverage_MC{self.mc_num}.csv", index=False)
    #         coverage_df.to_csv(f"{output_dir}/equipment_coverage_MC_{self.mc_num}.csv", index=False)
    #         logger.info(f"[write_batch_debug_data] Saved {len(coverage_df)} coverage records to CSV")
    #
    #     # Write site coverage as single file
    #     if hasattr(self, '_site_coverage_records') and self._site_coverage_records:
    #         site_df = pd.DataFrame(self._site_coverage_records)
    #         output_dir = f"PostSimulationDebugAndAnalysis/site_temporal_coverage/{self.program_name}/MC_{self.mc_num}"
    #         os.makedirs(output_dir, exist_ok=True)
    #
    #         # site_df.to_csv(f"{output_dir}/site_coverage_MC{self.mc_num}.csv", index=False)
    #         site_df.to_csv(f"{output_dir}/site_coverage_MC_{self.mc_num}.csv", index=False)
    #
    #         logger.info(f"[write_batch_debug_data] Saved {len(site_df)} site coverage records to CSV")
    #
    #         # Added
    #         # ✅ Write sensor activation summary for temporal coverage analysis
    #         if hasattr(self, "sensor_activation_counts"):
    #             # ADD THESE TWO DEBUG LINES RIGHT HERE:
    #             logger.critical(
    #                 f"[TIMESTEP_RANGE_DEBUG] sensor_activation_counts keys: {sorted(self.sensor_activation_counts.keys())}")
    #             logger.critical(f"[TIMESTEP_RANGE_DEBUG] total count: {sum(self.sensor_activation_counts.values())}")
    #             from collections import OrderedDict
    #
    #             output_dir = f"PostSimulationDebugAndAnalysis/temporal_coverage_summary/{self.program_name}/MC_{self.mc_num}"
    #             os.makedirs(output_dir, exist_ok=True)
    #
    #             total_timesteps = sum(self.sensor_activation_counts.values())
    #             timesteps_with_1_or_more = sum(v for k, v in self.sensor_activation_counts.items() if k > 0)
    #             deployment_fraction = self.deployed_sensors / self.simulation_total_sensors if self.simulation_total_sensors > 0 else 0.0
    #             temporal_coverage = (
    #                                             timesteps_with_1_or_more / total_timesteps) * deployment_fraction if total_timesteps > 0 else 0.0
    #
    #             # Create a summary table
    #             rows = [{"sensors_above_background": k, "timestep_count": v}
    #                     for k, v in sorted(self.sensor_activation_counts.items())]
    #
    #             # Add total and summary info
    #             rows.append({"sensors_above_background": "TOTAL_TIMESTEPS", "timestep_count": total_timesteps})
    #             rows.append({"sensors_above_background": "DEPLOYED_SENSORS", "timestep_count": self.deployed_sensors})
    #             rows.append(
    #                 {"sensors_above_background": "SIM_TOTAL_SENSORS", "timestep_count": self.simulation_total_sensors})
    #             # rows.append(
    #             #     {"sensors_above_background": "TEMPORAL_COVERAGE", "timestep_count": round(temporal_coverage, 5)})
    #
    #             rows.append({"sensors_above_background": "TEMPORAL_COVERAGE_PCT",
    #                          "timestep_count": round(temporal_coverage * 100, 3)})
    #
    #             df_summary = pd.DataFrame(rows)
    #             df_summary.to_csv(os.path.join(output_dir, "sensor_activation_counts.csv"), index=False)
    #
    #             # ✅ Also write the final one-row summary to its own CSV
    #             coverage_summary = {
    #                 "mc_run": self.mc_num,
    #                 "program_name": self.program_name,
    #                 "total_timesteps": total_timesteps,
    #                 "timesteps_with_sensor_coverage": timesteps_with_1_or_more,
    #                 "deployed_sensors": self.deployed_sensors,
    #                 "simulation_total_sensors": self.simulation_total_sensors,
    #                 # "deployment_fraction": round(deployment_fraction, 5),
    #                 # "temporal_coverage": round(temporal_coverage, 5)
    #                 "deployment_fraction_pct": round(deployment_fraction * 100, 2),
    #                 "temporal_coverage_pct": round(temporal_coverage * 100, 3)
    #             }
    #
    #             df_cov = pd.DataFrame([coverage_summary])
    #             df_cov.to_csv(os.path.join(output_dir, "temporal_coverage_summary.csv"), index=False)
    #
    #             logger.info("[write_batch_debug_data] ✅ Wrote temporal_coverage_summary.csv")
    #
    #             logger.info(
    #                 f"[write_batch_debug_data] ✅ Wrote sensor_activation_counts.csv with temporal coverage = {temporal_coverage:.4f}")
    #
    #         # Added

    def clear_debug_data(self):
        """[clear_debug_data] Clear collected debug data to free memory."""
        for attr in ['_puff_snapshots', '_coverage_records', '_site_coverage_records']:
            if hasattr(self, attr):
                delattr(self, attr)
        logger.info(f"[clear_debug_data] Cleared debug data for MC {self.mc_num}")

    def export_dispatch_frequency_analysis(self):
        """
        Analyze and export dispatch frequency metrics at simulation end.
        Calculates detection-to-dispatch rates and detection-to-repair conversion rates.
        """
        logger.info("[export_dispatch_frequency_analysis] 🔍 Computing dispatch frequency metrics")

        # Close any remaining episodes
        final_time = max([ts['timestep'] for ts in self.detection_timesteps], default=0)
        for site_name, episode in self.current_episodes.items():
            episode['end_timestep'] = final_time
            episode['duration'] = episode['end_timestep'] - episode['start_timestep'] + 1
            self.detection_episodes.append(episode)
            if self.verbose_debug:
                logger.debug(f"[export_dispatch_frequency_analysis] Closed final episode for {site_name}")
            # logger.debug(f"[export_dispatch_frequency_analysis] Closed final episode for {site_name}")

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
            'monte_carlo_run': self.mc_num
        }

        # Export detailed data

        output_dir = os.path.join(
            self.base_output_dir,  # ← Change this line
            "dispatch_frequency_analysis",
            self.program_name,
            f"MC_{self.mc_num}"
        )

        # output_dir = os.path.join(
        #     "PostSimulationDebugAndAnalysis",
        #     "dispatch_frequency_analysis",
        #     self.program_name,
        #     f"MC_{self.mc_num}"
        # )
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

        logger.info(f"[export_dispatch_frequency_analysis] ✅ Exported dispatch frequency analysis to {output_dir}")
        logger.info(
            f"[DISPATCH METRICS] Episodes: {total_episodes}, Dispatches: {total_dispatches}, Conversion: {conversion_rate:.1%}")

        return summary




