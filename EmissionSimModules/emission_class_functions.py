# Portions adapted from FEAST (https://github.com/FEAST-SEDLab/FEAST_PtE), Copyright (c) 2017 Chandler Kemp, MIT License.
"""
emission_class_functions.py - Classes and functions for emission modeling

This module defines the Emission class and associated functions for creating and manipulating
emissions throughout a simulation. It provides functionality for tracking emissions over time,
calculating emission rates, and handling different emission types.

Key components:
- Emission class: Stores all properties of emissions in a simulation
- Helper functions: For creating different types of emissions (fugitive, episodic, vented)
"""


import os
import uuid
import pickle
import math
import numpy as np
import pandas as pd
import logging
import sys
import traceback
from collections import Counter

# Configure logging
logger = logging.getLogger(__name__)


# Testing to see that the debugging is working efficiently....
# Add this after your existing logger initialization
# Test logging visibility
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)  # Ensure local level is set to DEBUG

# Add a direct console handler just for testing if needed
if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
    test_handler = logging.StreamHandler(sys.stdout)
    test_handler.setLevel(logging.DEBUG)
    test_handler.setFormatter(logging.Formatter('EMISSION-LOG: %(levelname)s - %(message)s'))
    logger.addHandler(test_handler)

# Write a distinctive test log message
logger.critical("====== EMISSION MODULE LOADED - THIS LOG MESSAGE SHOULD BE VISIBLE ======")
logger.info("====== INFO TEST MESSAGE FROM EMISSION MODULE ======")
logger.debug("====== DEBUG TEST MESSAGE FROM EMISSION MODULE ======")

# Print the current log level and handlers for diagnosis
print(f"Current logger name: {logger.name}")
print(f"Current log level: {logger.level}")
print(f"Number of handlers: {len(logger.handlers)}")
print(f"Handler types: {[type(h).__name__ for h in logger.handlers]}")
# Testing to see that the debugging is working efficiently....


def debug_to_file(message):
    """Write debug message directly to a file."""
    debug_dir = "debug_output"
    os.makedirs(debug_dir, exist_ok=True)
    debug_file = os.path.join(debug_dir, "emission_debug.txt")

    # Print the absolute path to the file when first called
    if not hasattr(debug_to_file, "path_printed"):
        abs_path = os.path.abspath(debug_file)
        print(f"Debug output is being written to: {abs_path}")
        debug_to_file.path_printed = True

    with open(debug_file, "a", encoding="utf-8") as f:
        f.write(f"{message}\n")


def episodic_emission_maker(component, time, **kwargs):
    """
    Generate episodic emissions for a given component using a deterministic or stochastic method.
    Returns a DataFrame of emissions.
    """

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)
    debug_to_file(f"[EPISODIC_EMISSION_MAKER] Called for component: {component.name}")

    # logger.debug(f"[EPISODIC_EMISSION_MAKER] Component {component.name}:")
    # logger.debug(
    #     f"  - rate_of_episodic_events_per_component_per_day = {component.rate_of_episodic_events_per_component_per_day}")
    # logger.debug(f"  - episodic_emission_duration = {component.episodic_emission_duration}")
    # logger.debug(f"  - episodic_emission_per_day = {getattr(component, 'episodic_emission_per_day', 'NOT SET')}")

    if 'n_em_in' in locals() or 'n_em_in' in kwargs:
        raise ValueError("[EPISODIC_EMISSION_MAKER] Unexpected argument 'n_em_in' passed. This function computes emissions internally.")

    emissions = []

    # Correct unit-aware logic for minute-resolution model
    total_minutes = time.end_time
    duration_min = component.episodic_emission_duration
    duration = component.episodic_emission_duration  # in hours, needed for logging and downstream
    emissions_per_day = component.episodic_emission_per_day

    logger.debug(f"[EPISODIC_EMISSION_MAKER] total_minutes = {total_minutes}, duration_min = {duration_min}")

    if duration_min > total_minutes:
        raise ValueError(
            f"[EPISODIC_EMISSION_MAKER] Emission duration ({duration_min} min) exceeds total simulation time ({total_minutes} min)."
        )

    # Add this check before line 35
    if pd.isna(component.rate_of_episodic_events_per_component_per_day):
        logger.error(
            f"[EPISODIC_EMISSION_MAKER] rate_of_episodic_events_per_component_per_day is NaN for component {component.name}")
        raise ValueError(f"Component {component.name} has NaN rate_of_episodic_events_per_component_per_day")

    rate_per_minute = component.rate_of_episodic_events_per_component_per_day / 1440  # 1440 min/day
    # total_emissions = int(rate_per_minute * total_minutes)
    total_emissions = math.ceil(rate_per_minute * total_minutes)

    logger.debug(
        f"[EPISODIC_EMISSION_MAKER] total_minutes = {total_minutes}, rate_per_minute = {rate_per_minute:.6f}, estimated emissions = {total_emissions}")

    if total_emissions == 0:
        logger.warning(f"[EPISODIC_EMISSION_MAKER] No emissions will be generated for {component.name} (0 per day)")
        return pd.DataFrame()

    possible_start_minutes = np.arange(0, total_minutes - duration_min)
    if len(possible_start_minutes) == 0:
        logger.warning(f"[EPISODIC_EMISSION_MAKER] No valid start times for component {component.name}.")
        return pd.DataFrame()

    sampled_starts = np.random.choice(possible_start_minutes, size=total_emissions, replace=True)

    component.emission_distribution = validate_distribution(component.emission_distribution, function_name="episodic_emission_maker")
    emission_sizes = np.random.choice(component.emission_distribution, size=total_emissions, replace=True)

    for i in range(total_emissions):
        start_time = sampled_starts[i]
        # end_time = start_time + duration
        end_time = start_time + duration_min

        flux = emission_sizes[i]

        emissions.append({
            'flux': flux,
            'start_time': start_time,
            'end_time': end_time,
            'comp_index': component.comp_index,
            'site_index': getattr(component, "site_index", np.nan),
            'comp_name': component.name,
            # 'comp_key': component.name,
            'comp_key': getattr(component, 'comp_key', component.name),
            'equipment_name': getattr(component, "equipment_name", None),
            'reparable': True,
            'repaired': False
        })
        if i < 3:
            logger.debug(
                f"[EPISODIC SAMPLE] #{i + 1} for {component.name} → "
                f"start: {start_time}, end: {end_time}, flux: {flux:.3f} g/s"
            )

    df = pd.DataFrame(emissions)

    # 🔐 Double-check post-loop: no NaNs for site_index or comp_index
    if df[['site_index', 'comp_index']].isnull().any().any():
        logger.error(f"[EPISODIC_EMISSION_MAKER] ❌ NaNs found in site_index or comp_index — this will cause failure during gas field creation.")
        logger.error(f"[EPISODIC_EMISSION_MAKER] Problematic rows:\n{df[df[['site_index', 'comp_index']].isnull().any(axis=1)]}")

    logger.info(f"[EPISODIC_EMISSION_MAKER] Created {len(emissions)} episodic emissions for {component.name}")
    return df


class Emission:
    def __init__(self, flux=(), reparable=True, repaired=False,
                 site_index=(), comp_index=(), comp_name=(), comp_key=(),
                 equipment_name=(), start_time=(), end_time=(), repair_cost=(),
                 emission_id=()):
        """
        Stores all properties of all emissions that exist at a particular instant in a simulation.

        Parameters are expected in consistent array-like format. Time values are stored in **minutes**.

        :param flux: An array of emission rates (g/s)
        :param reparable: Boolean or array indicating if emissions are reparable
        :param repaired: Boolean or array indicating if emissions are repaired
        :param site_index: Index of the site where each emission occurs
        :param comp_index: Component index where emission occurs
        :param comp_name: Name of the component type (e.g., general_fugitive)
        :param comp_key: Unique string key of the component
        :param equipment_name: Equipment name associated with the component
        :param start_time: When the emission starts (in hours) → converted to minutes
        :param end_time: When the emission ends (in hours) → converted to minutes
        :param repair_cost: Cost to repair the emission
        :param emission_id: Optional array of emission IDs
        """

        logger = logging.getLogger(__name__)

        length_in = len(flux)

        rep_array = np.ones(length_in, dtype=bool) if reparable is True else (
            np.zeros(length_in, dtype=bool) if reparable is False else np.array(reparable))

        repair_array = np.ones(length_in, dtype=bool) if repaired is True else (
            np.zeros(length_in, dtype=bool) if repaired is False else np.array(repaired))

        if emission_id is None or len(emission_id) == 0:
            emission_id = np.arange(length_in, dtype=int)

        # === Convert start_time and end_time to minutes ===\

        start_time = np.array(start_time)  # from hours to minutes
        if isinstance(end_time, (int, float)):
            end_time = np.ones(length_in) * end_time  # scalar to minutes
        else:
            end_time = np.array(end_time)  # array to minutes

        # === Validation and Logging ===
        for var_name, var_val in {
            "flux": flux,
            "site_index": site_index,
            "comp_index": comp_index,
            "comp_name": comp_name,
            "comp_key": comp_key,
            "equipment_name": equipment_name,
            "start_time": start_time,
            "end_time": end_time,
            "repair_cost": repair_cost,
        }.items():
            arr = np.array(var_val)
            if arr.size == 0:
                raise ValueError(f"[Emission.__init__] '{var_name}' is empty — likely a bug in emission generation.")
            if arr.ndim == 0:
                logger.debug(
                    f"[Emission.__init__] {var_name}: type={type(var_val)}, shape={arr.shape}, sample={arr.item()}")
            else:
                logger.debug(
                    f"[Emission.__init__] {var_name}: type={type(var_val)}, shape={arr.shape}, sample={arr[:3]}")

        # Generate UUIDs for each emission
        emission_uuids = [str(uuid.uuid4()) for _ in range(length_in)]
        logger.debug(f"[Emission.__init__] Generated {length_in} UUIDs for emissions")

        # === Build Emission DataFrame ===
        self.emissions = pd.DataFrame({
            'flux': np.array(flux),
            'site_index': np.array(site_index),
            'comp_index': np.array(comp_index),
            'comp_name': np.array(comp_name),
            'comp_key': np.array(comp_key),
            'equipment_name': np.array(equipment_name),
            'reparable': rep_array,
            'repaired': repair_array,
            'start_time': start_time,
            'end_time': end_time,
            'repair_cost': np.array(repair_cost),
            'emission_uuid': emission_uuids  # Add the UUIDs column
        }, index=np.array(emission_id))

        self.emissions.index.name = 'emission_id'

        # Temporarily override pandas display settings for full output
        pd.set_option('display.max_rows', None)
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        pd.set_option('display.max_colwidth', None)

        logger.debug(f"[Emission.__init__] Full Emissions DataFrame:\n{self.emissions}")

        # Reset display options to default
        pd.reset_option('display.max_rows')
        pd.reset_option('display.max_columns')
        pd.reset_option('display.width')
        pd.reset_option('display.max_colwidth')

        # === Summary Logging ===
        logger.debug(f"[Emission.__init__] Successfully created DataFrame with {len(self.emissions)} emissions")
        logger.debug(f"[Emission.__init__] Unique component types: {self.emissions['comp_name'].unique()}")
        logger.debug(f"[Emission.__init__] Average flux: {self.emissions['flux'].mean():.6f} g/s")
        logger.debug(f"[Emission.__init__] First few records:\n{self.emissions.head()}")
        logger.debug(
            f"[Emission.__init__] Emission counts by component type: {self.emissions['comp_name'].value_counts().to_dict()}")

    def extend_from_list(self, emission_list):
        """
        Extend emissions DataFrame with a list of emission dictionaries.

        Args:
            emission_list: List of emission dictionaries containing emission properties
        """
        if not emission_list:
            logger.debug(f"[extend_from_list] Empty emission list, nothing to extend")
            return

        # Required columns in emissions DataFrame
        required_columns = ['flux', 'site_index', 'comp_index', 'comp_name',
                            'reparable', 'repaired', 'end_time', 'start_time', 'repair_cost']

        # Ensure all required columns are present in each dictionary
        for i, emission in enumerate(emission_list):
            for col in required_columns:
                if col not in emission:
                    if col == 'repair_cost':
                        emission[col] = 0.0  # Default to zero repair cost
                        logger.warning(f"[extend_from_list] Adding missing repair_cost=0.0 to emission {i}")
                    else:
                        logger.error(f"[extend_from_list] Missing required column {col} in emission {i}")
                        # Add default values based on column type
                        if col in ['flux', 'repair_cost']:
                            emission[col] = 0.0
                        elif col in ['site_index', 'comp_index']:
                            emission[col] = 0
                        elif col == 'comp_name':
                            emission[col] = 'unknown'
                        elif col in ['reparable', 'repaired']:
                            emission[col] = False
                        elif col in ['start_time', 'end_time']:
                            emission[col] = 0.0 if col == 'start_time' else float('inf')

        # Convert list to DataFrame and ensure proper types
        try:
            new_emissions = pd.DataFrame(emission_list)
            logger.debug(f"[extend_from_list] Created DataFrame with {len(new_emissions)} emissions")

            # Ensure all required columns are present with correct types
            for col in required_columns:
                if col not in new_emissions.columns:
                    if col in ['flux', 'repair_cost', 'start_time', 'end_time']:
                        new_emissions[col] = 0.0
                    elif col in ['site_index', 'comp_index']:
                        new_emissions[col] = 0
                    elif col == 'comp_name':
                        new_emissions[col] = 'unknown'
                    elif col in ['reparable', 'repaired']:
                        new_emissions[col] = False

            # Set appropriate dtypes
            type_map = {
                'flux': 'float32',
                'site_index': 'int32',
                'comp_index': 'int32',
                'comp_name': 'object',
                'reparable': 'bool',
                'repaired': 'bool',
                'end_time': 'float32',
                'start_time': 'float32',
                'repair_cost': 'float32'
            }

            for col, dtype in type_map.items():
                if col in new_emissions.columns:
                    new_emissions[col] = new_emissions[col].astype(dtype)

            # Concatenate with existing emissions
            if self.emissions.empty:
                self.emissions = new_emissions
                logger.debug(f"[extend_from_list] Initialized emissions DataFrame")
            else:
                self.emissions = pd.concat([self.emissions, new_emissions], ignore_index=True)
                logger.debug(f"[extend_from_list] Extended emissions DataFrame to {len(self.emissions)} entries")

        except Exception as e:
            logger.error(f"[extend_from_list] Error creating DataFrame: {e}")
            logger.error(f"[extend_from_list] Traceback: {traceback.format_exc()}")

    def get_current_emissions(self, current_time_min):
        """
        Return all emissions active at the specified time in seconds.

        Args:
            current_time_min (float): Current time in seconds

        Returns:
            pd.DataFrame: Active emissions at current time
        """
        logger.debug(f"[get_current_emissions] Filtering emissions at time {current_time_min:.2f} sec")

        # Create condition for active emissions
        cond = (self.emissions['start_time'] <= current_time_min) & (self.emissions['end_time'] > current_time_min)

        # Filter and return active emissions
        active_emissions = self.emissions.loc[cond]

        logger.debug(
            f"[get_current_emissions] Found {len(active_emissions)} active emissions at time {current_time_min:.2f} sec")

        if len(active_emissions) > 0:
            comp_counts = active_emissions['comp_name'].value_counts()
            logger.debug(f"[get_current_emissions] Active emission types: {comp_counts.to_dict()}")

        return active_emissions

    def get_emissions_in_range(self, t_start, t_end, reparable=None):
        """
        Get emissions active in a specific time range.

        Args:
            t_start (float): Start time of range (in hours)
            t_end (float): End time of range (in hours)
            reparable (bool, optional): If set, filter by reparable status

        Returns:
            DataFrame: Emissions active during this time range
        """
        logger.debug(f"[get_emissions_in_range] Looking for emissions between {t_start} and {t_end}")

        # Check if emissions DataFrame exists and is not empty
        if not hasattr(self, 'emissions') or self.emissions.empty:
            logger.debug("[get_emissions_in_range] No emissions DataFrame available")
            return pd.DataFrame()

        # Ensure t_start and t_end are in time steps, not hours
        if hasattr(self, 'time') and self.time and hasattr(self.time, 'delta_t'):
            if isinstance(t_start, float) and t_start < self.time.n_timesteps:
                t_start_steps = int(t_start / self.time.delta_t)
            else:
                t_start_steps = t_start

            if isinstance(t_end, float) and t_end < self.time.n_timesteps:
                t_end_steps = int(t_end / self.time.delta_t)
            else:
                t_end_steps = t_end
        else:
            # No time conversion needed
            t_start_steps = t_start
            t_end_steps = t_end

        logger.debug(f"[get_emissions_in_range] Converted time range: {t_start_steps} to {t_end_steps}")

        # Base filter: emissions within the time range
        cond = ((self.emissions['start_time'] <= t_end_steps) &
                (self.emissions['end_time'] >= t_start_steps)) | \
               ((self.emissions['start_time'] <= t_end_steps) &
                pd.isna(self.emissions['end_time']))

        # Filter by reparable if requested
        if reparable is not None:
            cond &= (self.emissions['reparable'] == reparable)
            logger.debug(f"[get_emissions_in_range] Additional filter: reparable={reparable}")

        # 🚨 Filter out inactive emissions
        if 'active' in self.emissions.columns:
            cond &= (self.emissions['active'] == True)

        active_emissions = self.emissions[cond].copy()

        logger.debug(
            f"[get_emissions_in_range] Found {len(active_emissions)} active emissions in range ({t_start_steps}, {t_end_steps})")
        return active_emissions

    def repair_emission(self, repair_time):
        """
        Flags this emission as repaired and records the repair time.
        """
        logger.info(f"[Emission.repair_emission] Emission from {self.comp_name} repaired at t={repair_time:.2f}")
        self.repaired = True
        self.repair_time = repair_time

        # Trim emission duration if repair occurs before natural end time
        if repair_time < self.end_time:
            self.end_time = repair_time

    def em_rate_in_range(self, t0, t1, reparable=None):
        """
        Calculate average emission rate over time range [t0, t1].

        Args:
            t0 (float): Start time in hours
            t1 (float): End time in hours
            reparable (bool, optional): If set, filter by reparable status

        Returns:
            float: Average emission rate in g/s
        """
        # Get emissions in range
        em = self.get_emissions_in_range(t0, t1, reparable=reparable)

        # Log details about emissions found
        if t0 % 1.0 < 0.01 and len(em) > 0:  # Only log at whole hours to reduce volume
            for i, row in em.iterrows():
                logger.warning(
                    f"[em_rate_in_range] Emission #{i}: start={row['start_time']:.2f}, end={row['end_time']:.2f}, "
                    f"active={row.get('active', True)}, repaired={row['repaired']}, flux={row['flux']:.6f}")

        # Filter out inactive emissions
        if 'active' in em.columns:
            em = em[em['active'] == True]

        # Filter out repaired emissions
        em = em[em['repaired'] == False]

        logger.debug(f"[em_rate_in_range] Emissions remaining after repaired filter: {len(em)}")

        if em.empty:
            return 0.0

        # Adjust start/end times to be within range
        st = np.maximum(em['start_time'].to_numpy(), t0)
        et = np.minimum(em['end_time'].to_numpy(), t1)

        # Calculate duration-weighted average
        duration = et - st
        avg_rate = np.sum(duration * em.flux) / (t1 - t0)

        logger.warning(f"[em_rate_in_range] Computed rate = {avg_rate:.4f} g/s from {len(em)} emissions")
        logger.warning(f"[em_rate_in_range] Time window = [{t0:.2f}, {t1:.2f}]")
        logger.warning(f"[em_rate_in_range] Sample fluxes: {em['flux'].head().tolist()}")
        logger.warning(f"[em_rate_in_range] Sample end_times: {em['end_time'].head().tolist()}")

        return avg_rate

    def extend(self, *args):
        """
        Extends the existing emissions data frame with all of the entries in args.
        Handles column alignment to avoid silent data loss.
        """
        if not hasattr(self, 'emissions') or self.emissions.empty:
            # If self.emissions is empty, adopt schema from first non-empty arg
            for arg in args:
                if hasattr(arg, 'emissions') and not arg.emissions.empty:
                    self.emissions = arg.emissions.copy()
                    args = tuple(a for a in args if a is not arg)  # Remove the one we just used
                    break
            else:
                return  # No emissions to extend

        for a in args:
            if hasattr(a, 'emissions') and not a.emissions.empty:
                # Add any missing columns to a.emissions
                for col in self.emissions.columns:
                    if col not in a.emissions.columns:
                        a.emissions[col] = np.nan
                # Reorder to match base emissions
                a.emissions = a.emissions[self.emissions.columns]
                self.emissions = pd.concat([self.emissions, a.emissions], ignore_index=True)

        self.emissions.index.name = 'emission_id'


def validate_distribution(distribution, function_name="unknown"):
    """
    Validates a distribution to ensure it contains valid probability values.

    Args:
        distribution: The array/list to validate
        function_name: The name of the calling function for logging

    Returns:
        The validated distribution (original if valid, default if not)
    """
    if not isinstance(distribution, (list, tuple, np.ndarray)) or len(distribution) == 0:
        logger.warning(f"[{function_name}] Empty distribution provided, using default value")
        return np.array([0.1])  # Default small emission

    # Check for NaN values
    if isinstance(distribution, np.ndarray) and np.isnan(distribution).any():
        logger.warning(f"[{function_name}] NaN values found in distribution, removing them")
        distribution = distribution[~np.isnan(distribution)]

    # If empty after filtering, return default
    if len(distribution) == 0:
        logger.warning(f"[{function_name}] All values were invalid in distribution, using default")
        return np.array([0.1])  # Default small emission

    return distribution


# Newly Adding 09/22/2025
def create_emission(comp_name, site, time, is_episodic=None, n_emissions=None, emitter_mode=None):
    """
    Create emissions for any component type based on equipment configuration.
    Properly handles leaks vs vents based on Equipment sheet's Emitter_Mode.
    """

    logger = logging.getLogger(__name__)
    logger.debug(f"[create_emission] Starting emission generation for component '{comp_name}'")

    if not hasattr(site, "comp_dict"):
        raise AttributeError("[create_emission] Site missing comp_dict")

    if comp_name not in site.comp_dict:
        raise KeyError(f"[create_emission] Component '{comp_name}' not found in site.comp_dict")

    component = site.comp_dict[comp_name]["parameters"]
    comp_dict_entry = site.comp_dict[comp_name]
    site_index = site.site_index

    equipment_name = comp_dict_entry.get("equipment_name", "unknown")

    if emitter_mode is None:
        emitter_mode = comp_dict_entry.get("emitter_mode", None)

    if pd.isna(emitter_mode) or emitter_mode == "":
        emitter_mode = None

    logger.debug(f"[create_emission] Processing {comp_name}:")
    logger.debug(f"  Equipment: {equipment_name}")
    logger.debug(f"  Emitter_mode: {emitter_mode}")
    logger.debug(f"  Component type: {component.type}")
    logger.debug(f"  Component reparable: {getattr(component, 'base_reparable', True)}")

    is_vent_emission = emitter_mode in ['continuous_vent', 'episodic_vent']

    if not is_vent_emission:
        if not hasattr(component, "leak_generation_probability"):
            logger.warning(f"[create_emission] Component {comp_name} missing leak_generation_probability. Setting to 0.")
            component.leak_generation_probability = 0

        if not hasattr(component, "emission_distribution") or len(component.emission_distribution) == 0:
            logger.warning(f"[create_emission] Component {comp_name} has no emission distribution")
            return []

    emissions = []

    # === Define emission ranges by component type ===
    def filter_emission_by_range(emission_distribution, component_type):
        distribution_array = np.array(emission_distribution)

        # Thresholds in g/s
        LARGE_EMITTER_MIN = 2.78  # ≥10 kg/hr
        TANK_FUGITIVE_MIN = 0.28  # ≥1 kg/hr
        GENERAL_FUGITIVE_MIN = 0.001  # ≥3.6 g/hr

        if component_type == "large_emitter_se":
            filtered = distribution_array[distribution_array >= LARGE_EMITTER_MIN]
        elif component_type == "tank_fugitive":
            filtered = distribution_array[
                (distribution_array >= TANK_FUGITIVE_MIN) & (distribution_array < LARGE_EMITTER_MIN)]
        elif component_type == "general_fugitive":
            filtered = distribution_array[
                (distribution_array >= GENERAL_FUGITIVE_MIN) & (distribution_array < TANK_FUGITIVE_MIN)]
        else:
            filtered = distribution_array

        if len(filtered) == 0:
            logger.warning(
                f"[filter_emission_by_range] No emissions in range for {component_type}. Using full distribution.")
            filtered = distribution_array
        else:
            logger.debug(f"[filter_emission_by_range] Selected {len(filtered)} values for {component_type}")

        return filtered

    # Get total simulation time in native units
    total_time = time.end_time
    time_resolution = time.time_resolution
    logger.debug(f"[create_emission] Simulation time = {total_time} {time_resolution}")

    # ========================================================================
    # CASE 1: VENT EMISSIONS (based on emitter_mode)
    # ========================================================================
    if is_vent_emission:
        logger.info(f"[create_emission] Creating VENT emissions for {comp_name} (mode: {emitter_mode})")

        # --- Check vent generation probability (if exists) ---
        if hasattr(component, 'vent_generation_probability'):
            vent_prob = component.vent_generation_probability
            if vent_prob is not None and np.random.rand() > vent_prob:
                logger.debug(f"[create_emission] Vent {comp_name} not active (prob={vent_prob:.2f}, check failed)")
                return []
            logger.debug(f"[create_emission] Vent {comp_name} active (prob={vent_prob:.2f}, check passed)")

        # --- Get vent parameters ---
        vent_sizes = getattr(component, 'vent_sizes', None)
        vent_period = getattr(component, 'vent_period', None)
        vent_duration = getattr(component, 'vent_duration', None)
        vent_starts = getattr(component, 'vent_starts', 0)

        logger.debug(
            f"[create_emission] Vent params: sizes={vent_sizes}, period={vent_period}, duration={vent_duration}, starts={vent_starts}")

        # --- Handle vent start time ---
        if isinstance(vent_starts, (list, np.ndarray)) and len(vent_starts) > 0:
            vent_start_time = vent_starts[0]
        elif not pd.isna(vent_starts):
            vent_start_time = vent_starts
        else:
            vent_start_time = 0

        # --- Handle vent sizes ---
        vent_flux = 0
        if vent_sizes is None or (isinstance(vent_sizes, float) and pd.isna(vent_sizes)):
            logger.warning(f"[create_emission] No vent_sizes for {comp_name}, skipping vent emissions")
        elif isinstance(vent_sizes, (list, np.ndarray)):
            valid_sizes = [s for s in vent_sizes if s > 0]
            if valid_sizes:
                vent_flux = np.random.choice(valid_sizes)
        else:
            try:
                flux_val = float(vent_sizes)
                if flux_val > 0:
                    vent_flux = flux_val
            except Exception:
                logger.warning(f"[create_emission] Invalid vent_sizes format for {comp_name}: {vent_sizes}")

        # --- Create emissions ---
        if vent_flux > 0:
            if emitter_mode == 'continuous_vent' or vent_period == 0:
                # CONTINUOUS VENT
                emissions.append({
                    "flux": float(vent_flux),
                    "start_time": int(vent_start_time),
                    "end_time": float('inf'),
                    "comp_index": int(component.comp_index),
                    "comp_name": component.type,
                    "comp_key": comp_name,
                    "equipment_name": equipment_name,
                    "repaired": False,
                    "reparable": False,
                    "site_index": site_index,
                    "repair_cost": 0.0,
                    "emission_uuid": str(uuid.uuid4()),
                    "emission_type": "vent"
                })
                logger.info(f"[create_emission] Created continuous vent: {vent_flux} g/s from t={vent_start_time}")

            elif emitter_mode == 'episodic_vent' and vent_period > 0:
                # EPISODIC VENT
                period_native = vent_period
                duration_native = vent_duration

                if time_resolution == "minute":
                    period_native = vent_period / 60
                    duration_native = vent_duration / 60
                elif time_resolution == "hour":
                    period_native = vent_period / 3600
                    duration_native = vent_duration / 3600

                # ✅ Fallback if duration is missing or invalid
                if not duration_native or duration_native <= 0:
                    logger.warning(f"[create_emission] Invalid vent_duration for {comp_name}, skipping episodic vent")
                    return []

                current_time = vent_start_time
                vent_count = 0

                while current_time < total_time:
                    vent_end_time = min(current_time + duration_native, total_time)
                    emissions.append({
                        "flux": float(vent_flux),
                        "start_time": int(current_time),
                        "end_time": int(vent_end_time),
                        "comp_index": int(component.comp_index),
                        "comp_name": component.type,
                        "comp_key": comp_name,
                        "equipment_name": equipment_name,
                        "repaired": False,
                        "reparable": False,
                        "site_index": site_index,
                        "repair_cost": 0.0,
                        "emission_uuid": str(uuid.uuid4()),
                        "emission_type": "vent"
                    })
                    vent_count += 1
                    current_time += period_native

                logger.info(f"[create_emission] Created {vent_count} episodic vent cycles for {equipment_name}")

    else:
        logger.info(f"[create_emission] Creating LEAK emissions for {comp_name}")

        # === Validate emission distribution ===
        emitter_type = component.type
        if not hasattr(component, 'emission_distribution') or len(component.emission_distribution) == 0:
            logger.warning(f"[create_emission] Component {comp_name} has no emission distribution")
            return []

        filtered_distribution = filter_emission_by_range(component.emission_distribution, emitter_type)

        # === Case 1: Forced test-mode episodic leaks (debugging) ===
        if is_episodic:
            logger.info(f"[create_emission] Creating TEST MODE episodic leaks")

            duration = 60  # seconds
            emissions_per_day = 10

            if time_resolution == "second":
                n_days = total_time / 86400
                duration_native = duration
            elif time_resolution == "minute":
                n_days = total_time / 1440
                duration_native = duration / 60
            else:  # hour
                n_days = total_time / 24
                duration_native = duration / 3600

            expected_count = emissions_per_day * n_days
            n_emissions_to_create = n_emissions if n_emissions is not None else np.random.poisson(expected_count)

            if n_emissions_to_create > 0 and total_time > duration_native:
                start_pool = np.arange(0, total_time - duration_native)
                sampled_starts = np.random.choice(start_pool, size=n_emissions_to_create, replace=True)
                sampled_fluxes = np.random.choice(filtered_distribution, size=n_emissions_to_create, replace=True)

                for i in range(n_emissions_to_create):
                    emissions.append({
                        "flux": float(sampled_fluxes[i]),
                        "start_time": int(sampled_starts[i]),
                        "end_time": int(sampled_starts[i] + duration_native),
                        "comp_index": int(component.comp_index),
                        "comp_name": component.type,
                        "comp_key": comp_name,
                        "equipment_name": equipment_name,
                        "repaired": False,
                        "reparable": True,
                        "site_index": site_index,
                        "repair_cost": 0.0,
                        "emission_uuid": str(uuid.uuid4()),
                        "emission_type": "leak"
                    })

                logger.info(f"[create_emission] Created {n_emissions_to_create} test-mode episodic leaks")

        # === Case 2: Real episodic leaks (with parameters from Excel) ===
        else:
            leak_prob = getattr(component, 'emission_per_comp', 0)
            # leak_prob = getattr(component, 'leak_generation_probability', 0)
            random_value = np.random.rand()
            is_active = random_value < leak_prob

            # episodic_duration = getattr(component, 'episodic_emission_duration', 0)
            # episodic_interval = getattr(component, 'episodic_emission_interval', 0)

            episodic_duration = getattr(component, 'episodic_duration', 0)
            episodic_interval = getattr(component, 'episodic_interval', 0)
            is_episodic_leak = episodic_duration > 0 and episodic_interval > 0

            logger.critical(
                f"[EPISODIC CHECK] {comp_name}: duration={episodic_duration}, interval={episodic_interval}, is_episodic={is_episodic_leak}, is_active={is_active}")

            logger.debug(
                f"[create_emission] Leak generation: prob={leak_prob:.2f}, roll={random_value:.2f}, active={is_active}")
            logger.debug(
                f"[create_emission] Episodic leak: duration={episodic_duration}, interval={episodic_interval}, enabled={is_episodic_leak}")

            if is_active and is_episodic_leak:
                # Convert to native time units
                if time_resolution == "minute":
                    duration_native = episodic_duration / 60
                    interval_native = episodic_interval / 60
                elif time_resolution == "hour":
                    duration_native = episodic_duration / 3600
                    interval_native = episodic_interval / 3600
                else:
                    duration_native = episodic_duration
                    interval_native = episodic_interval

                if duration_native <= 0 or interval_native <= 0:
                    logger.warning(
                        f"[create_emission] Invalid episodic leak duration/interval for {comp_name}, skipping")
                    return []

                current_time = 0
                emission_count = 0

                while current_time < total_time:
                    flux = np.random.choice(filtered_distribution)
                    emissions.append({
                        "flux": float(flux),
                        "start_time": int(current_time),
                        "end_time": int(min(current_time + duration_native, total_time)),
                        # "end_time": float('inf'), # THIS WORKED.I'm trying out this "end_time": int(min(current_time + duration_native, total_time)),
                        "comp_index": int(component.comp_index),
                        "comp_name": component.type,
                        "comp_key": comp_name,
                        "equipment_name": equipment_name,
                        "repaired": False,
                        "reparable": True,
                        "site_index": site_index,
                        "repair_cost": 0.0,
                        "emission_uuid": str(uuid.uuid4()),
                        "emission_type": "leak"
                    })
                    emission_count += 1
                    current_time += interval_native

                logger.info(f"[create_emission] Created {emission_count} episodic leaks for {comp_name}")


            # === Case 3: Regular continuous leaks (fugitives) ===
            elif is_active:
                if component.type in ["general_fugitive", "tank_fugitive"]:
                    # Fugitive → continuous until repaired
                    start_time = np.random.randint(0, int(total_time) + 1)
                    flux = np.random.choice(filtered_distribution)

                    emissions.append({
                        "flux": float(flux),
                        "start_time": int(start_time),
                        "end_time": float("inf"),
                        "comp_index": int(component.comp_index),
                        "comp_name": component.type,
                        "comp_key": comp_name,
                        "equipment_name": equipment_name,
                        "repaired": False,
                        "reparable": True,
                        "site_index": site_index,
                        "repair_cost": 0.0,
                        "emission_uuid": str(uuid.uuid4()),
                        "emission_type": "leak"
                    })

                    logger.info(
                        f"[create_emission] Created continuous fugitive leak: {flux:.4f} g/s from t={start_time}")

                else:
                    # Episodic equipment → requires explicit episodic_duration
                    if not hasattr(component, "episodic_duration") or component.episodic_duration <= 0:
                        raise ValueError(
                            f"[create_emission] Component {comp_name} (type={component.type}) "
                            f"is episodic but missing a valid episodic_duration"
                        )

                    # Convert to native units
                    if time_resolution == "minute":
                        duration_native = component.episodic_duration / 60
                    elif time_resolution == "hour":
                        duration_native = component.episodic_duration / 3600
                    else:
                        duration_native = component.episodic_duration

                    start_time = np.random.randint(0, int(total_time - duration_native) + 1)
                    flux = np.random.choice(filtered_distribution)

                    emissions.append({
                        "flux": float(flux),
                        "start_time": int(start_time),
                        "end_time": int(start_time + duration_native),
                        "comp_index": int(component.comp_index),
                        "comp_name": component.type,
                        "comp_key": comp_name,
                        "equipment_name": equipment_name,
                        "repaired": False,
                        "reparable": True,
                        "site_index": site_index,
                        "repair_cost": 0.0,
                        "emission_uuid": str(uuid.uuid4()),
                        "emission_type": "leak"
                    })

                    logger.info(
                        f"[create_emission] Created episodic emission for {comp_name}: "
                        f"{flux:.4f} g/s from t={start_time} to {start_time + duration_native}"
                    )

    # ========================================================================
    # SUMMARY LOGGING
    # ========================================================================
    if emissions:
        leak_count = sum(1 for e in emissions if e.get("emission_type") == "leak")
        vent_count = sum(1 for e in emissions if e.get("emission_type") == "vent")
        reparable_count = sum(1 for e in emissions if e.get("reparable", False))

        logger.info(f"[create_emission] ✅ SUMMARY for '{comp_name}'")
        logger.info(f"  - Total emissions created: {len(emissions)}")
        logger.info(f"  - Leak emissions        : {leak_count}")
        logger.info(f"  - Vent emissions        : {vent_count}")
        logger.info(f"  - Reparable emissions   : {reparable_count}")

        # Show up to 3 emissions for inspection
        for i, em in enumerate(emissions[:3]):
            logger.debug(f"    • Emission {i + 1}: type={em.get('emission_type')}, "
                         f"reparable={em.get('reparable')}, "
                         f"start={em.get('start_time')}, "
                         f"end={em.get('end_time')}, "
                         f"flux={em.get('flux'):.4f}")
    else:
        logger.debug(f"[create_emission] No emissions created for '{comp_name}'")

    return emissions


def permitted_emission(n_emit, sizes, duration, time, site, comp_name, rep_status, start_time=None, repaired=False):
    """
    Create an emission object for permitted/planned emissions.

    Args:
        n_emit (int): Number of emissions to create
        sizes (list): Emission rate sizes in g/s (grams per second)
        duration (float): Duration of emissions in days
        time (Time): Time object
        site (Site): Site object
        comp_name (str): Component name key in site.comp_dict
        rep_status (bool): Whether emissions are reparable
        start_time (array-like, optional): Start times for emissions
        repaired (bool): Whether emissions are repaired

    Returns:
        Emission: New emission object
    """
    logger.debug(f"[permitted_emission] ENTRY: Creating {n_emit} permitted emissions for component {comp_name}")
    logger.debug(f"[permitted_emission] Parameters: sizes={sizes}, duration={duration}, rep_status={rep_status}")

    if n_emit <= 0:
        logger.warning(f"[permitted_emission] Called with n_emit={n_emit} ≤ 0, returning empty Emission")
        return Emission(flux=[])

    try:
        # Generate emission rates from provided sizes
        flux = np.random.choice(sizes, n_emit)
        logger.debug(f"[permitted_emission] Generated flux values: {flux[:5] if len(flux) >= 5 else flux}")

        # Generate start times if not provided
        if start_time is None:
            start_time = np.random.uniform(0, time.end_time, n_emit)
            logger.debug(
                f"[permitted_emission] Generated random start times: {start_time[:5] if len(start_time) >= 5 else start_time}")
        else:
            logger.debug(f"[permitted_emission] Using provided start times")

        # Calculate end times
        endtime = np.array(start_time) + duration
        logger.debug(f"[permitted_emission] Calculated end times: duration={duration}")

        # Generate site and component indices
        site_indexes = np.random.randint(site.site_inds[0], site.site_inds[1], len(flux))
        comp_indexes = comp_indexes_fcn(site, comp_name, len(flux))

        # Use zero repair cost for permitted emissions
        repair_cost = np.zeros(len(flux))

        # Get component name
        component_name = site.comp_dict[comp_name]['parameters'].name
        logger.debug(f"[permitted_emission] Component name: {component_name}")

        # Create and return emission object
        logger.debug(f"[permitted_emission] Creating Emission object with {n_emit} emissions")

        return Emission(flux=flux, reparable=rep_status, repaired=repaired, end_time=endtime,
                        site_index=site_indexes, comp_index=comp_indexes,
                        comp_name=component_name, repair_cost=repair_cost, start_time=start_time)

    except Exception as e:
        logger.error(f"[permitted_emission] Error creating emissions for {comp_name}: {e}")
        logger.error(f"[permitted_emission] Traceback: {traceback.format_exc()}")

        # Return empty emission as fallback
        return Emission(flux=[])


def comp_indexes_fcn(site, comp_name, n_inds):
    """
    Generate component indices for emissions.

    Args:
        site (Site): Site object
        comp_name (str): Component name key in site.comp_dict
        n_inds (int): Number of indices to generate

    Returns:
        numpy.ndarray: Component indices
    """
    logger.debug(f"[comp_indexes_fcn] Generating {n_inds} component indices for {comp_name}")

    try:
        # Check if comp_indexes exists
        if 'comp_indexes' not in site.comp_dict[comp_name]:
            logger.error(f"[comp_indexes_fcn] No comp_indexes found for component {comp_name}")
            raise KeyError(f"comp_indexes not found for component {comp_name}")

        # Get range from comp_indexes
        low_ind = site.comp_dict[comp_name]['comp_indexes'][0]
        high_ind = site.comp_dict[comp_name]['comp_indexes'][1]
        logger.debug(f"[comp_indexes_fcn] Index range: [{low_ind}, {high_ind})")

        # Generate random indices
        indices = np.random.randint(low_ind, high_ind, n_inds)
        logger.debug(f"[comp_indexes_fcn] Generated indices: {indices[:5] if len(indices) >= 5 else indices}")

        return indices

    except Exception as e:
        logger.error(f"[comp_indexes_fcn] Error generating component indices: {e}")
        logger.error(f"[comp_indexes_fcn] Traceback: {traceback.format_exc()}")

        # Return fallback indices
        return np.zeros(n_inds, dtype=int)


def emission_objects_generator(dist_type, emission_data_path, custom_emission_maker=None):
    """Generate emission objects based on distribution type (custom or bootstrap)."""
    print(f"🔍 RECEIVED dist_type = '{dist_type}'")

    logger.info(f"[emission_objects_generator] Initializing with distribution type: {dist_type}")
    logger.debug(f"[emission_objects_generator] Using emission data from: {emission_data_path}")

    try:
        # Load emission parameters (should include leak_sizes and optionally emission_distribution)
        with open(emission_data_path, 'rb') as f:
            emission_params = pickle.load(f)
        logger.info(f"[emission_objects_generator] Successfully loaded emission parameters")

        # Log detection types available in leak_sizes
        if hasattr(emission_params, 'leak_sizes'):
            logger.debug(f"[emission_objects_generator] Leak sizes loaded for {len(emission_params.leak_sizes)} component types")
        else:
            logger.warning("[emission_objects_generator] No leak_sizes found in emission_params — check your .pkl file")

        # Select emission generation method
        if dist_type.lower() == 'bootstrap':
            logger.info("[emission_objects_generator] Using bootstrap emission distribution")
            # Use our unified create_emission function
            emission_size_maker = lambda n_em_in, comp_name, site=None, time=None, **kwargs: \
                create_emission(comp_name, site, time, n_emissions=n_em_in, **kwargs)
            print("✅ emission_size_maker assigned to create_emission with bootstrap distribution")

        elif dist_type.lower() == 'custom':
            if custom_emission_maker is None:
                logger.error("[emission_objects_generator] Missing custom_emission_maker for 'custom' dist_type")
                raise ValueError("custom_emission_maker must be provided for 'custom' distribution type")

            logger.info("[emission_objects_generator] Using custom emission maker function")
            emission_size_maker = custom_emission_maker

        else:
            logger.error(f"[emission_objects_generator] Unsupported dist_type: {dist_type}")
            raise ValueError(f"Unsupported emission distribution type: {dist_type}")

        em_per_well = 0
        em_per_comp = 0

        logger.info("[emission_objects_generator] Emission distribution initialized — skipping well/component logic")

        return emission_size_maker, emission_params, em_per_well, em_per_comp

    except Exception as e:
        logger.error(f"[emission_objects_generator] Error initializing emission objects: {e}")
        logger.error(f"[emission_objects_generator] Traceback: {traceback.format_exc()}")
        print("🔥 ERROR in emission_objects_generator -- check logs for traceback")
        raise


