#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_simulation.py - Execute methane detection simulations for Continuous Monitoring Systems

This script loads pre-created gas field objects and runs simulations with configured
LDAR programs. Results are stored for later analysis.

Usage:
    python run_simulation.py <parameter_file> --lo_range <num> --hi_range <num> [options]

Author: Oladamola Amieyeofori
Date: March 2025
"""

import os
import sys
import time
import dill
import json
import traceback
import shutil
import copy
import logging
import argparse
import pickle
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from tqdm import tqdm
import numpy as np
import pandas as pd

from EmissionSimModules.simulation_classes import Scenario
from EmissionSimModules.initialization_classes import LDARProgramInitializer

import logging
logger = logging.getLogger(__name__)

# Commented 09/04/2025 AT 3:59 PM. This works for short or minimal logging so that the simulation can run faster.
def setup_logging(log_level=logging.INFO, log_file=None, verbose=False):

    """
    Configure logging for the simulation.

    Args:
        log_level: The logging level (default: INFO)
        log_file: Optional path to write logs to a file
        verbose: If True, enable DEBUG logs, else keep quiet
    """
    handlers = [logging.StreamHandler()]

    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))

    # Dedicated repair log handler (unchanged)
    repair_handler = logging.FileHandler("repair_events.log", mode="w", encoding='utf-8')
    repair_handler.setLevel(logging.INFO)

    class RepairFilter(logging.Filter):
        def filter(self, record):
            return "[repair_emission_by_index]" in record.getMessage()

    repair_handler.addFilter(RepairFilter())
    handlers.append(repair_handler)

    # ✅ Adjust log level dynamically
    effective_level = logging.DEBUG if verbose else log_level

    logging.basicConfig(
        level=effective_level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers,
        force=True  # ✅ ensures old handlers don’t stack up
    )

    logging.info("Logging initialized for simulation run")
    logging.info(f"Handlers: {[type(h).__name__ for h in handlers]}")
    if verbose:
        logging.info("🔍 Verbose mode ON — DEBUG logging enabled")

    # # Debugging purposes only!
    # # Added
    # # Force all loggers to obey the same level
    # for name, log_obj in logging.root.manager.loggerDict.items():
    #     if isinstance(log_obj, logging.Logger):
    #         log_obj.setLevel(effective_level)
    #         log_obj.propagate = True
    #
    # # Added
    # # Debugging purposes only!

# Commented 09/04/2025 AT 3:59 PM. This works for short or minimal logging so that the simulation can run faster.



# Commented 08/27/2025 AT 12:47 PM. This works but I want to reduce the simulation duration is why I have the
# one on top.
# def setup_logging(log_level=logging.INFO, log_file=None):
#     """
#     Configure logging for the simulation.
#
#     Args:
#         log_level: The logging level (default: INFO)
#         log_file: Optional path to write logs to a file
#     """
#     handlers = [logging.StreamHandler()]
#
#     if log_file:
#         os.makedirs(os.path.dirname(log_file), exist_ok=True)
#         handlers.append(logging.FileHandler(log_file, encoding='utf-8'))
#
#     # ── NEW: create a dedicated handler for repair logs ───────────────
#     repair_handler = logging.FileHandler("repair_events.log", mode="w", encoding='utf-8')
#     repair_handler.setLevel(logging.INFO)
#
#     class RepairFilter(logging.Filter):
#         def filter(self, record):
#             # only let through messages that include our repair tag
#             return "[repair_emission_by_index]" in record.getMessage()
#
#     repair_handler.addFilter(RepairFilter())
#     handlers.append(repair_handler)
#     # ── END NEW ────────────────────────────────────────────────────────
#
#     logging.basicConfig(
#         level=log_level,
#         format='%(asctime)s - %(levelname)s - %(message)s',
#         handlers=handlers
#     )
#
#     logging.info("Logging initialized for simulation run")
#     logging.info(f"Handlers: {[type(h).__name__ for h in handlers]}")


def load_gas_field(gas_field_dir, mc_num):
    """
    Load pre-created gas field and time objects for a specific Monte Carlo iteration.

    Args:
        gas_field_dir (str): Directory containing gas field objects
        mc_num (int): Monte Carlo iteration number

    Returns:
        tuple: (gas_field_obj, time_obj) - The loaded objects
    """
    logging.info(f"[load_gas_field] Loading gas field for Monte Carlo iteration {mc_num}")

    # Construct file paths
    mc_id = f"{mc_num}"
    gas_field_path = os.path.join(gas_field_dir, f"gasfield_{mc_id}", f"gasfield_object_{mc_id}.p")
    time_path = os.path.join(gas_field_dir, f"gasfield_{mc_id}", f"time_object_{mc_id}.p")

    # Log absolute paths being loaded
    abs_gas_field_path = os.path.abspath(gas_field_path)
    abs_time_path = os.path.abspath(time_path)
    logging.info(f"[load_gas_field] Gas field path: {abs_gas_field_path}")
    logging.info(f"[load_gas_field] Time path: {abs_time_path}")

    # Verify files exist
    for path in [gas_field_path, time_path]:
        if not os.path.exists(path):
            logging.error(f"[load_gas_field] ERROR: Required file not found: {path}")
            raise FileNotFoundError(f"Required file not found: {path}")
        else:
            logging.info(f"[load_gas_field] File exists: {path}")
            # Log file size and modification time
            file_stats = os.stat(path)
            file_size = file_stats.st_size / 1024.0  # Size in KB
            mod_time = time.ctime(file_stats.st_mtime)
            logging.info(f"[load_gas_field] File size: {file_size:.2f} KB, Last modified: {mod_time}")

    # Load time object
    logging.info(f"[load_gas_field] Loading time object from {time_path}")
    with open(time_path, 'rb') as time_file:
        time_obj = pickle.load(time_file)

    # Load gas field object
    logging.info(f"[load_gas_field] Loading gas field object from {gas_field_path}")
    with open(gas_field_path, 'rb') as gas_field_file:
        gas_field_obj = dill.load(gas_field_file)

        # === Diagnostic check for repaired or truncated emissions ===
        # === Diagnostic check for repaired or truncated emissions ===
        if hasattr(gas_field_obj, "emissions") and hasattr(gas_field_obj.emissions, "emissions"):
            df = gas_field_obj.emissions.emissions
            repaired_rows = df[df["repaired"] == True]
            finite_end = df[np.isfinite(df["end_time"]) & (df["end_time"] != np.inf)]
            logging.warning(f"[load_gas_field] 🔍 Repaired emissions at load: {len(repaired_rows)}")
            logging.warning(f"[load_gas_field] 🔍 Emissions with finite end_time: {len(finite_end)}")

            if not repaired_rows.empty:
                logging.warning(
                    f"[load_gas_field] Sample repaired emissions:\n{repaired_rows[['start_time', 'end_time']].head()}")
            if not finite_end.empty:
                logging.warning(
                    f"[load_gas_field] Sample emissions with finite end:\n{finite_end[['start_time', 'end_time']].head()}")

    # Verify class type
    logging.info(f"[load_gas_field] Loaded gas field object type: {type(gas_field_obj).__name__}")

    # Validate emissions
    if hasattr(gas_field_obj, 'emissions') and hasattr(gas_field_obj.emissions, 'emissions'):
        emission_count = len(gas_field_obj.emissions.emissions)
        logging.info(f"[load_gas_field] Loaded gas field has {emission_count} emissions")

        if emission_count > 0:
            # Log emission types distribution
            emission_types = gas_field_obj.emissions.emissions['comp_name'].value_counts()
            logging.info(f"[load_gas_field] Emission types: {dict(emission_types)}")

            # Log sample of emissions
            sample_size = min(5, emission_count)
            sample_emissions = gas_field_obj.emissions.emissions.head(sample_size)
            logging.info(f"[load_gas_field] Sample emissions:\n{sample_emissions}")
        else:
            logging.warning("[load_gas_field] WARNING: Loaded gas field has ZERO emissions!")

            # Check if emissions DataFrame exists but is empty
            if hasattr(gas_field_obj.emissions, 'emissions'):
                logging.info(
                    f"[load_gas_field] Emissions DataFrame columns: {list(gas_field_obj.emissions.emissions.columns)}")
    else:
        logging.error("[load_gas_field] ERROR: Loaded gas field has no emissions attribute!")

    # Validate the loaded sites
    if hasattr(gas_field_obj, 'sites'):
        site_count = len(gas_field_obj.sites)
        logging.info(f"[load_gas_field] Loaded gas field has {site_count} sites")

        # Log site names
        site_names = list(gas_field_obj.sites.keys())
        logging.info(f"[load_gas_field] Site names: {site_names[:5]}...")
    else:
        logging.error("[load_gas_field] ERROR: Loaded gas field has no sites attribute!")
        raise ValueError(f"Loaded gas field for MC {mc_num} has no sites")

    return gas_field_obj, time_obj


def initialize_ldar_programs(params_file, gas_field, time_obj, time_steps_per_day=None, mc_num=None):
    """
    Initialize LDAR programs based on configuration parameters, assign each
    program its own emissions copy, and attach a Repair dispatcher so that
    detected leaks get fixed during the simulation.
    """

    logging.info("[initialize_ldar_programs] Initializing LDAR programs")

    # 1) Verify gas field emissions are present
    if not (hasattr(gas_field, 'emissions') and hasattr(gas_field.emissions, 'emissions')):
        raise ValueError("Gas field has no emissions DataFrame")
    logging.info(f"[initialize_ldar_programs] Gas field has {len(gas_field.emissions.emissions)} emissions")

    # 2) Load LDAR technology definitions
    ldar_dir = os.path.join(os.path.dirname(params_file), "ldar_techs")
    if not os.path.isdir(ldar_dir):
        raise FileNotFoundError(f"LDAR tech dir not found: {ldar_dir}")
    logging.info(f"[initialize_ldar_programs] Using LDAR tech directory: {ldar_dir}")
    ldar_files = [os.path.join(ldar_dir, f) for f in os.listdir(ldar_dir) if f.endswith('.json')]

    # 3) Read program names from Excel
    prog_df = pd.read_excel(params_file, sheet_name='LDAR_Programs')
    program_names = prog_df.program_name.values
    logging.info(f"[initialize_ldar_programs] Configured LDAR programs: {program_names}")

    ldar_programs = {}

    for program_name in program_names:
        gas_field_copy = deepcopy(gas_field)

        # # Debugging only!
        # # ADD THIS BLOCK RIGHT HERE:
        # logging.critical(f"[initialize_ldar_programs] Created gas_field_copy for {program_name}")
        # logging.critical(
        #     f"[initialize_ldar_programs] gas_field_copy.emissions ID = {id(gas_field_copy.emissions.emissions)}")
        # for site_name, site_data in gas_field_copy.sites.items():
        #     site_df_id = id(site_data["parameters"].emissions_df)
        #     logging.critical(f"[initialize_ldar_programs] {program_name} → {site_name} site_df ID = {site_df_id}")
        # # Debugging only!

        initializer = LDARProgramInitializer(
            techs_file=params_file,
            json_techs_files=ldar_files,
            t_obj=time_obj,
            g_obj=gas_field_copy,
            programs_selection=[program_name],  # One at a time
            time_steps_per_day=time_steps_per_day,
            total_time_steps=time_obj.n_timesteps,
            sitedict=gas_field_copy.sites,
            mc_num=mc_num
        )
        program_dict = initializer.ldar_progs(mc_num=mc_num)
        # ldar_programs[program_name] = program_dict[program_name]

        if "null" in program_name.lower():
            from DetectionModules.ldar_program import NullProgram
            null_prog = program_dict[program_name]
            ldar_programs[program_name] = NullProgram(
                gas_field_copy,
                tech_dict=null_prog.tech_dict,
                emissions=null_prog.emissions
            )
            ldar_programs[program_name].is_null_program = True
            ldar_programs[program_name].time = time_obj
            logging.info(f"[initialize_ldar_programs] Assigned NullProgram class to '{program_name}'")
        else:
            ldar_programs[program_name] = program_dict[program_name]

        # # Added
        logging.critical(f"[DEBUG] Program '{program_name}' assigned class: {type(ldar_programs[program_name]).__name__}")
        logging.critical(f"[DEBUG] Has is_null_program: {getattr(ldar_programs[program_name], 'is_null_program', 'MISSING')}")
        # # Added

    logger = logging.getLogger(__name__)

    for prog_name, prog in ldar_programs.items():
        logger.warning(f"[🧪 VERIFY] Program: {prog_name}")
        logger.warning(f"[🧪 VERIFY] → prog.gas_field id = {id(prog.gas_field)}")
        logger.warning(f"[🧪 VERIFY] → prog.gas_field.sites id = {id(prog.gas_field.sites)}")
        logger.warning(f"[🧪 VERIFY] → prog.gas_field.emissions id = {id(prog.gas_field.emissions)}")
        logger.warning(
            f"[🧪 VERIFY] → prog.gas_field.emissions.emissions (df) id = {id(prog.gas_field.emissions.emissions)}")

    logging.info(f"[initialize_ldar_programs] Programs initialized: {list(ldar_programs.keys())}")

    # NEW: Add diagnostic to map technologies to their repair objects
    repair_objects = {}  # Dictionary to track repair objects by ID

    for prog_name, prog in ldar_programs.items():
        # emissions_df = prog.gas_field.emissions.emissions
        # prog.emissions = prog.gas_field.emissions

        prog.emissions_timeseries = []
        prog.vents_timeseries = []

        # Map technologies to their repair objects
        if hasattr(prog, 'tech_dict'):
            logger.warning(f"[initialize_ldar_programs] 🔍 Program '{prog_name}' technologies and repair objects:")

            for tech_name, tech_obj in prog.tech_dict.items():
                if hasattr(tech_obj, 'dispatch_object') and tech_obj.dispatch_object is not None:
                    # Create a new deep copy of the repair object
                    logger.info(
                        f"[initialize_ldar_programs] Using existing repair object for {tech_name}, ID: {id(tech_obj.dispatch_object)}")

                    if not hasattr(tech_obj.dispatch_object, 'gas_field') or tech_obj.dispatch_object.gas_field is None:
                        logger.info(f"[initialize_ldar_programs] Setting gas_field on {tech_name}'s dispatch object")
                        # tech_obj.dispatch_object.gas_field = gas_field
                        tech_obj.dispatch_object.gas_field = prog.gas_field

                        # Always assign emissions explicitly to avoid stale references
                        tech_obj.dispatch_object.emissions = prog.gas_field.emissions
                        logger.debug(
                            f"[initialize_ldar_programs] 🔗 (OVERWRITE) Assigned emissions to dispatch object for tech {tech_name}")

                        # Log to confirm gas_field is now set
                        has_gf = hasattr(tech_obj.dispatch_object,
                                         'gas_field') and tech_obj.dispatch_object.gas_field is not None
                        logger.info(f"[initialize_ldar_programs] Dispatch object now has gas_field: {has_gf}")

                    # NEW: Collect repair object info
                    repair_obj = tech_obj.dispatch_object
                    repair_id = id(repair_obj)
                    repair_delay = getattr(repair_obj, 'repair_delay', 'unknown')
                    repair_name = getattr(repair_obj, 'name', 'unnamed')

                    logger.warning(f"[initialize_ldar_programs] 🔧 Technology '{tech_name}' uses repair:")
                    logger.warning(f"[initialize_ldar_programs]    - ID: {repair_id}")
                    logger.warning(f"[initialize_ldar_programs]    - Name: {repair_name}")
                    logger.warning(f"[initialize_ldar_programs]    - Delay: {repair_delay}")

                    # Track this repair object
                    if repair_id not in repair_objects:
                        repair_objects[repair_id] = {'name': repair_name, 'delay': repair_delay, 'techs': []}

                    repair_objects[repair_id]['techs'].append((prog_name, tech_name))

                    # NEW: Add technology object to repair dispatcher's tracking list
                    if not hasattr(tech_obj.dispatch_object, 'tech_objects'):
                        tech_obj.dispatch_object.tech_objects = []

                    tech_obj.dispatch_object.tech_objects.append(tech_obj)
                    logger.info(f"[initialize_ldar_programs] Added {tech_name} to repair dispatcher's tracking list")

    # NEW: Show repair object usage summary
    logger.warning(f"[initialize_ldar_programs] 📊 REPAIR OBJECT USAGE SUMMARY:")
    for repair_id, info in repair_objects.items():
        tech_count = len(info['techs'])
        tech_list = ", ".join([f"{prog}:{tech}" for prog, tech in info['techs']])
        logger.warning(
            f"[initialize_ldar_programs] Repair ID {repair_id} (delay={info['delay']}) used by {tech_count} technologies: {tech_list}")

    # ADDITIONAL DIAGNOSTIC LOGGING: Verify repair module assignment to technologies
    for prog_name, program in ldar_programs.items():
        if hasattr(program, 'tech_dict'):
            for tech_name, tech_obj in program.tech_dict.items():
                if hasattr(tech_obj, 'dispatch_object') and tech_obj.dispatch_object is not None:
                    dispatch_name = tech_obj.dispatch_object.name if hasattr(tech_obj.dispatch_object,
                                                                             'name') else "unknown"
                    repair_delay = getattr(tech_obj.dispatch_object, 'repair_delay', "unknown")
                    logger.warning(
                        f"[initialize_ldar_programs] Tech '{tech_name}' uses repair: {dispatch_name} with delay={repair_delay}")

    # ✅ INSERT THIS BLOCK BELOW
    for prog_name, prog in ldar_programs.items():
        logger.critical(f"[🧪 FINAL CHECK] {prog_name} → prog.emissions ID = {id(prog.emissions)}")
        logger.critical(
            f"[🧪 FINAL CHECK] {prog_name} → prog.gas_field.emissions ID = {id(prog.gas_field.emissions)}")

    # 6) Return the fully configured programs
    return ldar_programs


def run_single_mc_iteration(mc_num, params_file, gas_field_dir, results_dir, time_steps_per_day, simulation_end_time,
                            return_with_id=True):
    """
    [run_single_mc_iteration] Run a single Monte Carlo iteration in parallel with all essential logic.
    Each LDAR program runs independently against the same baseline emissions.
    """
    logger = logging.getLogger(__name__)
    logger.info(f"[run_single_mc_iteration] Starting MC {mc_num}")
    try:
        # Load gas field and time object
        gas_field, time_obj = load_gas_field(gas_field_dir, mc_num)

        # --- DEBUGGING IDs ---
        logging.debug(f"[MC{mc_num}] Loaded gas_field ID: {id(gas_field)}")
        logging.debug(f"[MC{mc_num}] gas_field.emissions ID: {id(gas_field.emissions)}")
        logging.debug(f"[MC{mc_num}] gas_field.emissions.emissions ID: {id(gas_field.emissions.emissions)}")
        for site_name, site_data in gas_field.sites.items():
            site_obj = site_data["parameters"]
            logging.debug(f"[MC{mc_num}] {site_name} site object ID: {id(site_obj)}")
            if hasattr(site_obj, 'emissions_df'):
                logging.debug(f"[MC{mc_num}] {site_name} site emissions_df ID: {id(site_obj.emissions_df)}")

        # --- Reset emissions to initial state ---
        if hasattr(gas_field, 'emissions') and hasattr(gas_field.emissions, 'emissions'):
            emission_df = gas_field.emissions.emissions

            logger.info(f"[run_simulations] 🔄 Resetting all repair information to initial state")

            was_repaired = emission_df["repaired"] == True
            repaired_count_before = was_repaired.sum()
            finite_end_count_before = (emission_df["end_time"] != np.inf).sum()
            logger.debug(
                f"[BABY_STEP_2] BEFORE reset → repaired: {repaired_count_before}, finite_end_time: {finite_end_count_before}"
            )

            # Reset
            emission_df["repaired"] = False
            emission_df.loc[was_repaired, "end_time"] = np.inf
            emission_df["end_time"] = emission_df["end_time"].fillna(np.inf)

            repaired_count_after = (emission_df["repaired"] == True).sum()
            finite_end_count_after = (emission_df["end_time"] != np.inf).sum()
            logger.debug(
                f"[BABY_STEP_2] AFTER reset → repaired: {repaired_count_after}, finite_end_time: {finite_end_count_after}"
            )

        # Freeze the gas field baseline
        frozen_gas_field = deepcopy(gas_field)
        logging.debug(
            f"[DEBUG_FROZEN] Created frozen_gas_field with {frozen_gas_field.emissions.emissions['repaired'].sum()} repaired emissions"
        )

        logger.debug(f"[run_single_mc_iteration] About to call initialize_ldar_programs for MC {mc_num}")

        # Initialize LDAR programs
        ldar_programs = initialize_ldar_programs(
            params_file,
            frozen_gas_field,
            time_obj,
            time_steps_per_day=time_steps_per_day,
            mc_num=mc_num
        )

        logger.debug(f"[run_single_mc_iteration] Finished initialize_ldar_programs for MC {mc_num}")

        # --- Assign independent emissions objects ---
        for prog_name, prog in ldar_programs.items():
            if prog_name.lower().endswith("null") or getattr(prog, "is_null_program", False):
                # Null program always gets the frozen baseline
                prog.emissions = frozen_gas_field.emissions
                prog.gas_field.emissions = frozen_gas_field.emissions
                logging.warning(f"[run_single_mc_iteration] Linked frozen emissions to NULL program: {prog_name}")
            else:
                # Each sensor program gets its own independent copy
                prog.emissions = deepcopy(frozen_gas_field.emissions)
                prog.gas_field.emissions = deepcopy(frozen_gas_field.emissions)
                logging.warning(
                    f"[run_single_mc_iteration] Created fresh emissions copy for SENSOR program: {prog_name}"
                )

            # Force site objects to use updated gas field
            for site_key, site_entry in prog.gas_field.sites.items():
                site_obj = site_entry["parameters"]
                if hasattr(site_obj, '_gas_field'):
                    site_obj._gas_field = prog.gas_field
                if hasattr(site_obj, '_emissions_df'):
                    delattr(site_obj, '_emissions_df')

            # Patch repair dispatchers
            if hasattr(prog, "tech_dict"):
                for tech_obj in prog.tech_dict.values():
                    if hasattr(tech_obj, "dispatch_object") and tech_obj.dispatch_object:
                        tech_obj.dispatch_object.emissions = prog.emissions

        # --- Run simulation ---
        result = run_single_simulation(time_obj, gas_field, ldar_programs, mc_num, results_dir)

        # --- Post-simulation check ---
        logger.debug("=== POST-SIMULATION EMISSIONS CHECK ===")
        for prog_name, prog in ldar_programs.items():
            if hasattr(prog, 'gas_field') and hasattr(prog.gas_field, 'emissions'):
                df = prog.gas_field.emissions.emissions
                repaired_count = (df['repaired'] == True).sum()
                logger.debug(f"{prog_name}: DataFrame ID = {id(df)}, Repaired = {repaired_count}")
                sample_repair_times = df[df['repaired'] == True]['end_time'].head(3).tolist()
                logger.debug(f"{prog_name}: Sample repair times = {sample_repair_times}")

        # --- Skip merge (keep configs independent) ---
        logger.debug("[run_single_mc_iteration] Skipping merge step — configs remain independent")

        # --- Save updated gas fields ---
        for prog_name in result:
            simresult_path = os.path.join(results_dir, "SimResults", f"{prog_name}_MC{mc_num}")
            os.makedirs(simresult_path, exist_ok=True)
            updated_gf_path = os.path.join(simresult_path, "gas_field.pkl")

            if prog_name.lower().endswith("null") or getattr(ldar_programs[prog_name], "is_null_program", False):
                repaired_count = frozen_gas_field.emissions.emissions['repaired'].sum()
                logging.debug(
                    f"[DEBUG_SAVE] {prog_name} saving frozen_gas_field with {repaired_count} repaired emissions"
                )
                with open(updated_gf_path, "wb") as f:
                    pickle.dump(frozen_gas_field, f)
            else:
                repaired_count = ldar_programs[prog_name].gas_field.emissions.emissions['repaired'].sum()
                logging.debug(
                    f"[DEBUG_SAVE] {prog_name} saving program_gas_field with {repaired_count} repaired emissions"
                )
                with open(updated_gf_path, "wb") as f:
                    pickle.dump(ldar_programs[prog_name].gas_field, f)

            logging.info(f"[run_single_mc_iteration] Saved gas field to: {updated_gf_path}")

            # Save results.pkl
            results_path = os.path.join(simresult_path, "results.pkl")
            with open(results_path, "wb") as f:
                pickle.dump(result[prog_name], f)
            logging.info(f"[run_single_mc_iteration] Saved results to: {results_path}")

        # --- Flush sensor contributions ---
        for prog_name, prog in ldar_programs.items():
            if hasattr(prog, "finalize_sensor_contributions"):
                logger.info(f"[run_single_mc_iteration] Flushing remaining sensor contributions for {prog_name}")
                prog.finalize_sensor_contributions()

        logger.info(f"[run_single_mc_iteration] Completed MC {mc_num}")

        if return_with_id:
            return mc_num, result
        else:
            return result

    except Exception as e:
        logger.error(f"[run_single_mc_iteration] Failed MC {mc_num}: {e}")
        logger.error(f"Full traceback: {traceback.format_exc()}")
        if return_with_id:
            return mc_num, None
        else:
            return None


# Commented 09/25/2025 AT 12:18 PM
# def run_single_mc_iteration(mc_num, params_file, gas_field_dir, results_dir, time_steps_per_day, simulation_end_time,
#                             return_with_id=True):
#     """
#     [run_single_mc_iteration] Run a single Monte Carlo iteration in parallel with all essential logic.
#     """
#     logger = logging.getLogger(__name__)
#     logger.info(f"[run_single_mc_iteration] Starting MC {mc_num}")
#     try:
#         # Load gas field and time object
#         gas_field, time_obj = load_gas_field(gas_field_dir, mc_num)
#
#         # Added for debugging only!
#         # ADD THIS DEBUGGING BLOCK RIGHT HERE:
#         logging.debug(f"[MC{mc_num}] Loaded gas_field ID: {id(gas_field)}")
#         logging.debug(f"[MC{mc_num}] gas_field.emissions ID: {id(gas_field.emissions)}")
#         logging.debug(f"[MC{mc_num}] gas_field.emissions.emissions ID: {id(gas_field.emissions.emissions)}")
#         for site_name, site_data in gas_field.sites.items():
#             site_obj = site_data["parameters"]
#             logging.debug(f"[MC{mc_num}] {site_name} site object ID: {id(site_obj)}")
#             if hasattr(site_obj, 'emissions_df'):
#                 logging.debug(f"[MC{mc_num}] {site_name} site emissions_df ID: {id(site_obj.emissions_df)}")
#         # Added for debugging only!
#
#         # Replaced
#         # Reset emissions to initial state (ESSENTIAL)
#         if hasattr(gas_field, 'emissions') and hasattr(gas_field.emissions, 'emissions'):
#             emission_df = gas_field.emissions.emissions  # ✅ You were missing this!
#
#             logging.info(f"[run_simulations] 🔄 Resetting all repair information to initial state")
#
#             # ✅ STEP 1: Track which emissions were previously repaired
#             was_repaired = emission_df["repaired"] == True
#
#             # ✅ STEP 2: Log BEFORE resetting
#             repaired_count_before = was_repaired.sum()
#             finite_end_count_before = (emission_df["end_time"] != np.inf).sum()
#             logger.debug(
#                 f"[BABY_STEP_2] BEFORE reset → repaired: {repaired_count_before}, finite_end_time: {finite_end_count_before}")
#
#             # ✅ STEP 3: Reset repaired status
#             emission_df["repaired"] = False
#
#             # ✅ STEP 4: Only reset end_time for repaired rows (not episodic ones!)
#             emission_df.loc[was_repaired, "end_time"] = np.inf
#
#             # ✅ STEP 5 (optional): Fill NaNs if they exist
#             emission_df["end_time"] = emission_df["end_time"].fillna(np.inf)
#
#             # ✅ STEP 6: Log AFTER resetting
#             repaired_count_after = (emission_df["repaired"] == True).sum()
#             finite_end_count_after = (emission_df["end_time"] != np.inf).sum()
#             logger.debug(
#                 f"[BABY_STEP_2] AFTER reset → repaired: {repaired_count_after}, finite_end_time: {finite_end_count_after}")
#
#         # Replaced
#         # # Commented 09/25/2025 AT 8:01 AM
#         # # Reset emissions to initial state (ESSENTIAL)
#         # if hasattr(gas_field, 'emissions') and hasattr(gas_field.emissions, 'emissions'):
#         #     emission_df = gas_field.emissions.emissions
#         #
#         #     # starts here
#         #     # replacement 1
#         #     # logging.info(f"[run_single_mc_iteration] Resetting repair information for MC {mc_num}")
#         #     # emission_df['repaired'] = False
#         #     # emission_df['end_time'] = np.inf
#         #     # replacement 1
#         #     # IMPORTANT: Reset all repair information before simulation
#         #     logging.info(f"[run_simulations] 🔄 Resetting all repair information to initial state")
#         #
#         #     # BABY STEP 2: Log what we're resetting FROM
#         #     repaired_count_before = (emission_df['repaired'] == True).sum()
#         #     finite_end_count_before = (emission_df['end_time'] != np.inf).sum()
#         #     logger.debug(
#         #         f"[BABY_STEP_2] BEFORE reset → repaired: {repaired_count_before}, finite_end_time: {finite_end_count_before}")
#         #
#         #     emission_df['repaired'] = False
#         #     emission_df['end_time'] = np.inf
#         #
#         #     # BABY STEP 2: Confirm reset worked
#         #     repaired_count_after = (emission_df['repaired'] == True).sum()
#         #     finite_end_count_after = (emission_df['end_time'] != np.inf).sum()
#         #     logger.debug(
#         #         f"[BABY_STEP_2] AFTER reset → repaired: {repaired_count_after}, finite_end_time: {finite_end_count_after}")
#         #     # replacement 1
#         #     # ends here
#         # # Commented 09/25/2025 AT 8:01 AM
#
#         frozen_gas_field = deepcopy(gas_field)
#         logging.debug(
#             f"[DEBUG_FROZEN] Created frozen_gas_field with {frozen_gas_field.emissions.emissions['repaired'].sum()} repaired emissions")
#
#         # Add this RIGHT BEFORE the initialize_ldar_programs call:
#         logger.debug(f"[run_single_mc_iteration] About to call initialize_ldar_programs for MC {mc_num}")
#
#         # Initialize LDAR programs
#         ldar_programs = initialize_ldar_programs(
#             params_file,
#             frozen_gas_field,
#             time_obj,
#             time_steps_per_day=time_steps_per_day,
#             mc_num=mc_num
#         )
#
#         # Add this RIGHT AFTER:
#         logger.debug(f"[run_single_mc_iteration] Finished initialize_ldar_programs for MC {mc_num}")
#
#         # ESSENTIAL: Sync emissions object across all LDAR programs
#         # shared_emissions = frozen_gas_field.emissions
#         shared_emissions = deepcopy(frozen_gas_field.emissions)
#         logging.debug(
#             f"[DEBUG_SHARED] Created shared_emissions, frozen_gas_field now has {frozen_gas_field.emissions.emissions['repaired'].sum()} repaired")
#
#
#         # Start here..
#         # FIXED: Each program gets its own independent copy
#         for prog_name, prog in ldar_programs.items():
#             if prog_name.lower().endswith("null") or getattr(prog, "is_null_program", False):
#                 # Null programs use the original frozen baseline
#                 prog.emissions = frozen_gas_field.emissions
#                 prog.gas_field.emissions = frozen_gas_field.emissions
#                 logging.warning(f"[run_single_mc_iteration] Linked frozen emissions to NULL program: {prog_name}")
#             else:
#                 # Each sensor program gets its own fresh copy
#                 prog.emissions = deepcopy(frozen_gas_field.emissions)
#                 prog.gas_field.emissions = deepcopy(frozen_gas_field.emissions)
#                 logging.warning(
#                     f"[run_single_mc_iteration] Created fresh emissions copy for SENSOR program: {prog_name}")
#
#             # Force site objects to use updated gas field
#             for site_key, site_entry in prog.gas_field.sites.items():
#                 site_obj = site_entry["parameters"]
#                 if hasattr(site_obj, '_gas_field'):
#                     site_obj._gas_field = prog.gas_field
#                 if hasattr(site_obj, '_emissions_df'):
#                     delattr(site_obj, '_emissions_df')
#
#             # ESSENTIAL: Patch repair dispatchers to use program's own emissions
#             if hasattr(prog, "tech_dict"):
#                 for tech_obj in prog.tech_dict.values():
#                     if hasattr(tech_obj, "dispatch_object") and tech_obj.dispatch_object:
#                         tech_obj.dispatch_object.emissions = prog.emissions  # ← Use prog.emissions, not shared_emissions
#         # Stop here...
#
#         # Do not delete yet! This works for one LDAR Program without causing issues but it is a problem when
#         # you use this multiple sensor deployment configuration in a single run
#         # Start here...
#         # for prog_name, prog in ldar_programs.items():
#         #     if prog_name.lower().endswith("null") or getattr(prog, "is_null_program", False):
#         #         prog.emissions = shared_emissions
#         #         prog.gas_field.emissions = shared_emissions
#         #         logging.warning(f"[run_single_mc_iteration] Linked shared emissions to NULL program: {prog_name}")
#         #     else:
#         #         # ADD THIS ELSE BLOCK:
#         #         prog.emissions = shared_emissions
#         #         prog.gas_field.emissions = shared_emissions
#         #         logging.warning(f"[run_single_mc_iteration] Linked shared emissions to SENSOR program: {prog_name}")
#
#             # # Force site objects to use updated gas field
#             # for site_key, site_entry in prog.gas_field.sites.items():
#             #     site_obj = site_entry["parameters"]
#             #     if hasattr(site_obj, '_gas_field'):
#             #         site_obj._gas_field = prog.gas_field
#             #     if hasattr(site_obj, '_emissions_df'):
#             #         delattr(site_obj, '_emissions_df')
#             #
#             # # ESSENTIAL: Patch repair dispatchers
#             # if hasattr(prog, "tech_dict"):
#             #     for tech_obj in prog.tech_dict.values():
#             #         if hasattr(tech_obj, "dispatch_object") and tech_obj.dispatch_object:
#             #             tech_obj.dispatch_object.emissions = shared_emissions
#         # Stop here...
#
#         # Run simulation
#         result = run_single_simulation(time_obj, gas_field, ldar_programs, mc_num, results_dir)
#
#         # Added here
#         # ADD THIS BLOCK RIGHT HERE (after line 117):
#         logger.debug("=== POST-SIMULATION EMISSIONS CHECK ===")
#         for prog_name, prog in ldar_programs.items():
#             if hasattr(prog, 'gas_field') and hasattr(prog.gas_field, 'emissions'):
#                 df = prog.gas_field.emissions.emissions
#                 repaired_count = (df['repaired'] == True).sum()
#                 logger.debug(f"{prog_name}: DataFrame ID = {id(df)}, Repaired = {repaired_count}")
#
#                 # Check if DataFrames are actually different
#                 sample_repair_times = df[df['repaired'] == True]['end_time'].head(3).tolist()
#                 logger.debug(f"{prog_name}: Sample repair times = {sample_repair_times}")
#         # Added here
#
#         # debugging starts here
#         # BABY STEP 3: Check what changed during simulation
#         for prog_name, prog in ldar_programs.items():
#             if hasattr(prog, 'gas_field') and hasattr(prog.gas_field, 'emissions'):
#                 sim_df = prog.gas_field.emissions.emissions
#                 repaired_count_post = (sim_df['repaired'] == True).sum()
#                 finite_end_count_post = (sim_df['end_time'] != np.inf).sum()
#                 logger.debug(
#                     f"[BABY_STEP_3] {prog_name} POST-simulation → repaired: {repaired_count_post}, finite_end_time: {finite_end_count_post}")
#         # debugging ends here
#
#         # Added 09/25/2025 AT 8:55 AM
#         # === MERGE SENSOR REPAIRS BACK INTO MASTER ===
#         master_df = frozen_gas_field.emissions.emissions
#
#         for prog_name, prog in ldar_programs.items():
#             if not (prog_name.lower().endswith("null") or getattr(prog, "is_null_program", False)):
#                 # Only merge if this program has an emissions object with a DataFrame
#                 if hasattr(prog, "emissions") and hasattr(prog.emissions, "emissions"):
#                     sensor_df = prog.emissions.emissions
#                     repaired_mask = sensor_df["repaired"] == True
#                     if repaired_mask.any():
#                         master_df.loc[repaired_mask, ["repaired", "end_time"]] = \
#                             sensor_df.loc[repaired_mask, ["repaired", "end_time"]]
#                         logger.debug(f"[MERGE] {prog_name}: merged {repaired_mask.sum()} repairs back to master")
#                 else:
#                     logger.debug(f"[MERGE] Skipped {prog_name} (no emissions DataFrame)")
#
#         # # === MERGE SENSOR REPAIRS BACK INTO MASTER ===
#         # master_df = frozen_gas_field.emissions.emissions
#         #
#         # for prog_name, prog in ldar_programs.items():
#         #     if not (prog_name.lower().endswith("null") or getattr(prog, "is_null_program", False)):
#         #         sensor_df = prog.emissions.emissions
#         #         repaired_mask = sensor_df["repaired"] == True
#         #         if repaired_mask.any():
#         #             master_df.loc[repaired_mask, ["repaired", "end_time"]] = \
#         #                 sensor_df.loc[repaired_mask, ["repaired", "end_time"]]
#         #             logger.debug(f"[MERGE] {prog_name}: merged {repaired_mask.sum()} repairs back to master")
#
#         # Added 09/25/2025 AT 8:55 AM
#
#         # ESSENTIAL: Save updated gas fields
#         for prog_name in result:
#             simresult_path = os.path.join(results_dir, "SimResults", f"{prog_name}_MC{mc_num}")
#             os.makedirs(simresult_path, exist_ok=True)
#             updated_gf_path = os.path.join(simresult_path, "gas_field.pkl")
#
#             # Added
#             logging.debug(
#                 f"[DEBUG_SAVE] Saving {prog_name}: is_null={getattr(ldar_programs[prog_name], 'is_null_program', False)}, will_save={'frozen_gas_field' if (prog_name.lower().endswith('null') or getattr(ldar_programs[prog_name], 'is_null_program', False)) else 'program_gas_field'}")
#
#             # Added
#             # ADD THESE 4 NEW LINES:
#             if prog_name.lower().endswith("null") or getattr(ldar_programs[prog_name], "is_null_program", False):
#
#                 # logging.critical(
#                 #     f"[DEBUG_CONTAMINATION] Before saving NULL: frozen_gas_field ID={id(frozen_gas_field.emissions.emissions)}, shared_emissions ID={id(shared_emissions.emissions)}")
#                 logging.debug(
#                     f"[DEBUG_CONTAMINATION] Before saving NULL: frozen_gas_field ID={id(frozen_gas_field.emissions.emissions)}")
#
#                 repaired_count = frozen_gas_field.emissions.emissions['repaired'].sum()
#                 logging.debug(
#                     f"[DEBUG_SAVE] {prog_name} saving frozen_gas_field with {repaired_count} repaired emissions")
#             # else:
#             #     repaired_count = ldar_programs[prog_name].gas_field.emissions.emissions['repaired'].sum()
#             #     logging.critical(
#             #         f"[DEBUG_SAVE] {prog_name} saving program_gas_field with {repaired_count} repaired emissions")
#             # # Added
#
#             else:
#                 logging.debug(
#                     f"[DEBUG_SENSOR_IDS] SENSOR program gas_field emissions ID: {id(ldar_programs[prog_name].gas_field.emissions.emissions)}")
#                 logging.debug(
#                     f"[DEBUG_SENSOR_IDS] SENSOR program tech repairs happening to ID: {id(ldar_programs[prog_name].tech_dict[list(ldar_programs[prog_name].tech_dict.keys())[0]].dispatch_object.emissions.emissions) if hasattr(ldar_programs[prog_name], 'tech_dict') and ldar_programs[prog_name].tech_dict else 'NO_TECH_DICT'}")
#                 repaired_count = ldar_programs[prog_name].gas_field.emissions.emissions['repaired'].sum()
#                 logging.debug(
#                     f"[DEBUG_SAVE] {prog_name} saving program_gas_field with {repaired_count} repaired emissions")
#
#             # Added
#
#             with open(updated_gf_path, "wb") as f:
#                 if prog_name.lower().endswith("null") or getattr(ldar_programs[prog_name], "is_null_program", False):
#                     pickle.dump(frozen_gas_field, f)
#                 else:
#                     pickle.dump(ldar_programs[prog_name].gas_field, f)
#
#             logging.info(f"[run_single_mc_iteration] Saved gas field to: {updated_gf_path}")
#
#             # Added
#             # ADD THIS NEW BLOCK RIGHT HERE:
#             # Save the results.pkl file
#             results_path = os.path.join(simresult_path, "results.pkl")
#             with open(results_path, "wb") as f:
#                 pickle.dump(result[prog_name], f)
#             logging.info(f"[run_single_mc_iteration] Saved results to: {results_path}")
#             # Added
#
#         # Added
#         # === Final flush of sensor contributions for this MC ===
#         for prog_name, prog in ldar_programs.items():
#             if hasattr(prog, "finalize_sensor_contributions"):
#                 logger.info(f"[run_single_mc_iteration] Flushing remaining sensor contributions for {prog_name}")
#                 prog.finalize_sensor_contributions()
#
#         # Added
#
#         logger.info(f"[run_single_mc_iteration] Completed MC {mc_num}")
#         # return mc_num, result
#         if return_with_id:
#             return mc_num, result
#         else:
#             return result
#     except Exception as e:
#         # logger.error(f"[run_single_mc_iteration] Failed MC {mc_num}: {e}")
#         logger.error(f"[run_single_mc_iteration] Failed MC {mc_num}: {e}")
#         logger.error(f"Full traceback: {traceback.format_exc()}")
#         # return mc_num, None
#         if return_with_id:
#             return mc_num, None
#         else:
#             return None  # ✅ This avoids tuple returns in sequential runs


# Added 09/19/2025 AT 3:46 AM.
# This version of the run_single_simulation method has been added because
# it does not generated the CSV files in the PostSimulationDebugAndAnalysis folder
def run_single_simulation(time_obj, gas_field, ldar_programs, mc_num, results_dir):
    """
    Run a single simulation with the specified parameters.

    Args:
        time_obj (object): Time object
        gas_field (object): Gas field object
        ldar_programs (dict): Dictionary of LDAR programs
        mc_num (int): Monte Carlo iteration number
        results_dir (str): Directory to store results

    Returns:
        dict: Simulation results
    """
    logger.debug(f"[TIME_DEBUG] time_obj.n_timesteps = {time_obj.n_timesteps}")
    logging.info(f"[run_single_simulation] Starting simulation for Monte Carlo iteration {mc_num}")

    # 🔍 DIAGNOSTIC: Check emission start times for site_1
    try:
        site_1_df = gas_field.sitedict["site_1"]["parameters"].emissions_df
        logging.warning("[check_emissions] 🔍 Sample emission data for site_1:")
        logging.warning(site_1_df[["start_time", "end_time", "flux"]].head(10))
    except Exception as e:
        logging.error(f"[check_emissions] ❌ Failed to inspect site_1 emissions: {e}")

    # Create the scenario object
    scenario = Scenario(
        time=time_obj,
        gas_field=gas_field,
        ldar_program_dict=ldar_programs,
        mc_num=mc_num
    )

    logging.info(
        f"[run_single_simulation] Time settings: n_timesteps={time_obj.n_timesteps}, "
        f"resolution={time_obj.time_resolution}, delta_t={time_obj.delta_t}"
    )

    start_time = time.time()

    results = scenario.run_parallel(
        dir_out=results_dir,
        display_status=False,
        save_method='object'
    )

    elapsed_time = time.time() - start_time
    logging.info(f"[run_single_simulation] Completed simulation {mc_num} in {elapsed_time:.2f} seconds")

    # === ✅ Embed emissions in results for downstream component analysis ===
    for prog_name, program in ldar_programs.items():
        if hasattr(program, "emissions") and hasattr(program.emissions, "emissions"):
            if hasattr(results[prog_name], "__dict__"):
                em_df = program.emissions.emissions.copy()

                # Add comp_key if not present
                if 'comp_key' not in em_df.columns and \
                   'equipment_name' in em_df.columns and \
                   'comp_name' in em_df.columns:
                    em_df['comp_key'] = em_df.apply(
                        lambda row: f"{row['equipment_name']}_{row['comp_name']}_{row['comp_index']}", axis=1
                    )

                # Drop any rows that still don't have comp_key
                em_df = em_df.dropna(subset=['comp_key'])

                # Embed
                setattr(results[prog_name], "emissions", em_df.to_dict(orient="records"))
                logging.info(
                    f"[run_single_simulation] ✅ Embedded emissions for '{prog_name}' with {len(em_df)} entries"
                )

    # === ✅ Embed LDARProgram object into results for temporal coverage extraction ===
    for prog_name, program in ldar_programs.items():
        if prog_name in results:
            if hasattr(results[prog_name], "__dict__"):
                setattr(results[prog_name], "ldar_program_object", program)
            else:
                results[prog_name]["ldar_program_object"] = program

            logging.info(f"[run_single_simulation] Embedded LDARProgram object into results for program '{prog_name}'")

    # === ⚡️ Write batch debug data (CSV) only if write_outputs=True ===
    for prog_name, program in ldar_programs.items():
        if hasattr(program, 'tech_dict'):
            for tech_obj in program.tech_dict.values():
                if getattr(tech_obj, "write_outputs", False):
                    if hasattr(tech_obj, 'write_batch_debug_data'):
                        tech_obj.write_batch_debug_data()
                        tech_obj.clear_debug_data()  # Free memory
                else:
                    logger.info(
                        f"[run_single_simulation] ⏩ Skipped debug CSVs for {prog_name} (write_outputs=False)"
                    )

    return results

def process_results(results, results_dir, mc_range):
    """
    Save raw simulation results to JSON files.

    Args:
        results (dict): Dictionary of simulation results
        results_dir (str): Directory to store results
        mc_range (str): String indicating the Monte Carlo range
    """
    logging.info(f"[process_results] Saving results for Monte Carlo range {mc_range}")

    if not results:
        logging.warning("[process_results] No results to process")
        return

    logging.info(f"[process_results] Results contains {len(results)} Monte Carlo runs")

    # Create output directory
    store_loc = os.path.join(results_dir, "sim_results")
    os.makedirs(store_loc, exist_ok=True)

    for mc_num, mc_results in results.items():
        for prog_name, prog_result in mc_results.items():
            emissions_data = getattr(prog_result, 'emissions_timeseries', [])
            vents_data = getattr(prog_result, 'vents_timeseries', [])

            emissions_ts = np.array(emissions_data) * 60
            vents_ts = np.array(vents_data) * 60

            json_results = {
                'emissions_timeseries': emissions_ts.tolist(),
                'vents_timeseries': vents_ts.tolist(),
                'metadata': {
                    'program_name': prog_name,
                    'units': {
                        'emissions_timeseries': 'g/minute',
                        'vents_timeseries': 'g/minute'
                    }
                }
            }

            result_file = os.path.join(store_loc, f"{prog_name}_results_MC{mc_num}.json")
            logging.info(f"[process_results] Saving results for program '{prog_name}' to {result_file}")

            with open(result_file, "w") as f:
                json.dump(json_results, f, indent=2)

    logging.info(f"[process_results] Finished saving results for all programs")



# # ================================
# # run_simulations (SEQUENTIAL)
# # ================================
# Added 09/18/2025 AT 8:04 PM
# # This version runs simulations one after another (no multiprocessing).
# # Safer for debugging, more verbose (includes diagnostics),
# # but much slower for large Monte Carlo ranges.
# def run_simulations(params_file, lo_range, hi_range, gas_field_dir=None, results_dir=None, max_workers=None):
#     logging.info(f"[run_simulations - SEQUENTIAL] Starting simulations for Monte Carlo range {lo_range}-{hi_range}")
#
#     if gas_field_dir is None:
#         gas_field_dir = os.path.join(os.path.dirname(params_file), "gasfield_objects")
#     if results_dir is None:
#         results_dir = os.path.join(os.path.dirname(params_file), "untracked_results")
#     os.makedirs(results_dir, exist_ok=True)
#
#     gas_field, time_obj = load_gas_field(gas_field_dir, lo_range)
#     time_steps_per_day = int(1 / time_obj.delta_t)
#     simulation_end_time = getattr(time_obj, 'end_time', None)
#     del gas_field, time_obj
#
#     results_dict = {}
#     start_time = time.perf_counter()
#
#     # Run Monte Carlo iterations sequentially
#     for mc_num in range(lo_range, hi_range + 1):
#         logging.info(f"[run_simulations - SEQUENTIAL] Starting MC {mc_num}")
#         try:
#             result = run_single_mc_iteration(
#                 mc_num, params_file, gas_field_dir, results_dir,
#                 time_steps_per_day, simulation_end_time, return_with_id=False
#             )
#             if result is not None:
#                 results_dict[mc_num] = result
#                 logging.info(f"[run_simulations - SEQUENTIAL] ✅ Collected results for MC {mc_num}")
#             else:
#                 logging.error(f"[run_simulations - SEQUENTIAL] ❌ MC {mc_num} returned None")
#         except Exception as e:
#             logging.error(f"[run_simulations - SEQUENTIAL] ❌ Failed MC {mc_num}: {e}")
#
#     end_time = time.perf_counter()
#     logging.info(f"[run_simulations - SEQUENTIAL] ⏱ Total wall time = {end_time - start_time:.2f} sec")
#     logging.info(f"[run_simulations - SEQUENTIAL] All sequential simulations completed")
#
#     mc_range = f"_{lo_range}-{hi_range}"
#     process_results(results_dict, results_dir, mc_range)
#
#     return results_dict


# ================================
# run_simulations (PARALLEL)
# ================================
# Added 09/18/2025 AT 8:04 PM
# This version runs simulations in parallel using ProcessPoolExecutor.
# Much faster for large Monte Carlo ranges, but harder to debug.
# Disable if you hit multiprocessing / pickling issues.


def run_simulations(params_file, lo_range, hi_range, gas_field_dir=None, results_dir=None, max_workers=None):
    logging.info(f"[run_simulations - PARALLEL] Starting simulations for Monte Carlo range {lo_range}-{hi_range}")

    if gas_field_dir is None:
        gas_field_dir = os.path.join(os.path.dirname(params_file), "gasfield_objects")
    if results_dir is None:
        results_dir = os.path.join(os.path.dirname(params_file), "untracked_results")
    os.makedirs(results_dir, exist_ok=True)

    gas_field, time_obj = load_gas_field(gas_field_dir, lo_range)
    time_steps_per_day = int(1 / time_obj.delta_t)
    simulation_end_time = getattr(time_obj, 'end_time', None)
    del gas_field, time_obj

    if max_workers is None:
        max_workers = max(1, multiprocessing.cpu_count() - 1)
    logging.info(f"[run_simulations - PARALLEL] Using {max_workers} workers")

    results_dict = {}
    start_time = time.perf_counter()

    # Submit jobs in parallel
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                run_single_mc_iteration,
                mc_num, params_file, gas_field_dir, results_dir,
                time_steps_per_day, simulation_end_time, False
            ): mc_num
            for mc_num in range(lo_range, hi_range + 1)
        }

        for future in as_completed(futures):
            mc_num = futures[future]
            try:
                result = future.result()
                if result is not None:
                    results_dict[mc_num] = result
                    logging.info(f"[run_simulations - PARALLEL] ✅ Collected results for MC {mc_num}")
                else:
                    logging.error(f"[run_simulations - PARALLEL] ❌ MC {mc_num} returned None")
            except Exception as e:
                logging.error(f"[run_simulations - PARALLEL] ❌ MC {mc_num} failed: {e}")

    end_time = time.perf_counter()
    logging.info(f"[run_simulations - PARALLEL] ⏱ Total wall time = {end_time - start_time:.2f} sec")
    logging.info(f"[run_simulations - PARALLEL] All parallel simulations completed")

    mc_range = f"_{lo_range}-{hi_range}"
    process_results(results_dict, results_dir, mc_range)

    return results_dict


def main():
    """Main entry point for the script."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Run methane detection simulations")
    parser.add_argument("params_file", type=str, help="Path to parameters Excel file")
    parser.add_argument("-lr", "--lo_range", type=int, required=True,
                        help="Lower bound of Monte Carlo range")
    parser.add_argument("-hr", "--hi_range", type=int, required=True,
                        help="Upper bound of Monte Carlo range")
    parser.add_argument("-gd", "--gas_field_dir", type=str, default=None,
                        help="Directory containing gas field objects (default: ./gasfield_objects)")
    parser.add_argument("-rd", "--results_dir", type=str, default=None,
                        help="Directory to store results (default: ./untracked_results)")
    parser.add_argument("-w", "--workers", type=int, default=None,
                        help="Maximum number of worker threads")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Enable verbose logging")

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    log_dir = os.path.join(os.getcwd(), "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"simulation_run_{args.lo_range}-{args.hi_range}.log")

    setup_logging(log_level, log_file)

    # Validate arguments
    if args.lo_range > args.hi_range:
        logging.error("[main] Low range must be less than or equal to high range")
        return 1

    params_file = os.path.abspath(args.params_file)
    if not os.path.exists(params_file):
        logging.error(f"[main] Parameters file not found: {params_file}")
        return 1

    # Run simulations
    try:
        start_time = time.time()

        run_simulations(
            params_file=params_file,
            lo_range=args.lo_range,
            hi_range=args.hi_range,
            gas_field_dir=args.gas_field_dir,
            results_dir=args.results_dir,
            max_workers=args.workers
        )

        elapsed_time = time.time() - start_time
        hours, remainder = divmod(elapsed_time, 3600)
        minutes, seconds = divmod(remainder, 60)

        logging.info(f"[main] Total execution time: {int(hours)}h {int(minutes)}m {int(seconds)}s")
        return 0

    except Exception as e:
        logging.error(f"[main] Simulation failed: {e}")
        import traceback
        logging.error(f"[main] Traceback: {traceback.format_exc()}")
        return 1


if __name__ == "__main__":
    sys.exit(main())






