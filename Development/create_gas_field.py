# !/usr/bin/env python
# -*- coding: utf-8 -*-


# For Debugging Purposes
# import sys
# sys.stderr.write(f"\n🟢 [DEBUG] create_gas_field.py is running from: {__file__}\n")
# print("🟢 [DEBUG] Running create_gas_field.py from:", __file__)
# raise Exception("🧨 TEST: This file was executed!")
# For Debugging Purposes

"""
create_gas_field.py - Gas field creation module for Continuous Monitoring Systems

This module creates and stores gas field objects for CMS simulations. It handles:
- Loading parameters from configuration files
- Creating site dictionaries with equipment and components
- Setting up gas field objects with meteorological data
- Storing these objects for later use in simulations

Usage:
    python create_gas_field.py <parameter_file> -lmc <low_mc> -hmc <high_mc> [options]

Options:
    -lmc/--lo_mc: Low end of Monte Carlo range
    -hmc/--hi_mc: High end of Monte Carlo range

Author: Oladamola Amieyeofori
Date: March 2025
"""

import os
import sys
import json
import logging

import argparse
import copy
import pickle
import dill
import time
from datetime import timedelta
from collections import Counter

import pandas as pd
import numpy as np

# Add the parent directory to sys.path so Python can find your modules
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# Import CMS modules
from EmissionSimModules.infrastructure_classes import GasField
from EmissionSimModules.infrastructure_classes import Site
from EmissionSimModules.initialization_classes import SiteInitializer
from EmissionSimModules import emission_class_functions as ecf
from EmissionSimModules.simulation_classes import Time


# Configure logging
logger = logging.getLogger(__name__)


def setup_logging(level=logging.DEBUG, log_file=None):
    """Set up logging configuration for the module."""
    handlers = [logging.StreamHandler()]

    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))

    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers
    )

    logger.info("[setup_logging] Logging initialized for create_gas_field.py")



def format_time(seconds):
    """
    Format time in a human-readable format (hours, minutes, seconds).

    Args:
        seconds (float): Time in seconds

    Returns:
        str: Formatted time string
    """
    td = timedelta(seconds=seconds)
    hours, remainder = divmod(td.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if td.days > 0:
        return f"{td.days}d {hours:02d}h {minutes:02d}m {seconds:02d}s"
    elif hours > 0:
        return f"{hours:02d}h {minutes:02d}m {seconds:02d}s"
    elif minutes > 0:
        return f"{minutes:02d}m {seconds:02d}s"
    else:
        return f"{seconds:.2f}s"


def define_time_settings(args):
    """
    Defines time settings based on simulation parameters.

    Args:
        args: Arguments from the command line (e.g., time resolution, simulation duration)
    """

    logger.warning(
        f"[define_time_settings] 🛠 RAW ARGS: time_resolution={args.time_resolution}, simulation_hours={args.simulation_hours}")

    # Handle seconds parameter if provided
    if hasattr(args, 'seconds') and args.seconds is not None:
        if args.time_resolution == 'second':
            time_resolution = 'second'
            total_time_steps = args.seconds  # Direct use for seconds resolution
            logger.info(f"[define_time_settings] Setting up simulation for {args.seconds} seconds")
        else:
            # Convert to hours for other resolutions
            args.simulation_hours = args.seconds / 3600.0
            logger.info(f"[define_time_settings] Converted {args.seconds} seconds to {args.simulation_hours:.6f} hours")

    # Handle time resolution based on args.time_resolution
    if args.time_resolution == 'hour':
        time_resolution = 'hour'
        total_time_steps = args.simulation_hours
        logger.info(f"[define_time_settings] Setting up simulation for {args.simulation_hours} hours")
    elif args.time_resolution == 'minute':
        time_resolution = 'minute'
        total_time_steps = int(args.simulation_hours * 60)
        logger.info(f"[define_time_settings] Setting up simulation for {args.simulation_hours * 60} minutes")
    elif args.time_resolution == 'second':
        time_resolution = 'second'
        if not (hasattr(args, 'seconds') and args.seconds is not None):
            total_time_steps = int(args.simulation_hours * 3600)  # Convert hours to seconds
            logger.info(f"[define_time_settings] Setting up simulation for {args.simulation_hours * 3600} seconds")
        # If --seconds was provided, total_time_steps is already set above

    logger.info(f"[define_time_settings] Time resolution: {time_resolution}, total steps: {total_time_steps} time steps")

    # Create time object
    time_obj = Time(total_time_steps, time_resolution)

    logger.warning(f"[define_time_settings] ✅ Created Time object with total steps = {time_obj.n_timesteps}")

    return time_obj

# def define_time_settings(args):
#     """
#     Defines time settings based on simulation parameters.
#
#     Args:
#         args: Arguments from the command line (e.g., time resolution, simulation duration)
#     """
#
#     logger.warning(
#         f"[define_time_settings] 🛠 RAW ARGS: time_resolution={args.time_resolution}, simulation_hours={args.simulation_hours}")
#
#     ################################################################
#     # # Handle time resolution
#     # if args.time_resolution == 'hour':
#     #     time_resolution = 'hour'
#     #     total_time_steps = args.simulation_hours  # Total time steps in hours (no conversion needed for hourly resolution)
#     #     logger.info(
#     #         f"[define_time_settings] Setting up simulation for {args.simulation_hours} hours ({args.simulation_hours / 24} days)")
#     # else:
#     #     time_resolution = 'minute'
#     #     total_time_steps = int(args.simulation_hours * 60)  # Convert hours to minutes for minute resolution
#     #     logger.info(
#     #         f"[define_time_settings] Setting up simulation for {args.simulation_hours} hours ({args.simulation_hours * 60} minutes)")
#
#     # Handle seconds parameter if provided
#     if hasattr(args, 'seconds') and args.seconds is not None:
#         if args.time_resolution == 'second':
#             time_resolution = 'second'
#             total_time_steps = args.seconds  # Direct use for seconds resolution
#             logger.info(f"[define_time_settings] Setting up simulation for {args.seconds} seconds")
#         else:
#             # Convert to hours for other resolutions
#             args.simulation_hours = args.seconds / 3600.0
#             logger.info(f"[define_time_settings] Converted {args.seconds} seconds to {args.simulation_hours:.6f} hours")
#
#     # Handle time resolution
#     if args.time_resolution == 'hour':
#         time_resolution = 'hour'
#         total_time_steps = args.simulation_hours
#         logger.info(f"[define_time_settings] Setting up simulation for {args.simulation_hours} hours")
#     elif args.time_resolution == 'minute':
#         time_resolution = 'minute'
#         total_time_steps = int(args.simulation_hours * 60)
#         logger.info(f"[define_time_settings] Setting up simulation for {args.simulation_hours * 60} minutes")
#     elif args.time_resolution == 'second':
#         time_resolution = 'second'
#         if not (hasattr(args, 'seconds') and args.seconds is not None):
#             total_time_steps = int(args.simulation_hours * 3600)  # Convert hours to seconds
#             logger.info(f"[define_time_settings] Setting up simulation for {args.simulation_hours * 3600} seconds")
#     ################################################################
#
#     logger.info(
#         f"[define_time_settings] Time resolution: {time_resolution}, total steps: {total_time_steps} time steps")
#
#     # Create time object (assuming 'Time' is a class that stores time details)
#     time_obj = Time(total_time_steps, time_resolution)  # Only pass the numeric total_time_steps
#
#     logger.warning(f"[define_time_settings] ✅ Created Time object with total steps = {time_obj.n_timesteps}")
#
#     return time_obj

def define_gas_field(site_dict, time_obj, weather_dict=None):

# def define_gas_field(site_dict, time_obj, weather_file=None):
    """
    Create and return a GasField object with emissions data.

    Args:
        site_dict (dict): Dictionary of initialized Site objects with components.
        time_obj (Time): Simulation time object (defines timestep count and delta_t).
        weather_file (str, optional): Full path to weather data CSV.

    Returns:
        GasField: Fully initialized gas field object with emissions.
    """
    logger.info("[define_gas_field] Building GasField object...")
    # ✅ LOG INPUT ARGUMENTS

    # Step 1: Collect all emissions across sites
    all_emissions = []
    for site_key, site_entry in site_dict.items():
        site_obj = site_entry["parameters"]
        if hasattr(site_obj, 'emissions_df') and site_obj.emissions_df is not None and not site_obj.emissions_df.empty:
            logger.debug(f"[define_gas_field] Site {site_key} has {len(site_obj.emissions_df)} emissions")
            # Store a temporary copy of the dataframe
            temp_df = site_obj.emissions_df.copy()
            all_emissions.append(temp_df)

            # Save the site index for later reference
            try:
                site_index = int(site_key.split('_')[-1]) - 1  # Assuming site keys are like 'site_1', 'site_2', etc.
            except (ValueError, IndexError):
                logger.warning(
                    f"[define_gas_field] Could not extract site index from site key {site_key}, using site_index from emissions")
                site_index = site_obj.emissions_df['site_index'].iloc[0] if not site_obj.emissions_df.empty else 0

            # Store the site index on the site object
            site_obj._site_index = site_index

            # Debugging purposes...
            if 'large_emitter' in temp_df["comp_name"].str.lower().to_string():
                logger.critical(f"[define_gas_field] ✅ Large emitter found in emissions_df of site: {site_key}")
            else:
                logger.warning(f"[define_gas_field] ❌ No large emitters in site: {site_key} emissions")
            # Debugging purposes...

            # Remove the direct emissions_df attribute - we'll replace it with a property
            delattr(site_obj, 'emissions_df')
        else:
            logger.debug(f"[define_gas_field] Site {site_key} has no emissions")

    if not all_emissions:
        logger.warning("[define_gas_field] No emissions found across all sites")
        emissions_df = pd.DataFrame()
    else:
        emissions_df = pd.concat(all_emissions, ignore_index=True)
        logger.info(f"[define_gas_field] Combined emissions: {len(emissions_df)} total")

    # Step 2: Create Emission object
    if "comp_key" not in emissions_df.columns:
        logger.warning(
            "[define_gas_field] ❌ 'comp_key' missing — patching using equipment_name + comp_name + comp_index")
        emissions_df["comp_key"] = emissions_df.apply(
            lambda row: f"{row['equipment_name']}_{row['comp_name']}_{row['comp_index']}", axis=1
        )

    emission_obj = ecf.Emission(
        flux=emissions_df['flux'],
        reparable=emissions_df['reparable'],
        repaired=emissions_df['repaired'],
        site_index=emissions_df['site_index'],
        comp_index=emissions_df['comp_index'],
        comp_name=emissions_df['comp_name'],
        comp_key=emissions_df['comp_key'],  # ✅ ADD THIS
        equipment_name=emissions_df['equipment_name'],
        start_time=emissions_df['start_time'],
        end_time=emissions_df['end_time'],
        repair_cost=emissions_df['repair_cost'],
        emission_id=emissions_df.index
    )

    # Step 3: Build the GasField object
    # gas_field = GasField(
    #     time=time_obj,
    #     sites=site_dict,
    #     emissions=emission_obj,
    #     met_data_path=weather_file
    # )

    # gas_field = GasField(
    #     time=time_obj,
    #     sites={k: v["parameters"] for k, v in site_dict.items()},  # unwrap for .sites
    #     sitedict=site_dict,  # full original site dict
    #     emissions=emission_obj,
    #     met_data_path=weather_file
    # )

    # gas_field = GasField(
    #     time=time_obj,
    #     sites={k: v["parameters"] for k, v in site_dict.items()},
    #     sitedict=site_dict,
    #     emissions=emission_obj,
    #     met_data_path=None  # We're not using the file anymore
    # )

    gas_field = GasField(
        time=time_obj,
        # sites={k: v["parameters"] for k, v in site_dict.items()},
        sites=site_dict,

        sitedict=site_dict,
        emissions=emission_obj,
        met=weather_dict
    )

    if weather_dict is not None:
        gas_field.met = weather_dict  # ✅ Inject actual weather data

    logger.critical(f"[define_gas_field] ✅ gas_field.sitedict keys: {list(gas_field.sitedict.keys())}")

    logger.critical(f"[define_gas_field] 🧪 Sample met data: { {k: v[:3].tolist() for k, v in gas_field.met.items()} }")

    logger.critical(f"[define_gas_field] 🔍 Keys in met: {list(gas_field.met.keys())}")

    # ✅ Ensure meteorological data is processed and assigned per site
    gas_field.assign_site_meteorological_data()

    # Step 4: Optimize emissions DataFrame types
    if hasattr(gas_field.emissions, 'emissions') and not gas_field.emissions.emissions.empty:
        if 'site_index' in gas_field.emissions.emissions.columns and 'comp_index' in gas_field.emissions.emissions.columns:
            # Debugging check for NaNs
            df = gas_field.emissions.emissions
            if df[['site_index', 'comp_index']].isnull().any().any():
                logger.error(
                    "[define_gas_field] ❌ NaNs detected in site_index or comp_index! Emissions with missing data:")
                logger.error(df[df[['site_index', 'comp_index']].isnull().any(axis=1)].head())
                raise ValueError("NaN values found in site_index or comp_index — aborting cast to uint16.")

            gas_field.emissions.emissions[['site_index', 'comp_index']] = gas_field.emissions.emissions[
                ['site_index', 'comp_index']].astype('uint16')

        if 'flux' in gas_field.emissions.emissions.columns:
            gas_field.emissions.emissions['flux'] = gas_field.emissions.emissions['flux'].astype('float16')

        gas_field.emissions.emissions.index = list(range(gas_field.emissions.emissions.shape[0]))

    # Step 5: Add site_met_data to GasField
    site_met_data = {}
    for site_key, site_entry in site_dict.items():
        site_obj = site_entry["parameters"]
        if not isinstance(site_obj, Site):
            raise ValueError(
                f"[define_gas_field] Site '{site_key}' has invalid 'parameters' entry (expected Site object)")

        n_steps = time_obj.n_timesteps
        site_met_data[site_key] = {
            'wind_speed': site_obj.wind_speed[:n_steps],
            'wind_direction': site_obj.wind_direction[:n_steps],
            'temperature': site_obj.temperature[:n_steps] if hasattr(site_obj, 'temperature') else np.zeros(n_steps)
        }

    gas_field.site_met_data = site_met_data
    logger.info(f"[define_gas_field] Assigned site_met_data with keys: {list(site_met_data.keys())}")

    # Step 6: Setup emissions_df property for each site
    for site_key, site_entry in site_dict.items():
        site_obj = site_entry["parameters"]

        # Store reference to the gas field and assign site_index
        site_obj._gas_field = gas_field
        site_obj._site_index = int(site_key.split('_')[-1]) - 1  # assumes site_1, site_2, ...

        # Use the method from the Site class to assign emissions_df
        site_obj.emissions_df = site_obj.get_emissions_df()

        logger.info(
            f"[define_gas_field] ✅ comp_dict keys for {site_key}: {list(site_obj.comp_dict.keys())[:5]}... total={len(site_obj.comp_dict)}")

        # === PATCH: Restore comp_dict if it's missing — this guards against detection crashes
        if not hasattr(site_obj, "comp_dict") or not site_obj.comp_dict:
            logger.warning(f"[define_gas_field] Restoring comp_dict for site {site_key}")
            site_obj.comp_dict = site_dict[site_key]["parameters"].comp_dict

        logger.info(f"[define_gas_field] Added emissions_df property to site {site_key}")

    logger.info(f"[define_gas_field] Finalized GasField with {len(gas_field.sites)} sites and "
                f"{len(gas_field.emissions.emissions) if hasattr(gas_field.emissions, 'emissions') else 0} emissions")


    # Debugging begins here...
    # 🧪 FINAL DEBUG: Log emission UUIDs and start times
    if hasattr(gas_field, "emissions") and hasattr(gas_field.emissions, "emissions"):
        em_df = gas_field.emissions.emissions
        sample_uuids = em_df["emission_uuid"].tolist()[:3] if "emission_uuid" in em_df.columns else "❌ missing UUIDs"
        sample_starts = em_df["start_time"].tolist()[:3]
        logger.critical(f"[🧪 CREATE_GAS_FIELD] Sample UUIDs: {sample_uuids}")
        logger.critical(f"[🧪 CREATE_GAS_FIELD] Sample start times: {sample_starts}")
    else:
        logger.error("[🧪 CREATE_GAS_FIELD] ❌ gas_field.emissions.emissions not found!")
    # Debugging ends here...

    return gas_field


def store_gas_field(time_obj, site_dict, output_dir, mc_id, weather_dict):

# def store_gas_field(time_obj, site_dict, output_dir, mc_id, weather_file):
    """
    Store the gas field and time objects for later use in simulations.

    Args:
        time_obj (Time): Time object to store
        site_dict (dict): Dictionary of Site objects
        output_dir (str): Directory to store the objects
        mc_id (int): Monte Carlo ID number
        weather_file (str, optional): Path to weather data file
    """
    logger.info(f"[store_gas_field] Storing gas field objects for MC run {mc_id}")

    # Diagnostic starts here...
    # === [DIAGNOSTIC] Confirm structure of site_dict ===
    first_key = next(iter(site_dict))
    first_value = site_dict[first_key]
    logger.critical(f"[store_gas_field] 🔍 site_dict key sample: {first_key}, value type: {type(first_value)}")

    if isinstance(first_value, dict):
        logger.critical(f"[store_gas_field] ✅ Keys in '{first_key}' entry: {list(first_value.keys())}")
    else:
        logger.error("[store_gas_field] ❌ site_dict entry is NOT a dictionary — this will break define_gas_field()!")
    # Diagnostics end here...


    # Create a gas field from the site dictionary
    # gas_field = define_gas_field(site_dict, time_obj, weather_file)
    gas_field = define_gas_field(site_dict, time_obj, weather_dict)

    # Create output directory if it doesn't exist
    store_path = os.path.join(output_dir, f"gasfield_{mc_id}")
    os.makedirs(store_path, exist_ok=True)

    # Define file paths
    time_file = os.path.abspath(os.path.join(store_path, f"time_object_{mc_id}.p"))
    gas_field_file = os.path.abspath(os.path.join(store_path, f"gasfield_object_{mc_id}.p"))

    # Verify gas field integrity before saving
    logger.info(f"[store_gas_field] Gas field has {len(gas_field.sites)} sites")

    # Check if emissions exist and log them
    if hasattr(gas_field, 'emissions') and hasattr(gas_field.emissions, 'emissions'):
        emission_count = len(gas_field.emissions.emissions)
        logger.info(f"[store_gas_field] Gas field has {emission_count} emissions before storage")
    else:
        logger.warning("[store_gas_field] Gas field has no emissions attribute or empty emissions")

    # === [DIAGNOSTIC] Emission check per site ===
    logger.info("[store_gas_field] 🔎 Checking emission counts per site before saving gas field")
    for site_key, site_entry in site_dict.items():
        site_obj = site_entry["parameters"]
        try:
            emissions_df = site_obj.get_emissions_df()
            logger.info(
                f"[store_gas_field] ➡️ Site '{site_key}': {len(emissions_df)} emissions | "
                f"Flux sample: {emissions_df['flux'].head(3).tolist() if not emissions_df.empty else 'No emissions'}"
            )
        except Exception as e:
            logger.error(f"[store_gas_field] ❌ Failed to retrieve emissions for site '{site_key}': {e}")

    # Store time object using pickle with highest protocol
    logger.info(f"[store_gas_field] Storing time object to {time_file}")
    with open(time_file, 'wb') as f:
        pickle.dump(copy.deepcopy(time_obj), f, protocol=pickle.HIGHEST_PROTOCOL)

    # Create a deep copy to avoid issues with references
    gas_field_copy = copy.deepcopy(gas_field)

    # Store gas field object using dill for better serialization
    logger.info(f"[store_gas_field] Storing gas field object to {gas_field_file}")
    print(f"[DEBUG] Stored time object to: {time_file}")
    print(f"[DEBUG] Stored gas field object to: {gas_field_file}")

    with open(gas_field_file, 'wb') as f:
        # dill.dump(gas_field_copy, f)
        dill.dump(gas_field_copy, f, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info(f"[store_gas_field] Generated gas field object for simulation {mc_id}")

    # Clean up to free memory
    del gas_field
    del gas_field_copy
    del store_path


def create_sites_in_gas_field(param_file, time_obj=None):
    """
    Creates multiple sites within a gas field based on the simulation parameters.

    Args:
        param_file (str): Path to the simulation parameter file (Excel).
        time_obj (Time, optional): The time object used for time-based calculations.

    Returns:
        dict: A dictionary of created sites
    """
    logger.info("[create_sites_in_gas_field] Creating sites for the gas field")

    # Load ALL sheets from the parameter file
    excel_data = pd.read_excel(param_file, sheet_name=None)
    sheet_names = list(excel_data.keys())
    logger.info(f"[create_sites_in_gas_field] Found sheets: {sheet_names}")

    # Validate required sheets
    required_sheets = ['Gas_Field', 'Equipment', 'Components', 'Site']
    missing_sheets = [sheet for sheet in required_sheets if sheet not in sheet_names]
    if missing_sheets:
        raise ValueError(f"Parameter file must contain these sheets: {required_sheets}")

    gas_field_data = excel_data['Gas_Field']
    equipment_data = excel_data['Equipment']
    component_data = excel_data['Components']
    site_data = excel_data['Site']

    # Extract site-level parameters
    site_width = gas_field_data['site_width'].iloc[0]
    site_height = gas_field_data['site_height'].iloc[0]
    site_count = int(gas_field_data['site_count'].iloc[0])

    # Extract and validate weather file
    if 'weather_file' not in gas_field_data.columns or pd.isna(gas_field_data['weather_file'].iloc[0]):
        raise ValueError("[create_sites_in_gas_field] 'weather_file' column missing or empty in Gas_Field sheet")

    weather_file = gas_field_data['weather_file'].iloc[0]
    logger.warning(f"[DEBUG] Raw weather_file from Excel: {weather_file}")

    weather_file_path = os.path.join(os.path.dirname(param_file), "MeteorologicalData", weather_file)
    if not os.path.isfile(weather_file_path):
        raise FileNotFoundError(f"[create_sites_in_gas_field] ❌ Weather file not found at: {weather_file_path}")

    logger.info(f"[create_sites_in_gas_field] ✅ Using weather file: {weather_file_path}")

    # Load weather data
    weather_df = pd.read_csv(weather_file_path, header=1)
    weather_df.columns = weather_df.columns.str.strip()
    weather_df.rename(columns={
        'wind speed (m/s)': 'wind speed',
        'wind direction (degrees clockwise from North)': 'wind direction',
        'temperature (Celsius)': 'temperature'
    }, inplace=True)

    logger.critical(f"[create_sites_in_gas_field] 🚨 Columns found in weather CSV: {list(weather_df.columns)}")

    # Extract only the required columns for simulation
    required_cols = ['wind speed', 'wind direction', 'temperature']
    for col in required_cols:
        if col not in weather_df.columns:
            raise KeyError(f"[create_sites_in_gas_field] ❌ Required column '{col}' not found in weather CSV")

    n_timesteps = time_obj.total_time_steps if time_obj else len(weather_df)
    # weather_dict = {
    #     'wind_speed': weather_df['wind speed'].values[:n_timesteps],
    #     'wind_direction': weather_df['wind direction'].values[:n_timesteps],
    #     'temperature': weather_df['temperature'].values[:n_timesteps]
    # }

    weather_dict = {
        'wind_speed': weather_df['wind speed'].values[:n_timesteps],  # for SiteInitializer
        'wind direction': weather_df['wind direction'].values[:n_timesteps],  # for GasField
        'wind_direction': weather_df['wind direction'].values[:n_timesteps],  # for SiteInitializer
        'wind speed': weather_df['wind speed'].values[:n_timesteps],  # for GasField
        'temperature': weather_df['temperature'].values[:n_timesteps]
    }

    logger.critical("[create_sites_in_gas_field] 🧪 Weather array lengths:")
    for key, val in weather_dict.items():
        logger.critical(f"  {key}: {len(val)}")

    # Initialize sites

    emission_distribution_path = os.path.join(current_dir, "EmissionsData", "Xia_et_al_2023.xlsx")

    # ADD THIS LINE:
    print(f"[DEBUG create_sites_in_gas_field] emission_distribution_path set to: {emission_distribution_path}")

    site_initializer = SiteInitializer(
        site_count=site_count,
        gas_field_df=gas_field_data,
        site_df=site_data,
        equipment_df=equipment_data,
        component_df=component_data,
        site_dim=(site_width, site_height),
        weather_dict=weather_dict,
        emission_distribution_path=emission_distribution_path,
        time_obj=time_obj
    )

    sitedict, emissions_df = site_initializer.site_maker()

    # Debug emissions
    large_emitters = emissions_df[emissions_df["comp_name"].str.contains("large_emitter", case=False)]
    print("\n🔍 DEBUG - Large Emitter Emissions Sample:")
    if large_emitters.empty:
        print("⚠️ No large emitter emissions found!")
    else:
        print(large_emitters[["comp_key", "start_time", "end_time", "flux"]].head(10))

    logger.info(f"[create_sites_in_gas_field] Successfully created {len(sitedict)} sites via SiteInitializer")
    logger.info(f"[create_sites_in_gas_field] Total emissions across all sites: {len(emissions_df)}")

    # Log positions
    for site_key, site_data in sitedict.items():
        site_obj = site_data["parameters"]
        logger.info(f"[create_sites_in_gas_field] Equipment and Component Positions for {site_key}:")
        for comp_key, comp_data in site_obj.comp_dict.items():
            pos = comp_data["position"]
            equip_name = comp_data.get("equipment_name", "UnknownEquipment")
            comp_type = comp_data.get("type", "UnknownType")
            logger.info(
                f"[create_sites_in_gas_field] ➡️ Equipment: {equip_name}, Component: {comp_key} (Type: {comp_type}) at position (x={pos[0]:.1f}, y={pos[1]:.1f}, z={pos[2]:.1f})"
            )

    # return sitedict
    # return sitedict, weather_dict
    return {
        f"site_{i + 1}": {
            "parameters": site_entry["parameters"],
            "site_dimensions": (site_width, site_height)
        }
        for i, site_entry in enumerate(sitedict.values())
    }, weather_dict


def main():
    """Main entry point for gas field creation."""
    overall_start_time = time.time()

    parser = argparse.ArgumentParser(description="Create gas field objects for CMS simulations")
    parser.add_argument("param_file", type=str, help="Simulation parameters file (Excel)")
    parser.add_argument('-lmc', '--lo_mc', type=int, required=True, help="Low end of Monte Carlo range")
    parser.add_argument('-hmc', '--hi_mc', type=int, required=True, help="High end of Monte Carlo range")
    parser.add_argument('-hours', '--simulation_hours', type=int, default=8760,
                        help="Duration of simulation in hours (default: 8760 hours, or 1 year)")
    parser.add_argument('-s', '--seconds', type=int,
                        help="Duration of simulation in seconds (overrides --simulation_hours)")

    # parser.add_argument('-res', '--time_resolution', type=str, default='hour', choices=['hour', 'minute'],
    #                     help="Time resolution: 'hour' or 'minute' (default: hour)")
    #
    parser.add_argument('-res', '--time_resolution', type=str, default='hour', choices=['hour', 'minute', 'second'],
                        help="Time resolution: 'hour', 'minute', or 'second' (default: hour)")
    parser.add_argument('-out', '--output_dir', type=str, default='gasfield_objects',
                        help="Directory to store gas field objects (default: gasfield_objects)")
    parser.add_argument('-v', '--verbose', action='store_true', help="Enable verbose logging")

    args = parser.parse_args()
    simulation_hours = args.simulation_hours

    # Uncomment this part to see the debug file for create_gas_field.py
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    log_file = os.path.join("logs", "create_gas_field.log")
    os.makedirs("logs", exist_ok=True)
    setup_logging(level=log_level, log_file=log_file)
    # Uncomment this part to see the debug file for create_gas_field.py

    # Log selected resolution
    logger.info(f"[main] Using time resolution: {args.time_resolution}")

    # Validate arguments
    if args.lo_mc > args.hi_mc:
        logger.error("[main] Low MC range must be less than or equal to high MC range")
        sys.exit(1)

    param_file = os.path.abspath(args.param_file)
    if not os.path.exists(param_file):
        logger.error(f"[main] Parameter file not found: {param_file}")
        sys.exit(1)

    # Create output directory if it doesn't exist
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"[main] Using output directory: {output_dir}")

    # Process each Monte Carlo iteration
    try:
        for mc_run in range(args.lo_mc, args.hi_mc + 1):
            logger.info(f"\n[main] === Processing MC Run {mc_run} ===")
            mc_start_time = time.time()

            # 1. Create time object for this simulation
            time_obj = define_time_settings(args)

            # 2. Create site dictionary
            # sitedict = create_sites_in_gas_field(
            #     param_file=param_file,
            #     time_obj=time_obj
            # )

            # sitedict = create_sites_in_gas_field(
            #     param_file=param_file,
            #     lo_mc=mc_run,
            #     hi_mc=mc_run,
            #     # mc_run=mc_run,
            #     simulation_hours=simulation_hours,
            #     time_resolution=args.time_resolution,
            #     time_obj=time_obj
            # )

            sitedict, weather_dict = create_sites_in_gas_field(
                param_file=param_file,
                time_obj=time_obj
            )

            # 3. Get weather file from parameter file
            try:
                gas_field_data = pd.read_excel(param_file, sheet_name='Gas_Field')
                weather_file = gas_field_data['weather_file'].iloc[0]

                logger.warning(f"[DEBUG] Raw weather_file from Excel: {weather_file}")

                weather_file_path = os.path.join(os.path.dirname(param_file), weather_file)
                logger.info(f"[main] Using weather file: {weather_file_path}")
            except Exception as e:
                logger.error(f"[main] Error getting weather file from parameters: {e}")
                weather_file_path = None

            # 4. Store gas field and time objects
            # store_gas_field(
            #     time_obj=time_obj,
            #     site_dict=sitedict,
            #     output_dir=output_dir,
            #     # lo_mc=mc_run,
            #     # hi_mc=mc_run,
            #     mc_id=mc_run,  # <== just pass 1, 2, 3 etc
            #     weather_file=weather_file_path
            # )

            store_gas_field(
                time_obj=time_obj,
                site_dict=sitedict,
                output_dir=output_dir,
                mc_id=mc_run,
                weather_dict=weather_dict  # ✅ the same one passed to SiteInitializer
            )

            mc_end_time = time.time()
            mc_elapsed = mc_end_time - mc_start_time
            logger.info(f"[main] Completed MC Run {mc_run} in {format_time(mc_elapsed)}")

            # Clean up to free memory
            del time_obj
            del sitedict

        overall_end_time = time.time()
        overall_elapsed = overall_end_time - overall_start_time
        logger.info(f"[main] All gas field creation completed successfully in {format_time(overall_elapsed)}")
        print(f"\nTotal execution time: {format_time(overall_elapsed)}")
    except Exception as e:
        overall_end_time = time.time()
        overall_elapsed = overall_end_time - overall_start_time
        logger.exception(f"[main] Error creating gas fields: {e}")
        logger.error(f"[main] Execution failed after {format_time(overall_elapsed)}")
        print(f"\nExecution failed after {format_time(overall_elapsed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()


