# Portions adapted from FEAST (https://github.com/FEAST-SEDLab/FEAST_PtE), Copyright (c) 2017 Chandler Kemp, MIT License.
"""
    simulation_classes.py - Stores the classes for representing time, results, and financial settings in simulations.

    This module provides core simulation objects like Time and Scenario for the continuous monitoring system.
    The Time class manages the temporal aspects of the simulation, while the Scenario class orchestrates
    the full simulation run.
"""

import logging
import os
import pickle
import traceback
import numpy as np
import time as time_module
import json
import pandas as pd
from tqdm import tqdm

# Set up module logger
logger = logging.getLogger(__name__)


class Time:
    def __init__(self, total_time_steps, time_resolution):
        """
        Initialize the Time class with total time steps and time resolution.

        Args:
            total_time_steps: The total number of time steps (numeric value)
            time_resolution: Time resolution ('second', 'hour' or 'minute')
        """

        self.total_time_steps = int(total_time_steps)
        self.time_resolution = time_resolution.lower()

        if self.time_resolution not in ["minute", "hour", "second"]:
            raise ValueError(f"[Time.__init__] ❌ Invalid time resolution: {self.time_resolution}")

        # if self.time_resolution not in ["minute", "hour"]:
        #     raise ValueError(f"[Time.__init__] ❌ Invalid time resolution: {self.time_resolution}")

        # === Set time configuration based on resolution ===
        # if self.time_resolution == "minute":
        #     self.delta_t = 1.0       # 1 minute
        #     self.time_unit = "minutes"
        # else:
        #     self.delta_t = 1.0       # 1 hour
        #     self.time_unit = "hours"

        if self.time_resolution == "minute":
            self.delta_t = 60.0  # 60 seconds
            self.time_unit = "minutes"
        elif self.time_resolution == "hour":
            self.delta_t = 3600.0  # 3600 seconds
            self.time_unit = "hours"
        elif self.time_resolution == "second":
            self.delta_t = 1.0  # 1 second
            self.time_unit = "seconds"

        self.n_timesteps = self.total_time_steps
        self.end_time = self.total_time_steps * self.delta_t

        # === Build time array in native units (minutes or hours) ===
        self.time_vector = np.arange(0, self.n_timesteps) * self.delta_t

        # === Default current time ===
        self.current_time = 0.0


# Commented 05/01/2025 AT 9:48 AM
# class Time:
#     def __init__(self, total_time_steps, time_resolution):
#         """
#         Initialize the Time class with total time steps and time resolution.
#
#         Args:
#             total_time_steps: The total number of time steps (numeric value)
#             time_resolution: Time resolution ('hour' or 'minute')
#         """
#
#         # Ensure total_time_steps is an integer
#         self.total_time_steps = int(total_time_steps)
#         self.time_resolution = time_resolution  # This will be either 'hour' or 'minute'
#
#         # We expect total_time_steps to be the number of steps, not a string
#         # Handle end_time based on total_time_steps
#         if self.time_resolution == 'hour':
#             self.end_time = total_time_steps  # In hours
#             self.end_time = total_time_steps  # In hours
#         else:
#             self.end_time = total_time_steps
#
#         self.current_time = 0.0
#
#         # Now, use the correct value for n_timesteps
#         self.n_timesteps = self.total_time_steps  # This will be the integer value representing time steps
#
#         # Set delta_t based on resolution
#         self.delta_t = 1 / 60 if self.time_resolution == 'minute' else 1  # hour or minute steps
#
#         # Construct time_array with time in hours
#         self.time_array = np.array([i * self.delta_t for i in range(self.n_timesteps)])
#
#         self.time_vector = self.time_array


class Scenario:
    """
    Manages a simulation scenario, storing data and methods to run and save realizations.
    """

    def __init__(self, time, gas_field, ldar_program_dict, mc_num=None):
        """
        Initialize a scenario with specified parameters.

        Parameters:
        -----------
        time : Time
            Time object defining simulation temporal settings
        gas_field : GasField
            GasField object containing sites and emissions
        ldar_program_dict : dict
            Dictionary of detection methods and associated data
        mc_num : int, optional
            Current Monte Carlo iteration being executed
        """
        self.time = time
        self.gas_field = gas_field
        self.ldar_program_dict = ldar_program_dict
        self.mc_num = mc_num

        # Verify gas_field has required attributes
        self._validate_gas_field()

        # Assign site meteorological data for use in the simulation
        self.site_met_data = gas_field.site_met_data
        logging.info(f"[Scenario.__init__] site_met_data loaded with {len(self.site_met_data)} site entries")

    def _validate_gas_field(self):
        """Validate gas_field structure for simulation requirements."""
        # Log gas_field state for debugging
        has_sitedict = hasattr(self.gas_field, 'sitedict') and self.gas_field.sitedict
        has_sites = hasattr(self.gas_field, 'sites') and self.gas_field.sites

        logging.debug(f"[Scenario.__init__] Gas field has sitedict: {has_sitedict}")
        logging.debug(f"[Scenario.__init__] Gas field has sites: {has_sites}")

        if not (has_sitedict or has_sites):
            logging.warning("[Scenario.__init__] Gas field may not have properly initialized sites.")

    def run_parallel(self, dir_out="Results", display_status=False, save_method='json'):


        start_time = time_module.time()
        logging.info(f"[run_parallel] Starting simulation for MC_{self.mc_num} with {self.time.n_timesteps} timesteps")

        # Initial validation
        self._validate_before_simulation()

        # Initialize emissions tracking for each program
        self._initialize_emission_tracking()

        # Get site_met_data once before the loop
        # site_met_data = self.gas_field.site_met_data
        # site_met_data = self._get_site_met_data()
        #
        #
        #
        # logging.info(
        #     f"[run_parallel] site_met_data keys before timestep loop: "
        #     f"{list(site_met_data.keys()) if isinstance(site_met_data, dict) else 'Not a dict'}"
        # )

        # Process each timestep
        timestep_failures = 0
        with tqdm(range(0, self.time.n_timesteps), desc=f"Simulation - MC_{self.mc_num}", unit=" Timestep") as pbar:

            for self.time.time_index in pbar:
                # ✅ Assign current_time from time_vector — now in minutes
                self.time.current_time = self.time.time_vector[self.time.time_index]
                logging.debug(
                    f"[run_parallel] 🕒 Timestep {self.time.time_index}: current_time_sec = {self.time.current_time:.2f}"
                )
                site_met_data = self._get_site_met_data()

                # Debugging purposes only starts..
                # === DEBUG: Log wind data for each site at this timestep
                for site_name, met in site_met_data.items():
                    wind = met.get('wind_speed', [None])[0]
                    direction = met.get('wind_direction', [None])[0]
                    logging.debug(
                        f"[run_parallel] 🛰️ site={site_name}, timestep={self.time.time_index}, "
                        f"wind_speed={wind:.2f} m/s, wind_direction={direction:.2f}°"
                    )
                # Debugging purposes only ends..

                # Process timestep — if it fails, it fails loudly
                timestep_failures += self._process_timestep(display_status, pbar, site_met_data)

        self._log_simulation_summary(start_time, timestep_failures)

        # 🧹 Final repair pass to ensure no missed repairs at t = end_time
        final_time = self.time.end_time  # Already in minutes
        for prog in self.ldar_program_dict.values():
            for repair_obj in prog.repair.values():
                logging.warning(f"[SimulationWrapup] ⏳ Applying final repairs at t={final_time}")
                repair_obj.apply_scheduled_repairs(final_time)

        return self._save_and_return_results(dir_out, save_method)

    def _calculate_total_emissions(self, emissions_obj, current_time):
        """
        Calculate total emissions at the current time step.

        Args:
            emissions_obj: Emissions object
            current_time: Current time step

        Returns:
            float: Total emissions rate in g/s
        """
        if not hasattr(emissions_obj, 'emissions') or emissions_obj.emissions.empty:
            return 0.0

        # Filter active emissions (not repaired and active at current time)
        active_mask = (
                (emissions_obj.emissions['start_time'] <= current_time) &
                (emissions_obj.emissions['end_time'] > current_time) &
                (~emissions_obj.emissions['repaired'])
        )

        active_emissions = emissions_obj.emissions[active_mask]

        # Sum flux rates
        if active_emissions.empty:
            return 0.0

        return active_emissions['flux'].sum()

    def _validate_before_simulation(self):
        """Validate simulation state before starting the main loop."""
        # Check if gas_field.sites is populated
        if not hasattr(self.gas_field, 'sites') or not self.gas_field.sites:
            logging.error(f"[run_parallel] `sites` is empty in GasField instance for MC_{self.mc_num} at start")
            raise ValueError(f"[run_parallel] `sites` is empty in GasField instance for MC_{self.mc_num}")

        # Also check sitedict if it exists
        if hasattr(self.gas_field, 'sitedict') and not self.gas_field.sitedict:
            logging.warning(f"[run_parallel] `sitedict` is empty in GasField instance for MC_{self.mc_num} at start")

        # Log initialization state
        logging.info(f"[run_parallel] MC_{self.mc_num} - Simulation beginning with {len(self.gas_field.sites)} sites")
        logging.info(f"[run_parallel] Time parameters - delta_t: {self.time.delta_t}, "
                     f"n_timesteps: {self.time.n_timesteps}, end_time: {self.time.end_time}")

    def _initialize_emission_tracking(self):
        """Initialize emissions and vents timeseries tracking for all LDAR programs."""
        for prog_name, lp in self.ldar_program_dict.items():
            if not hasattr(lp, 'emissions_timeseries'):
                lp.emissions_timeseries = []
                logging.debug(f"[run_parallel] Initialized emissions_timeseries for LDAR program '{prog_name}'")

            if not hasattr(lp, 'vents_timeseries'):
                lp.vents_timeseries = []
                logging.debug(f"[run_parallel] Initialized vents_timeseries for LDAR program '{prog_name}'")


    # Added for the sake of debugging
    def debug_emission_statistics(self, current_time):
        """
        Log statistics about emissions to help diagnose issues.

        Args:
            current_time (float): Current simulation time
        """
        logger.warning(f"[debug_emission_statistics] ----- EMISSION STATS AT TIME {current_time:.2f} -----")

        if not hasattr(self.gas_field, 'emissions') or not hasattr(self.gas_field.emissions, 'emissions'):
            logger.warning(f"[debug_emission_statistics] No emissions object found in gas_field")
            return

        df = self.gas_field.emissions.emissions

        # Count emissions by status
        total = len(df)
        active = len(df[df['end_time'] > current_time])
        repaired = len(df[df['repaired'] == True])
        natural_end = len(df[(df['end_time'] <= current_time) & (df['repaired'] == False)])

        logger.warning(f"[debug_emission_statistics] Total emissions: {total}")
        logger.warning(f"[debug_emission_statistics] Active emissions: {active}")
        logger.warning(f"[debug_emission_statistics] Repaired emissions: {repaired}")
        logger.warning(f"[debug_emission_statistics] Natural ended emissions: {natural_end}")

        # Show details of each emission
        logger.warning(f"[debug_emission_statistics] Emission details:")
        for i, row in df.iterrows():
            is_active = row['end_time'] > current_time
            logger.warning(
                f"[debug_emission_statistics] - #{i}: start={row['start_time']:.2f}, end={row['end_time']:.2f}, "
                f"active={is_active}, repaired={row['repaired']}, "
                f"comp={row.get('comp_name', 'unknown')}")

        # Also log program-specific repair counts
        logger.warning(f"[debug_emission_statistics] LDAR Program repair counts:")


        # for prog_name, lp in self.ldar_program_dict.items():
        #     logger.warning(f"[debug_emission_statistics] Program: {lp.program_name} | MC Run: {lp.mc_num}")
        #     repair_count = getattr(lp, '_repair_count', 0)
        #     logger.warning(f"[debug_emission_statistics] - Program '{prog_name}': {repair_count} repairs")
        for prog_name, lp in self.ldar_program_dict.items():
            # STRONGER condition to catch None or missing values
            if not hasattr(lp, "program_name") or lp.program_name is None or lp.mc_num is None:
                logger.warning(
                    f"[debug_emission_statistics] ❌ INVALID PROGRAM → dict key = {prog_name}, object = {type(lp)}, program_name={getattr(lp, 'program_name', 'MISSING')}, mc_num={getattr(lp, 'mc_num', 'MISSING')}")
            else:
                logger.warning(f"[debug_emission_statistics] Program: {lp.program_name} | MC Run: {lp.mc_num}")
                repair_count = getattr(lp, '_repair_count', 0)
                logger.warning(f"[debug_emission_statistics] - Program '{prog_name}': {repair_count} repairs")

    def _process_timestep(self, display_status, pbar=None, site_met_data=None):
        """
        Process a single timestep in the simulation.
        Returns the number of failures encountered during processing.
        """
        timestep_failures = 0

        # # Debugging only
        # # ADD THIS DEBUGGING BLOCK RIGHT HERE:
        # if self.time.time_index == 0:  # Only log at first timestep
        #     logging.critical(
        #         f"[_process_timestep] CALLED for timestep {self.time.time_index} - Call #{getattr(self, '_timestep_call_count', 0) + 1}")
        #     self._timestep_call_count = getattr(self, '_timestep_call_count', 0) + 1
        #
        #     # Also log the caller information
        #     import traceback
        #     stack = traceback.extract_stack()
        #     caller_info = stack[-2]  # The function that called _process_timestep
        #     logging.critical(
        #         f"[_process_timestep] Called from: {caller_info.filename}:{caller_info.lineno} in {caller_info.name}")
        # # Debugging only

        # Log progress periodically
        if self.time.time_index % 100 == 0 or self.time.time_index == 0:
            logging.info(
                f"[run_parallel] Processing timestep {self.time.time_index}/{self.time.n_timesteps} for MC_{self.mc_num}"
            )

        # DEBUG: At first timestep, check emissions per LDAR program
        if self.time.time_index == 0:
            for prog_name, lp in self.ldar_program_dict.items():
                if hasattr(lp, 'gas_field') and hasattr(lp.gas_field.emissions, 'emissions'):
                    logging.debug(
                        f"[DEBUG {prog_name}] Emissions at timestep 0: {lp.gas_field.emissions.emissions.shape}"
                    )
                    if not lp.gas_field.emissions.emissions.empty and 'comp_name' in lp.gas_field.emissions.emissions.columns:
                        logging.debug(
                            f"[DEBUG {prog_name}] Emission types:\n{lp.gas_field.emissions.emissions['comp_name'].value_counts()}"
                        )
                    else:
                        logging.debug(f"[DEBUG {prog_name}] No emissions or missing 'comp_name' column.")
                else:
                    logging.debug(f"[DEBUG {prog_name}] Emissions attribute missing.")

        # # Debugging only!
        # # ADD THIS NEW LOGGING BLOCK RIGHT HERE:
        # if self.time.time_index in [0, 50, 100, 150, 200, 250, 299]:  # Sample key timesteps
        #     logging.critical(f"=== TIMESTEP {self.time.time_index} EMISSIONS CHECK ===")
        #     for prog_name, lp in self.ldar_program_dict.items():
        #         if hasattr(lp, 'gas_field') and hasattr(lp.gas_field.emissions, 'emissions'):
        #             df = lp.gas_field.emissions.emissions
        #             repaired_count = (df['repaired'] == True).sum()
        #             emissions_id = id(df)
        #             logging.critical(
        #                 f"[TS{self.time.time_index}] {prog_name}: ID={emissions_id}, Repaired={repaired_count}")
        #         else:
        #             logging.critical(f"[TS{self.time.time_index}] {prog_name}: NO EMISSIONS FOUND")
        #     logging.critical(f"=== END TIMESTEP {self.time.time_index} CHECK ===")
        # # Debugging only!

        # Display progress if requested
        if display_status and self.time.current_time % (self.time.end_time / 10) < self.time.delta_t:
            progress_pct = 100 * self.time.time_index / self.time.n_timesteps
            if pbar:
                pbar.set_description(f"Simulation - MC_{self.mc_num} ({progress_pct:.1f}%)")
            else:
                print(f"The evaluation is {progress_pct:.1f}% complete")

        # Get current time bounds — now in minutes
        t0 = self.time.current_time
        t1 = t0 + self.time.delta_t

        # Verify sitedict is populated
        if not self.gas_field.sites:
            logging.error(f"[run_parallel] 'sites' is EMPTY at timestep {self.time.time_index}!")
            raise ValueError(f"[run_parallel] 'sites' is empty at timestep {self.time.time_index}.")

        # === Process each LDAR program at t0 (minute) ===
        timestep_failures += self._process_ldar_programs(t0, t1, site_met_data)

        # Debug emissions every 100 steps
        if self.time.time_index % 100 == 0:
            self.debug_emission_statistics(t0)

        # Update current time
        self.time.current_time = t1

        return timestep_failures

    # Commented 05/01/2025 AT 9:53 AM
    # def _process_timestep(self, display_status, pbar=None, site_met_data=None):
    #
    #     """
    #     Process a single timestep in the simulation.
    #
    #     Returns the number of failures encountered during processing.
    #     """
    #     timestep_failures = 0
    #
    #     # Log progress periodically
    #     if self.time.time_index % 100 == 0 or self.time.time_index == 0:
    #         logging.info(f"[run_parallel] Processing timestep {self.time.time_index}/{self.time.n_timesteps} "
    #                      f"for MC_{self.mc_num}")
    #
    #     # DEBUG: At first timestep, check what emissions are present in each program
    #     if self.time.time_index == 0:
    #         for prog_name, lp in self.ldar_program_dict.items():
    #             if hasattr(lp, 'gas_field') and hasattr(lp.gas_field.emissions, 'emissions'):
    #
    #             # if hasattr(lp, 'emissions') and hasattr(lp.gas_field.emissions, 'emissions'):
    #                 print(f"[DEBUG {prog_name}] Emissions at timestep 0: {lp.gas_field.emissions.emissions.shape}")
    #                 if not lp.gas_field.emissions.emissions.empty and 'comp_name' in lp.gas_field.emissions.emissions.columns:
    #                     print(
    #                         f"[DEBUG {prog_name}] Emission types:\n{lp.gas_field.emissions.emissions['comp_name'].value_counts()}")
    #                 else:
    #                     print(f"[DEBUG {prog_name}] No emissions or missing 'comp_name' column.")
    #             else:
    #                 print(f"[DEBUG {prog_name}] Emissions attribute missing.")
    #
    #     # Display progress if requested
    #     if display_status and self.time.current_time % (self.time.end_time / 10) < self.time.delta_t:
    #         progress_pct = 100 * self.time.time_index / self.time.n_timesteps
    #         if pbar:
    #             pbar.set_description(f"Simulation - MC_{self.mc_num} ({progress_pct:.1f}%)")
    #         else:
    #             print(f"The evaluation is {progress_pct:.1f}% complete")
    #
    #     # Get current time bounds
    #     t0 = self.time.current_time
    #     t1 = t0 + self.time.delta_t
    #
    #     # Verify sitedict is populated for this timestep
    #     if not self.gas_field.sites:
    #         logging.error(f"[run_parallel] 'sites' is EMPTY at timestep {self.time.time_index}!")
    #         raise ValueError(f"[run_parallel] 'sites' is empty at timestep {self.time.time_index}.")
    #
    #     # Get site meteorological data for this timestep
    #     # site_met_data = self._get_site_met_data()
    #
    #     # Process each LDAR program
    #     timestep_failures += self._process_ldar_programs(t0, t1, site_met_data)
    #
    #     # Add this line to track emission statistics
    #     if self.time.time_index % 100 == 0:  # Only log every 100 timesteps to reduce output
    #         self.debug_emission_statistics(self.time.current_time)
    #
    #     # Update current time for the next iteration
    #     self.time.current_time = t1
    #
    #     return timestep_failures

    def _get_site_met_data(self):
        """Get site meteorological data for the current timestep."""
        site_met_data = {}

        try:
            logger = logging.getLogger(__name__)
            logger.debug(f"[get_site_met_data] ⏳ Attempting to assign wind data at timestep {self.time.time_index}")

            if hasattr(self.gas_field, 'assign_dynamic_wind_data_per_site'):
                site_met_data = self.gas_field.assign_dynamic_wind_data_per_site(self.time.time_index)

                logger.debug(
                    f"[get_site_met_data] ✅ Retrieved site_met_data keys at timestep {self.time.time_index}: "
                    f"{list(site_met_data.keys())}"
                )

                if not site_met_data:
                    logger.warning(f"[get_site_met_data] ⚠️ site_met_data is EMPTY at timestep {self.time.time_index}")
            else:
                logger.error("[get_site_met_data] ❌ gas_field has no method 'assign_dynamic_wind_data_per_site'")

        except Exception as e:
            logger.error(f"[get_site_met_data] ❌ Failed to get wind data: {e}")
            logger.error(f"[get_site_met_data] Traceback:\n{traceback.format_exc()}")

        # debugging starts here
        for site, data in site_met_data.items():
            logger.critical(
                f"[get_site_met_data] site={site}, wind_speed={data.get('wind_speed')}, wind_dir={data.get('wind_direction')}")
        # debugging ends here

        return site_met_data

    # 06/12/2025
    # def _get_site_met_data(self):
    #     """Get site meteorological data for the current timestep."""
    #     site_met_data = {}
    #     try:
    #         # Try to get dynamic wind data for this timestep
    #         if hasattr(self.gas_field, 'assign_dynamic_wind_data_per_site'):
    #             site_met_data = self.gas_field.assign_dynamic_wind_data_per_site(self.time.time_index)
    #             if not site_met_data:
    #                 logging.warning(f"[run_parallel] site_met_data is empty at timestep {self.time.time_index}")
    #         else:
    #             logging.debug("[run_parallel] Gas field does not have assign_dynamic_wind_data_per_site method")
    #     except Exception as e:
    #         logging.error(f"[run_parallel] Failed to assign dynamic wind data: {str(e)}")
    #         logging.error(f"[run_parallel] Traceback: {traceback.format_exc()}")
    #
    #     return site_met_data

    def _process_ldar_programs(self, t0, t1, site_met_data):
        """Process all LDAR programs for the current timestep with consistent handling."""
        failures = 0
        # Debugging only!
        # ADD THIS DEBUGGING BLOCK RIGHT HERE:
        if self.time.time_index == 0:  # Only log at first timestep
            logging.critical("=== LDAR PROGRAM DICTIONARY CHECK ===")
            logging.critical(f"Total programs in dictionary: {len(self.ldar_program_dict)}")
            for i, (prog_name, lp) in enumerate(self.ldar_program_dict.items()):
                prog_id = id(lp)
                logging.critical(f"Program {i + 1}: {prog_name} → Object ID = {prog_id}")
            logging.critical("=== END PROGRAM DICTIONARY CHECK ===")

        # Debugging only!
            # Debugging purposes only!
            # ⬇️ Inserted here — same indentation
            for i, (prog_name, lp) in enumerate(self.ldar_program_dict.items()):
                try:
                    emissions_id = id(lp.gas_field.emissions.emissions)
                    logging.critical(f"[EMISSIONS_ID] Program={prog_name} → emissions_df ID = {emissions_id}")
                except Exception as e:
                    logging.error(f"[EMISSIONS_ID] Program={prog_name} → Failed to access emissions: {e}")
            # Debugging purpose only!

        for prog_name, lp in self.ldar_program_dict.items():
            ts_length_before = len(lp.emissions_timeseries) if hasattr(lp, 'emissions_timeseries') else 0

            if hasattr(lp, 'is_null_program') and lp.is_null_program:
                if self.time.time_index % 100 == 0:
                    logging.debug(
                        f"[_process_ldar_programs] Skipping action for Null program at time {t0:.2f} sec")
            else:
                if hasattr(lp, 'action'):
                    if hasattr(lp, "_finalize_scheduled_repairs"):
                        lp._finalize_scheduled_repairs(t0)

                    if 'site_met_data' in lp.action.__code__.co_varnames:
                        # Debugging purposes only!
                        # ✅ NEW: Log the LDAR program object ID
                        prog_id = id(lp)
                        # ✅ Log the emissions DataFrame ID before action
                        emissions_df_id = id(lp.gas_field.emissions.emissions) if hasattr(lp, 'gas_field') and hasattr(
                            lp.gas_field, 'emissions') else "NONE"

                        logging.critical(
                            f"[ACTION_PHASE] {prog_name}: lp_obj ID = {prog_id}, emissions_df ID = {emissions_df_id}")

                        # Debugging purposes only!

                        # ADD THESE 2 LINES RIGHT HERE:
                        emissions_id_before = id(lp.gas_field.emissions.emissions) if hasattr(lp,
                                                                                              'gas_field') and hasattr(
                            lp.gas_field, 'emissions') else "NONE"
                        logging.critical(f"[ACTION_BEFORE] {prog_name}: emissions ID = {emissions_id_before}")
                        logging.debug(
                            f"[_process_ldar_programs] ✅ Calling action for program '{prog_name}' at timestep {self.time.time_index}"
                        )


                        # Add this right after the [ACTION_BEFORE] logging:
                        site_obj_id = id(lp.gas_field.sites['site_1']['parameters']) if hasattr(lp,
                                                                                                'gas_field') else "NONE"
                        logging.critical(f"[SITE_CHECK] {prog_name}: site object ID = {site_obj_id}")

                        print(f"[DEBUG] Calling action() for program: {prog_name} at t0={t0}")
                        print(f"[DEBUG] site_met_data keys BEFORE action(): {list(site_met_data.keys())}")

                        # Debugging purposes only!
                        if hasattr(lp, 'gas_field') and hasattr(lp.gas_field, 'emissions') and hasattr(
                                lp.gas_field.emissions, 'emissions'):
                            emissions_df_id = id(lp.gas_field.emissions.emissions)
                            logging.critical(
                                f"[ACTION_PHASE] {prog_name}: emissions_df ID before action = {emissions_df_id}")
                        # Debugging purposes only!
                        lp.action(t0, lp.gas_field, site_met_data)

                        # Debugging only here!

                        emissions_id_after = id(lp.gas_field.emissions.emissions) if hasattr(lp,
                                                                                             'gas_field') and hasattr(
                            lp.gas_field, 'emissions') else "NONE"
                        logging.critical(f"[ACTION_AFTER] {prog_name}: emissions ID = {emissions_id_after}")

                        if emissions_id_before != emissions_id_after:
                            logging.critical(
                                f"[DATAFRAME_CHANGE] {prog_name}: DataFrame ID changed from {emissions_id_before} to {emissions_id_after}!")
                        # Debugging only here!

                    # else:
                    #     logging.debug(
                    #         f"[_process_ldar_programs] ✅ Calling action for program '{prog_name}' at timestep {self.time.time_index}"
                    #     )
                    #     lp.action(t0, lp.gas_field)
                    else:
                        # ADD LOGGING BEFORE ACTION:
                        emissions_id_before = id(lp.gas_field.emissions.emissions) if hasattr(lp,
                                                                                              'gas_field') and hasattr(
                            lp.gas_field, 'emissions') else "NONE"
                        logging.critical(f"[ACTION_BEFORE] {prog_name}: emissions ID = {emissions_id_before}")

                        logging.debug(
                            f"[_process_ldar_programs] ✅ Calling action for program '{prog_name}' at timestep {self.time.time_index}"
                        )
                        lp.action(t0, lp.gas_field)

                        # ADD LOGGING AFTER ACTION:
                        emissions_id_after = id(lp.gas_field.emissions.emissions) if hasattr(lp,
                                                                                             'gas_field') and hasattr(
                            lp.gas_field, 'emissions') else "NONE"
                        logging.critical(f"[ACTION_AFTER] {prog_name}: emissions ID = {emissions_id_after}")

                        if emissions_id_before != emissions_id_after:
                            logging.critical(
                                f"[DATAFRAME_CHANGE] {prog_name}: DataFrame ID changed from {emissions_id_before} to {emissions_id_after}!")


                else:
                    logging.error(f"[_process_ldar_programs] Program {prog_name} has no action method")
                    failures += 1
                    continue

            ts_length_after_action = len(lp.emissions_timeseries) if hasattr(lp, 'emissions_timeseries') else 0

            if ts_length_after_action > ts_length_before:
                if self.time.time_index < 5:
                    logging.info(
                        f"[_process_ldar_programs] Program '{prog_name}' action already updated emissions_timeseries")

                if hasattr(lp, 'vents_timeseries') and len(lp.vents_timeseries) < len(lp.emissions_timeseries):
                    if hasattr(lp, 'emissions') and hasattr(lp.emissions, 'em_rate_in_range'):
                        vents_rate = lp.emissions.em_rate_in_range(t0, t1, reparable=False)
                        lp.vents_timeseries.append(vents_rate)
            else:
                if hasattr(lp, 'emissions') and hasattr(lp.emissions, 'em_rate_in_range'):
                    emissions_rate = lp.emissions.em_rate_in_range(t0, t1)
                    vents_rate = lp.emissions.em_rate_in_range(t0, t1, reparable=False)

                    lp.emissions_timeseries.append(emissions_rate)
                    lp.vents_timeseries.append(vents_rate)
                else:
                    logging.error(f"[_process_ldar_programs] Program {prog_name} missing emissions object")
                    failures += 1

            if self.time.time_index % 500 == 0:
                logging.debug(
                    f"[_process_ldar_programs] '{prog_name}' at timestep {self.time.time_index}: timeseries length = {len(lp.emissions_timeseries)}")

        return failures

    def _log_simulation_summary(self, start_time, timestep_failures):
        """Log summary statistics after completing the simulation."""
        end_time = time_module.time()
        elapsed_time = end_time - start_time

        logging.info(f"[run_parallel] Simulation for MC_{self.mc_num} completed in {elapsed_time:.2f} seconds")
        logging.info(f"[run_parallel] Processed {self.time.n_timesteps} timesteps with {timestep_failures} failures")

        # Log final state of emissions tracking for each LDAR program
        for lp_name, lp in self.ldar_program_dict.items():
            # emissions_len = len(lp.gas_field.emissions_timeseries) if hasattr(lp, 'emissions_timeseries') else 0
            # vents_len = len(lp.vents_timeseries) if hasattr(lp, 'vents_timeseries') else 0

            emissions_len = len(lp.emissions_timeseries) if hasattr(lp, 'emissions_timeseries') else 0
            vents_len = len(lp.vents_timeseries) if hasattr(lp, 'vents_timeseries') else 0

            logging.info(f"[run_parallel] Final state for LDAR program '{lp_name}': "
                         f"Emissions timeseries length: {emissions_len}, "
                         f"Vents timeseries length: {vents_len}")

    def _save_and_return_results(self, dir_out, save_method):
        """Save simulation results using the specified method and return as needed."""
        try:
            if save_method == 'object':
                return self.ldar_program_dict
            else:
                self.save(dir_out, method=save_method)
                logging.info(f"[run_parallel] Results for MC_{self.mc_num} saved successfully to {dir_out}")
                return None
        except Exception as e:
            logging.error(f"[run_parallel] Failed to save results: {str(e)}")
            logging.error(f"[run_parallel] Traceback: {traceback.format_exc()}")
            return self.ldar_program_dict if save_method == 'object' else None

    def run(self, dir_out="Results", display_status=True, save_method='json'):
        """
        Generates a single realization of a scenario (simplified version of run_parallel).

        Parameters:
        -----------
        dir_out : str
            Directory to save results
        display_status : bool
            Whether to display progress updates
        save_method : str
            Method for saving results ('json' or 'object')

        Returns:
        --------
        dict or None
            If save_method is 'object', returns the LDAR program dictionary
        """
        # Check if emissions are initialized before starting the loop
        for lp in self.ldar_program_dict.values():
            if not hasattr(lp, 'emissions') or not hasattr(lp.gas_field.emissions, 'emissions') or lp.gas_field.emissions.emissions.empty:
                logging.error(f"[run] No emission data found in LDAR program before starting the run.")
                raise ValueError(f"No emission data found in LDAR program")

        # Run the simulation time steps
        for self.time.time_index in tqdm(range(0, self.time.n_timesteps), desc="Running Simulation", unit=" Timesteps"):
            if display_status and self.time.current_time % (self.time.end_time / 10) < self.time.delta_t:
                print("The evaluation is {:0.0f}% complete".format(100 * self.time.time_index / self.time.n_timesteps))

            # Loop through each LDAR program
            for lp in self.ldar_program_dict.values():
                lp.action(self.time, self.gas_field)

                t0 = self.time.current_time
                lp.emissions_timeseries.append(lp.gas_field.emissions.em_rate_in_range(t0, t0 + self.time.delta_t))
                # lp.gas_field.emissions_timeseries.append(lp.gas_field.emissions.em_rate_in_range(t0, t0 + self.time.delta_t))
                lp.vents_timeseries.append(lp.gas_field.emissions.em_rate_in_range(t0, t0 + self.time.delta_t, reparable=False))

            self.time.current_time += self.time.delta_t

        # Save results if required
        if save_method == 'object':
            return self.ldar_program_dict
        else:
            self.save(dir_out, method=save_method)
            return None

    def save(self, dir_out, method='json'):
        """
        Save results to a file.

        Parameters:
        -----------
        dir_out : str
            Directory in which to save output file
        method : str
            Method for saving results ('json', 'pickle', or 'all')
        """
        file_out, emiss_out = self.real_filename(dir_out)
        res_dict = {}

        # Compile results from all LDAR programs
        for prog_name, prog in self.ldar_program_dict.items():
            res_dict[prog_name] = {
                'emission timeseries': prog.emissions_timeseries,
                'vent timeseries': prog.vents_timeseries,
                'repair cost': prog.repair_cost.__dict__ if hasattr(prog, 'repair_cost') else {},
            }

            # Add tech-specific results
            if hasattr(prog, 'tech_dict'):
                for tech_name, tech in prog.tech_dict.items():
                    res_dict[prog_name][tech_name] = {}

                    # Add deployment costs and counts if available
                    if hasattr(tech, 'deployment_cost'):
                        res_dict[prog_name][tech_name]['deployment costs'] = tech.deployment_cost.__dict__
                    if hasattr(tech, 'deployment_count'):
                        res_dict[prog_name][tech_name]['deployment count'] = tech.deployment_count.__dict__
                    if hasattr(tech, 'op_env_site_fails'):
                        res_dict[prog_name][tech_name]['op env site fails'] = tech.op_env_site_fails.__dict__
                    if hasattr(tech, 'op_env_field_fails'):
                        res_dict[prog_name][tech_name]['op env field fails'] = tech.op_env_field_fails.__dict__

            # Add repair-specific results
            if hasattr(prog, 'repair'):
                for rep_name, rep in prog.repair.items():
                    res_dict[prog_name][rep_name] = {}
                    if hasattr(rep, 'repair_cost'):
                        res_dict[prog_name][rep_name]['repair cost'] = rep.repair_cost.__dict__
                    if hasattr(rep, 'repair_count'):
                        res_dict[prog_name][rep_name]['repair count'] = rep.repair_count.__dict__

        # Add time data to res_dict
        res_dict['time'] = {
            'current_time': self.time.current_time,
            'delta_t': self.time.delta_t,
            'end_time': self.time.end_time,
            'n_timesteps': self.time.n_timesteps,
            'time_index': self.time.time_index
        }

        # Save results based on chosen method
        if method == 'json' or method == 'all':
            with open(file_out + '.json', 'w') as f:
                json.dump(res_dict, f)

            # Save emissions DataFrame to pickle if available
            if hasattr(self.gas_field, 'emissions') and hasattr(self.gas_field.emissions, 'emissions'):
                self.gas_field.emissions.emissions.to_pickle(f"{emiss_out}.p")

        if method == 'pickle' or method == 'all':
            pickle.dump(self, open(file_out + '.p', 'wb'))

        if method not in ['json', 'pickle', 'all']:
            with open(file_out + '.json', 'w') as f:
                json.dump(res_dict, f)
            pickle.dump(self, open(file_out + '.p', 'wb'))
            logging.warning("The specified save method does not exist. Results were saved to a JSON and a pickle file.")

    @staticmethod
    def real_filename(dir_out):
        """
        Creates a unique file prefix based on the directory.

        Parameters:
        -----------
        dir_out : str
            Directory in which to store results

        Returns:
        --------
        tuple (str, str)
            File name prefixes for results and emissions
        """
        if not os.path.exists(dir_out):
            os.makedirs(dir_out)

        # Count existing realizations
        unique_reals = []
        for real in os.listdir(dir_out):
            if real.split('.')[0] not in unique_reals:
                unique_reals.append(real.split('.')[0])

        # Create unique filenames
        realization_num = len(unique_reals)
        file_out = os.path.join(dir_out, f'realization{realization_num}')
        emissions_out = os.path.join(dir_out, f'realization{realization_num}_emissionsDataFrame')

        return file_out, emissions_out

    def check_timestep(self):
        """
        Prints a warning if time.delta_t is greater than the duration of some permitted emissions.
        """
        if not hasattr(self.gas_field, 'sites'):
            logging.warning("[check_timestep] GasField does not have 'sites' attribute")
            return

        for sitedict in self.gas_field.sites.values():
            if 'parameters' not in sitedict:
                continue

            site = sitedict['parameters']
            if not hasattr(site, 'comp_dict'):
                continue

            for comp_temp in site.comp_dict.values():
                if 'parameters' not in comp_temp:
                    continue

                comp = comp_temp['parameters']
                if hasattr(comp,
                           'episodic_emission_duration') and 0 < comp.episodic_emission_duration < self.time.delta_t:
                    logging.warning(
                        f"Episodic emission duration in site '{site.name}', component '{comp.name}' "
                        f"is less than the simulation time step. "
                        f"Episodic emissions will be treated as having a duration of one time step."
                    )