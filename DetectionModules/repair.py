# Portions adapted from FEAST (https://github.com/FEAST-SEDLab/FEAST_PtE), Copyright (c) 2017 Chandler Kemp, MIT License.
# repair.py
import os
import sys
import numpy as np
import pandas as pd
from EmissionSimModules.result_classes import ResultDiscrete


import logging
logger = logging.getLogger(__name__)
#
# # Added 09/05/2025
# import sys
#
# # Force logging level and handler
# logger.setLevel(logging.DEBUG)
#
# # Add a console handler if none exists
# if not logger.handlers:
#     console_handler = logging.StreamHandler(sys.stdout)
#     console_handler.setLevel(logging.DEBUG)  # Or .INFO if you want less verbosity
#     formatter = logging.Formatter('[%(levelname)s] %(message)s')
#     console_handler.setFormatter(formatter)
#     logger.addHandler(console_handler)
#     logger.warning("[repair.py] 🔧 Logger manually configured with console handler")
# # Added 09/05/2025

logger.info("This is a log message from repair.py.")

"""
This module defines the Repair class. Repair may be called by detection objects as follow up actions.
"""
"""
This module defines the Repair class. Repair may be called by detection objects as follow up actions.
"""


class Repair:
    """
    Defines a repair process. A repair process determines when emissions are ended by an LDAR program and the
    associated costs.
    """

    def __init__(
            self,
            emissions,
            repair_delay,
            name=None,
            repair_rules=None,
            repair_infrastructure=None,
            sitedict=None,
            flux_threshold=None,
            flux_threshold_delay=None,
            time_obj=None,
            repair_strategy=None,  # NEW - defaults to None
            crew_visit_interval=None  # NEW - defaults to None
    ):
        """
        Parameters:
        - emissions: Emission object containing emission dataframe
        - repair_delay: Delay for standard repair actions (in hours)
        - flux_threshold: Minimum flux required to trigger repair (g/s), if using threshold-based repair
        - flux_threshold_delay: Delay to apply when repair is based on flux threshold (in hours)
        """
        # Add verbose creation logging
        caller_info = ""
        import traceback
        for frame in traceback.extract_stack()[:-1]:  # Skip the current frame
            if 'initialize_ldar_programs' in frame.name or 'ldar_progs' in frame.name:
                caller_info = f" - Called from {frame.name} at line {frame.lineno}"
                break

        logger.warning(f"[Repair.__init__] 🛠️ CREATING NEW REPAIR OBJECT with repair_delay={repair_delay}{caller_info}")

        self.time_obj = time_obj  # ✅ Store simulation time object

        # === Validate core parameters ===
        if repair_delay is None or np.isnan(repair_delay):
            raise ValueError("[Repair.__init__] repair_delay must be defined and numeric.")

        if sitedict is None:
            raise AttributeError("[Repair.__init__] `sitedict` is required but missing.")

        # === Assign core attributes ===
        self.emissions = emissions
        self.repair_delay = float(repair_delay)
        logger.warning(f"[Repair.__init__] 🔍 repair_delay received = {repair_delay}, stored as = {self.repair_delay}")

        self.name = name if name is not None else "repair"
        self.repair_rules = repair_rules
        self.repair_infrastructure = repair_infrastructure
        self.sitedict = sitedict

        # === Optional threshold-based logic ===
        self.flux_threshold = flux_threshold
        self.flux_threshold_delay = flux_threshold_delay

        # === Initialize counters ===
        self.to_repair = []
        self._repair_counter = ResultDiscrete(units='Count')
        self.repair_cost = ResultDiscrete(units='USD')

        # === NEW: Initialize scheduled repairs list with UUID format ===
        self.scheduled_repairs = []  # Format: [(repair_time, site_key, emission_idx, emission_uuid), ...]

        # === NEW: Initialize repair log ===
        self.repair_log = []

        # === NEW: Initialize list to track detection technologies ===
        self.tech_objects = []

        logger.info(f"[Repair.__init__] Initialized Repair: delay={self.repair_delay} sec(s), "
                    f"flux_threshold={self.flux_threshold}, flux_delay={self.flux_threshold_delay}")

        # Log information about emission UUIDs for debugging
        self._log_emission_uuids()

        #########################################
        # At the end, add:
        self.repair_strategy = repair_strategy or "instant"  # Default to instant
        self.crew_visit_interval = crew_visit_interval or 200
        self.pending_repairs = [] if self.repair_strategy == "crew" else []

        # Just log what mode we're in
        if self.repair_strategy == "crew":
            logger.warning(
                f"[Repair.__init__] CREW MODE: Visits every {self.crew_visit_interval}s, ignoring repair_delay")
        else:
            logger.warning(f"[Repair.__init__] INSTANT MODE: Using repair_delay={self.repair_delay}s")
        ########################################

        # Log repair object memory address for tracking shared instances
        logger.warning(
            f"[Repair.__init__] 🧿 Repair object created with ID={id(self)}, name='{self.name}', delay={self.repair_delay}")

    def queue_repair(self, site, comp_key, current_time):
        """
        Queue a repair to be applied after self.repair_delay (instant) or at next crew visit (crew).
        """
        site_obj = self.sitedict[site]["parameters"]
        site_df = site_obj.emissions_df

        match = site_df[site_df["comp_key"] == comp_key]

        if match.empty:
            raise ValueError(f"[Repair.queue_repair] No emission found for comp_key={comp_key} in site={site}")

        idx = match.index[0]
        uuid = match.at[idx, "emission_uuid"]

        # Branch based on strategy
        if self.repair_strategy == "crew":
            # NEW: Store for crew visit (no repair_delay used)
            self.pending_repairs.append((site, idx, uuid, current_time))
            next_visit = ((int(current_time) // self.crew_visit_interval) + 1) * self.crew_visit_interval

            logger.critical(
                f"[🧪 queue_repair] CREW MODE - Queued: comp_key={comp_key}, site={site}, uuid={uuid}, next_visit=t{next_visit}")
            logger.critical(
                f"[CREW] Added to pending_repairs (count={len(self.pending_repairs)}), will be fixed at t={next_visit}")

            # Also add traceback for crew mode
            import traceback
            logger.critical(f"[CREW] CALLED FROM: {traceback.format_stack()[-2].strip()}")

        else:
            # EXISTING: Your current instant mode code - EXACTLY AS IT WAS
            repair_time = current_time + self.repair_delay

            logger.critical(
                f"[🧪 queue_repair] Queued: comp_key={comp_key}, site={site}, uuid={uuid}, repair_time={repair_time}")
            # self.scheduled_repairs.append((repair_time, site, idx, uuid))

            # REPLACE IT WITH THESE LINES:
            logger.critical(f"[BABY_STEP_21] queue_repair adding: site={site}, UUID={uuid}, repair_time={repair_time}")
            import traceback
            logger.critical(f"[BABY_STEP_21] CALLED FROM: {traceback.format_stack()[-2].strip()}")
            self.scheduled_repairs.append((repair_time, site, idx, uuid))

    # Commented 09/05/2025. This works for repair delay and repairing per component
    # def queue_repair(self, site, comp_key, current_time):
    #     """
    #     Queue a repair to be applied after self.repair_delay.
    #     """
    #     site_obj = self.sitedict[site]["parameters"]
    #     site_df = site_obj.emissions_df
    #
    #     match = site_df[site_df["comp_key"] == comp_key]
    #
    #     if match.empty:
    #         raise ValueError(f"[Repair.queue_repair] No emission found for comp_key={comp_key} in site={site}")
    #
    #     idx = match.index[0]
    #     uuid = match.at[idx, "emission_uuid"]
    #     repair_time = current_time + self.repair_delay
    #
    #     logger.critical(
    #         f"[🧪 queue_repair] Queued: comp_key={comp_key}, site={site}, uuid={uuid}, repair_time={repair_time}")
    #     # self.scheduled_repairs.append((repair_time, site, idx, uuid))
    #
    #     # REPLACE IT WITH THESE LINES:
    #     logger.critical(f"[BABY_STEP_21] queue_repair adding: site={site}, UUID={uuid}, repair_time={repair_time}")
    #     import traceback
    #     logger.critical(f"[BABY_STEP_21] CALLED FROM: {traceback.format_stack()[-2].strip()}")
    #     self.scheduled_repairs.append((repair_time, site, idx, uuid))



    def _log_emission_uuids(self):
        """Log UUIDs for all emissions to assist in debugging."""
        if not hasattr(self, 'emissions') or not hasattr(self.emissions, 'emissions'):
            logger.warning("[Repair._log_emission_uuids] No emissions available to log")
            return

        emission_df = self.emissions.emissions
        if "emission_uuid" not in emission_df.columns:
            logger.warning("[Repair._log_emission_uuids] Emissions dataframe missing UUID column")
            return

        uuid_counts = len(emission_df["emission_uuid"].unique())
        total_emissions = len(emission_df)

        logger.info(f"[Repair._log_emission_uuids] Found {uuid_counts} unique UUIDs among {total_emissions} emissions")

        # Log sample UUIDs for reference
        sample_uuids = emission_df[["emission_uuid", "comp_key"]].head(5).to_dict(orient='records')
        logger.info(f"[Repair._log_emission_uuids] Sample emission UUIDs: {sample_uuids}")

    def _validate_emission_uuid(self, site_key, emission_idx):
        """
        Validates that an emission has a UUID and returns it.

        Args:
            site_key (str): Site identifier
            emission_idx (int): Index of emission in site's dataframe

        Returns:
            str or None: UUID if found, None otherwise
        """
        if site_key not in self.sitedict:
            logger.warning(f"[Repair._validate_emission_uuid] Site '{site_key}' not found")
            return None

        site_data = self.sitedict[site_key]["parameters"]
        emissions_df = getattr(site_data, "emissions_df", None)

        if emissions_df is None or emissions_df.empty:
            logger.warning(f"[Repair._validate_emission_uuid] No emissions data for site {site_key}")
            return None

        if emission_idx not in emissions_df.index:
            logger.warning(f"[Repair._validate_emission_uuid] Invalid emission index {emission_idx}")
            return None

        if "emission_uuid" not in emissions_df.columns:
            logger.error(f"[Repair._validate_emission_uuid] emissions_df missing required emission_uuid column")
            return None

        emission_uuid = emissions_df.at[emission_idx, "emission_uuid"]
        if not emission_uuid:
            logger.error(f"[Repair._validate_emission_uuid] Missing UUID for emission {emission_idx}")
            return None

        return emission_uuid

    @property
    def repair_count(self):
        """Return the number of repairs completed."""
        if hasattr(self, '_repair_count'):
            return self._repair_count
        return 0

    def apply_scheduled_repairs(self, current_time):
        """
        Applies any repairs that are scheduled for the current simulation time.
        Uses emission UUIDs to reliably identify emissions regardless of index changes.
        """
        logger.critical(f"[BABY_STEP_21] ⏰ ENTERED apply_scheduled_repairs() at t={current_time:.2f}")

        # NEW: Handle crew visits FIRST (only if in crew mode)
        if hasattr(self, 'repair_strategy') and self.repair_strategy == "crew":
            if current_time > 0 and current_time % self.crew_visit_interval == 0:
                logger.critical(f"[CREW_VISIT] 🚐 Crew arrival at t={current_time}")

                if hasattr(self, 'pending_repairs') and self.pending_repairs:
                    logger.critical(f"[CREW_VISIT] Processing {len(self.pending_repairs)} pending repairs")

                    # Process all pending repairs
                    for site_key, emission_idx, emission_uuid, detection_time in self.pending_repairs:
                        wait_time = current_time - detection_time
                        logger.critical(
                            f"[CREW_VISIT] Repairing UUID={emission_uuid}, detected at t={detection_time}, waited {wait_time}s"
                        )

                        # Use _finalize_repair just like instant mode does
                        success = self._finalize_repair(site_key, emission_uuid, current_time)
                        if success:
                            logger.info(f"[CREW_VISIT] ✅ Crew repaired {emission_uuid}")
                        else:
                            logger.warning(f"[CREW_VISIT] ❌ Failed to repair {emission_uuid}")

                    # Clear pending repairs after crew visit
                    self.pending_repairs = []
                    logger.critical(f"[CREW_VISIT] 🚐 Crew visit complete at t={current_time}")
                else:
                    logger.critical(f"[CREW_VISIT] 🚐 Crew arrived but no pending repairs")

                return  # Exit early for crew mode - skip all the instant repair logic below

        # ============= EVERYTHING BELOW IS YOUR EXACT ORIGINAL CODE =============

        logger.critical(f"[BABY_STEP_16] apply_scheduled_repairs called at t={current_time}")
        # ADD THIS NEW LINE:
        logger.critical(f"[BABY_STEP_17] Scheduled repairs list: {self.scheduled_repairs}")

        logger.critical(
            f"[🧬 ID CHECK] [apply_scheduled_repairs] Self ID: {id(self)}, Name: {getattr(self, 'name', 'unnamed')}"
        )

        if not hasattr(self, "scheduled_repairs"):
            self.scheduled_repairs = []

        # Log repair object ID and total scheduled repairs
        logger.warning(
            f"[apply_scheduled_repairs] Repair object ID: {id(self)}, name: {self.name if hasattr(self, 'name') else 'unnamed'}")
        logger.warning(f"[apply_scheduled_repairs] Total scheduled repairs: {len(self.scheduled_repairs)}")
        logger.warning(f"[apply_scheduled_repairs] Current time: {current_time:.5f}, repair_delay: {self.repair_delay}")

        # Show the first few scheduled repairs in order of repair time
        if self.scheduled_repairs:
            sorted_repairs = sorted(self.scheduled_repairs, key=lambda x: x[0])
            logger.warning(f"[apply_scheduled_repairs] Showing first {min(5, len(sorted_repairs))} scheduled repairs:")
            for i, (repair_time, site_key, emission_idx, emission_uuid) in enumerate(sorted_repairs[:5]):
                time_diff = repair_time - current_time
                logger.warning(
                    f"[apply_scheduled_repairs] #{i + 1}: time={repair_time:.5f}, delta={time_diff:.5f}, site={site_key}, uuid={emission_uuid}")

        epsilon = 1e-4
        # Find repairs that are due now - format: (repair_time, site_key, emission_idx, emission_uuid)
        to_apply = [entry for entry in self.scheduled_repairs if
                    abs(current_time - entry[0]) <= epsilon or current_time > entry[0]]

        for scheduled_time, site_key, emission_idx, emission_uuid in self.scheduled_repairs:
            logger.debug(
                f"[apply_scheduled_repairs] 🔍 Scheduled repair review: site={site_key}, uuid={emission_uuid}, "
                f"scheduled_time={scheduled_time:.5f}, current_time={current_time:.5f}, "
                f"match={abs(current_time - scheduled_time) <= epsilon or current_time > scheduled_time}"
            )

        if not to_apply:
            logger.info(f"[apply_scheduled_repairs] ⏭ No repairs due at t={current_time:.5f}")
            return

        logger.warning(f"[apply_scheduled_repairs] 🔎 Found {len(to_apply)} repairs to apply at time {current_time:.5f}")

        for scheduled_time, site_key, emission_idx, emission_uuid in to_apply:
            logger.warning(
                f"[apply_scheduled_repairs] 🔍 Scheduled repair matched: site={site_key}, uuid={emission_uuid}, "
                f"scheduled_time={scheduled_time:.5f}, current_time={current_time:.5f}"
            )

        for repair_time, site_key, emission_idx, emission_uuid in to_apply:
            logger.warning(
                f"[apply_scheduled_repairs] 🛠 Finalizing repair for site={site_key}, uuid={emission_uuid}, "
                f"repair_time={repair_time:.5f}, current_time={current_time:.5f}"
            )
            delay = current_time - repair_time
            logger.critical(
                f"[🕒 REPAIR TIMING] Emission={emission_uuid} scheduled={repair_time}, "
                f"applied={current_time}, delay={delay:.2f}s"
            )

            # Apply the repair using UUID
            success = self._finalize_repair(site_key, emission_uuid, repair_time)
            if success:
                logger.info(f"[apply_scheduled_repairs] ✅ Successfully applied repair for emission {emission_uuid}")
            else:
                logger.warning(f"[apply_scheduled_repairs] ❌ Failed to apply repair for emission {emission_uuid}")

            # Diagnostic only !
            site_df = self.sitedict[site_key]["parameters"].emissions_df
            global_df = self.emissions.emissions

            logger.critical(
                f"[🧪 POST-REPAIR ID CHECK] UUID={emission_uuid} → site_df ID={id(site_df)}, global_df ID={id(global_df)}")

            # Check the actual row values too
            site_row = site_df[site_df["emission_uuid"] == emission_uuid].to_dict("records")
            global_row = global_df[global_df["emission_uuid"] == emission_uuid].to_dict("records")

            logger.critical(f"[🧪 POST-REPAIR SITE ROW] {site_row}")
            logger.critical(f"[🧪 POST-REPAIR GLOBAL ROW] {global_row}")
            # Diagnostic only!

        # Remove applied repairs from the schedule
        before_cleanup = len(self.scheduled_repairs)
        self.scheduled_repairs = [entry for entry in self.scheduled_repairs if current_time < entry[0]]
        after_cleanup = len(self.scheduled_repairs)

        logger.info(
            f"[apply_scheduled_repairs] 🧹 Cleaned up scheduled repairs → before: {before_cleanup}, after: {after_cleanup}"
        )

    # Commented 09/05/2025 AT 12:57 PM. This works for the repairs using repair delay and the repair of per component
    # def apply_scheduled_repairs(self, current_time):
    #     """
    #     Applies any repairs that are scheduled for the current simulation time.
    #     Uses emission UUIDs to reliably identify emissions regardless of index changes.
    #     """
    #     logger.critical(f"[BABY_STEP_21] ⏰ ENTERED apply_scheduled_repairs() at t={current_time:.2f}")
    #
    #     logger.critical(f"[BABY_STEP_16] apply_scheduled_repairs called at t={current_time}")
    #     # ADD THIS NEW LINE:
    #     logger.critical(f"[BABY_STEP_17] Scheduled repairs list: {self.scheduled_repairs}")
    #
    #     logger.critical(
    #         f"[🧬 ID CHECK] [apply_scheduled_repairs] Self ID: {id(self)}, Name: {getattr(self, 'name', 'unnamed')}"
    #     )
    #
    #     if not hasattr(self, "scheduled_repairs"):
    #         self.scheduled_repairs = []
    #
    #     # Log repair object ID and total scheduled repairs
    #     logger.warning(
    #         f"[apply_scheduled_repairs] Repair object ID: {id(self)}, name: {self.name if hasattr(self, 'name') else 'unnamed'}")
    #     logger.warning(f"[apply_scheduled_repairs] Total scheduled repairs: {len(self.scheduled_repairs)}")
    #     logger.warning(f"[apply_scheduled_repairs] Current time: {current_time:.5f}, repair_delay: {self.repair_delay}")
    #
    #     # Show the first few scheduled repairs in order of repair time
    #     if self.scheduled_repairs:
    #         sorted_repairs = sorted(self.scheduled_repairs, key=lambda x: x[0])
    #         logger.warning(f"[apply_scheduled_repairs] Showing first {min(5, len(sorted_repairs))} scheduled repairs:")
    #         for i, (repair_time, site_key, emission_idx, emission_uuid) in enumerate(sorted_repairs[:5]):
    #             time_diff = repair_time - current_time
    #             logger.warning(
    #                 f"[apply_scheduled_repairs] #{i + 1}: time={repair_time:.5f}, delta={time_diff:.5f}, site={site_key}, uuid={emission_uuid}")
    #
    #     epsilon = 1e-4
    #     # Find repairs that are due now - format: (repair_time, site_key, emission_idx, emission_uuid)
    #     to_apply = [entry for entry in self.scheduled_repairs if
    #                 abs(current_time - entry[0]) <= epsilon or current_time > entry[0]]
    #
    #     for scheduled_time, site_key, emission_idx, emission_uuid in self.scheduled_repairs:
    #         logger.debug(
    #             f"[apply_scheduled_repairs] 🔍 Scheduled repair review: site={site_key}, uuid={emission_uuid}, "
    #             f"scheduled_time={scheduled_time:.5f}, current_time={current_time:.5f}, "
    #             f"match={abs(current_time - scheduled_time) <= epsilon or current_time > scheduled_time}"
    #         )
    #
    #     if not to_apply:
    #         logger.info(f"[apply_scheduled_repairs] ⏭ No repairs due at t={current_time:.5f}")
    #         return
    #
    #     logger.warning(f"[apply_scheduled_repairs] 🔎 Found {len(to_apply)} repairs to apply at time {current_time:.5f}")
    #
    #     for scheduled_time, site_key, emission_idx, emission_uuid in to_apply:
    #         logger.warning(
    #             f"[apply_scheduled_repairs] 🔍 Scheduled repair matched: site={site_key}, uuid={emission_uuid}, "
    #             f"scheduled_time={scheduled_time:.5f}, current_time={current_time:.5f}"
    #         )
    #
    #     for repair_time, site_key, emission_idx, emission_uuid in to_apply:
    #         logger.warning(
    #             f"[apply_scheduled_repairs] 🛠 Finalizing repair for site={site_key}, uuid={emission_uuid}, "
    #             f"repair_time={repair_time:.5f}, current_time={current_time:.5f}"
    #         )
    #         delay = current_time - repair_time
    #         logger.critical(
    #             f"[🕒 REPAIR TIMING] Emission={emission_uuid} scheduled={repair_time}, "
    #             f"applied={current_time}, delay={delay:.2f}s"
    #         )
    #
    #         # Apply the repair using UUID
    #         success = self._finalize_repair(site_key, emission_uuid, repair_time)
    #         if success:
    #             logger.info(f"[apply_scheduled_repairs] ✅ Successfully applied repair for emission {emission_uuid}")
    #         else:
    #             logger.warning(f"[apply_scheduled_repairs] ❌ Failed to apply repair for emission {emission_uuid}")
    #
    #         # Diagnostic only !
    #         site_df = self.sitedict[site_key]["parameters"].emissions_df
    #         global_df = self.emissions.emissions
    #
    #         logger.critical(
    #             f"[🧪 POST-REPAIR ID CHECK] UUID={emission_uuid} → site_df ID={id(site_df)}, global_df ID={id(global_df)}")
    #
    #         # Check the actual row values too
    #         site_row = site_df[site_df["emission_uuid"] == emission_uuid].to_dict("records")
    #         global_row = global_df[global_df["emission_uuid"] == emission_uuid].to_dict("records")
    #
    #         logger.critical(f"[🧪 POST-REPAIR SITE ROW] {site_row}")
    #         logger.critical(f"[🧪 POST-REPAIR GLOBAL ROW] {global_row}")
    #         # Diagnostic only!
    #
    #     # Remove applied repairs from the schedule
    #     before_cleanup = len(self.scheduled_repairs)
    #     self.scheduled_repairs = [entry for entry in self.scheduled_repairs if current_time < entry[0]]
    #     after_cleanup = len(self.scheduled_repairs)
    #
    #     logger.info(
    #         f"[apply_scheduled_repairs] 🧹 Cleaned up scheduled repairs → before: {before_cleanup}, after: {after_cleanup}"
    #     )

    def _finalize_repair(self, site_key, emission_uuid, repair_time):
        """
        Finalize a repair by updating the emission record using its UUID.

        Args:
            site_key (str): Site identifier
            emission_uuid (str): UUID of the emission to repair
            repair_time (float): Time at which the repair is completed
        """
        # ADD THIS AS THE VERY FIRST LINE:
        logger.critical(f"[BABY_STEP_15] _finalize_repair called for UUID={emission_uuid}")

        # ADD THIS NEW LINE:
        logger.critical(
            f"[BABY_STEP_20] Repair object ID={id(self)}, scheduled_repairs_count={len(self.scheduled_repairs)}")

        if site_key not in self.sitedict:
            logger.warning(f"[Repair._finalize_repair_by_uuid] Site '{site_key}' not found")
            return False

        site_data = self.sitedict[site_key]["parameters"]
        emissions_df = getattr(site_data, "emissions_df", None)

        if emissions_df is None or emissions_df.empty:
            logger.warning(f"[Repair._finalize_repair_by_uuid] No emissions data for site {site_key}")
            return False

        # Ensure the emissions_df has the emission_uuid column
        if "emission_uuid" not in emissions_df.columns:
            logger.error(f"[Repair._finalize_repair_by_uuid] emissions_df missing required emission_uuid column")
            return False

        # Find the emission by UUID
        matching_emissions = emissions_df[emissions_df["emission_uuid"] == emission_uuid]

        if matching_emissions.empty:
            logger.warning(
                f"[Repair._finalize_repair_by_uuid] No emission with UUID {emission_uuid} found at site {site_key}")
            return False

        # Get the current index of the emission
        emission_idx = matching_emissions.index[0]

        # Check if already repaired
        if matching_emissions.iloc[0]["repaired"]:
            logger.warning(f"[Repair._finalize_repair_by_uuid] Emission {emission_uuid} already marked as repaired")
            return False

        # Update the emission in the site's dataframe
        # emissions_df.at[emission_idx, "repaired"] = True
        # emissions_df.at[emission_idx, "end_time"] = repair_time

        # Update the emission in the site's dataframe - only shorten if repair is earlier
        current_end_time = emissions_df.at[emission_idx, "end_time"]
        emissions_df.at[emission_idx, "repaired"] = True

        # Only update end_time if repair happens before natural end
        if repair_time < current_end_time:
            emissions_df.at[emission_idx, "end_time"] = repair_time
            print(f"REPAIR SHORTENED: UUID={emission_uuid}, {current_end_time} -> {repair_time}")
        else:
            print(f"REPAIR TOO LATE: UUID={emission_uuid}, repair_time={repair_time} >= current_end={current_end_time}")

        # If repair_time >= current_end_time, keep the original end_time
        #
        # site_data.emissions_df = emissions_df  # ✅ Force site to use updated DataFrame
        # logger.critical(
        #     f"[SYNC PATCH] 🔁 Forced reassignment: site_data.emissions_df now ID={id(site_data.emissions_df)}")
        # logger.critical(
        #     f"[SYNC PATCH] 🧪 site_df equals global_df? {site_data.emissions_df is self.emissions.emissions}")

        # Update the global emissions dataframe
        global_df = self.emissions.emissions

        # 🧪 ID Check (insert this block right here)
        logger.critical(f"[🧪 ID CHECK] site_df ID = {id(emissions_df)}")
        logger.critical(f"[🧪 ID CHECK] global_df ID = {id(global_df)}")
        logger.critical(f"[🧪 ID CHECK] Match = {emissions_df is global_df}")

        logger.warning(f"[repair_emission_by_index] GLOBAL_DF object id: {id(global_df)}")

        # === DIAGNOSTIC COMPARISON ===
        logger.critical(f"[Repair._finalize_repair_by_uuid] 🔬 global_df ID = {id(global_df)}")
        logger.critical(f"[Repair._finalize_repair_by_uuid] 🔬 self.emissions ID = {id(self.emissions)}")
        if hasattr(self.emissions, 'emissions'):
            logger.critical(
                f"[Repair._finalize_repair_by_uuid] 🔬 self.emissions.emissions ID = {id(self.emissions.emissions)}")
        # Diagnostics ends here

        # Ensure global_df has emission_uuid column
        if "emission_uuid" not in global_df.columns:
            logger.error(f"[Repair._finalize_repair_by_uuid] global_df missing required emission_uuid column")
            return False

        # Find and update the emission in the global dataframe
        global_mask = (global_df["emission_uuid"] == emission_uuid)
        matching_count = global_mask.sum()

        if matching_count > 0:
            global_df.loc[global_mask, "repaired"] = True

            # Only update end_time if repair happens before the natural end
            current_end_time = global_df.loc[global_mask, "end_time"].iloc[0]
            if repair_time < current_end_time:
                global_df.loc[global_mask, "end_time"] = repair_time
                print(f"GLOBAL REPAIR SHORTENED: UUID={emission_uuid}")
            else:
                print(f"GLOBAL REPAIR TOO LATE: UUID={emission_uuid}")

            logger.info(
                f"[Repair._finalize_repair_by_uuid] Updated {matching_count} rows in global emissions dataframe")
        # if matching_count > 0:
        #     global_df.loc[global_mask, "repaired"] = True
        #     global_df.loc[global_mask, "end_time"] = repair_time
        #     logger.info(
        #         f"[Repair._finalize_repair_by_uuid] Updated {matching_count} rows in global emissions dataframe")
        else:
            logger.warning(f"[Repair._finalize_repair_by_uuid] No matching emission found in global dataframe")
            return False

        # Update the repair log
        for repair_entry in self.repair_log:
            logger.warning(
                f"[Repair._finalize_repair_by_uuid] Checking repair log entry: "
                f"{repair_entry.get('emission_uuid')} (repaired={repair_entry.get('repaired')})"
            )

            if repair_entry.get("emission_uuid") == emission_uuid and not repair_entry.get("repaired", False):
                repair_entry["repaired"] = True
                logger.info(f"[Repair._finalize_repair_by_uuid] Updated repair log for emission {emission_uuid}")
                break
        logger.critical(
            f"[DEBUG FINALIZE] At t={repair_time:.2f}, repairing UUID={emission_uuid} → confirmed delay from detection"
        )

        logger.info(
            f"[Repair._finalize_repair_by_uuid] Successfully repaired emission {emission_uuid} at site {site_key}")
        return True

    def repair(self, time, emissions):
        """
        Adjusts the emission end time based on the current time and the repair delay time.
        Repairs emissions that meet the criteria defined by repair rules.

        :param time: a Time object
        :param emissions: an Emission object
        :return: None
        """
        # ADD THIS AS THE VERY FIRST LINE:
        logger.critical(f"[BABY_STEP_14] repair() method called at t={time.current_time}")

        # Diagnostic logging to track repair_count type
        logging.error(f"[Repair.repair] DIAGNOSTIC - repair_count type: {type(self.repair_count)}")
        logging.error(f"[Repair.repair] DIAGNOSTIC - repair_count value: {self.repair_count}")
        logging.error(
            f"[Repair.repair] DIAGNOSTIC - self attributes: {[attr for attr in dir(self) if not attr.startswith('__')]}")
        logging.debug(f"[Repair.repair] Invoked at time={time.current_time} with current queue: {self.to_repair}")

        # Ensure repair queue is not empty
        if not self.to_repair:
            logging.info("[Repair.repair] Repair queue is empty. No repairs processed.")
            return

        # Get the current time
        current_time = time.current_time
        identified_leaks = self.to_repair

        # Log structure and contents of emissions DataFrame
        logging.debug(f"Columns in emissions DataFrame: {emissions.emissions.columns}")
        logging.debug(f"Current repair queue: {identified_leaks}")

        # Skip the specialized rules and just use the standard repair delay
        logging.info(f"[Repair.repair] Using standard repair delay of {self.repair_delay} hours")

        # Calculate repair_time using the standard repair_delay
        repair_time = current_time + self.repair_delay

        # Filter emissions using repair conditions
        rep_cond = emissions.emissions.index.isin(self.to_repair) & \
                   (emissions.emissions.end_time >= current_time) & \
                   (emissions.emissions.reparable)

        # Additional filtering conditions
        filtered_frame = emissions.emissions.loc[
            rep_cond &
            (emissions.emissions.start_time <= current_time) &
            (emissions.emissions.end_time > current_time)
            ]

        # Log the filtered emissions that meet repair conditions
        logging.debug(f"Filtered emissions for repair:\n{filtered_frame}")

        ##################
        # Update repair_time and repair status for eligible rows
        for index, row in filtered_frame.iterrows():
            emissions.emissions.loc[
                (emissions.emissions.index == index) &
                (emissions.emissions.end_time >= repair_time),
                ["end_time", "repaired"]
            ] = [repair_time, True]
            logging.warning(f"[Repair.repair] REPAIRED emission {index}: end_time={repair_time}, repaired=True")

            # Add this code to verify the repair in both the global and site-specific dataframes
            logging.error(
                f"[Repair.repair] VERIFYING REPAIR: Global DF - index {index}, repaired={emissions.emissions.at[index, 'repaired']}, end_time={emissions.emissions.at[index, 'end_time']}")

            # Also update the matching row in site-specific dataframes
            for site_key, site_entry in self.sitedict.items():
                site_obj = site_entry.get("parameters")
                if hasattr(site_obj, "emissions_df") and index in site_obj.emissions_df.index:
                    site_obj.emissions_df.at[index, "end_time"] = repair_time
                    site_obj.emissions_df.at[index, "repaired"] = True
                    logging.error(
                        f"[Repair.repair] UPDATED site {site_key} emissions_df - index {index}, repaired={site_obj.emissions_df.at[index, 'repaired']}, end_time={site_obj.emissions_df.at[index, 'end_time']}")

            # Add tracking of dataframe IDs
            logging.error(f"[Repair.repair] TRACKING - Global emissions DF ID: {id(emissions.emissions)}")
            for site_key, site_entry in self.sitedict.items():
                site_obj = site_entry.get("parameters")
                if hasattr(site_obj, "emissions_df"):
                    logging.error(
                        f"[Repair.repair] TRACKING - Site {site_key} emissions DF ID: {id(site_obj.emissions_df)}")
                    # Check if global DF and site DF are the same object
                    if hasattr(emissions, 'emissions') and id(emissions.emissions) == id(site_obj.emissions_df):
                        logging.error(
                            f"[Repair.repair] TRACKING - Site {site_key} emissions DF is the SAME OBJECT as global DF")
                    else:
                        logging.error(
                            f"[Repair.repair] TRACKING - Site {site_key} emissions DF is a DIFFERENT OBJECT from global DF")

        # Track repair counts and costs
        repair_count = len(filtered_frame)
        repair_cost = filtered_frame["repair_cost"].sum() if "repair_cost" in filtered_frame.columns else 0.0

        if repair_count > 0:
            # Use the _repair_counter attribute which is a ResultDiscrete object
            self._repair_counter.append_entry([repair_time, repair_count])
            self.repair_cost.append_entry([repair_time, repair_cost])

            # Update the repair_count property (which is an integer) if needed
            if hasattr(self, '_repair_count'):
                self._repair_count += repair_count
            else:
                self._repair_count = repair_count

            logging.warning(f"[Repair.repair] Scheduled {repair_count} repairs at time {repair_time}")

        # Clear the repair queue
        self.to_repair = []
        logging.debug(f"[Repair.repair] Repair queue cleared.")

    def repair_emission_by_index(self, site_key, emission_idx, current_time):
        """
        Repairs a specific emission in the site's emissions_df based on its row index.
        Updates the end_time of the emission to reflect repair and marks it as repaired.
        Ensures that both site-specific and global emissions dataframes are synchronized.
        """
        # ADD THIS AS THE VERY FIRST LINE:
        import traceback
        # print(f"[DEBUG:INDIVIDUAL_REPAIR] Called for site={site_key}, idx={emission_idx}, t={current_time}", flush=True)
        # print(f"[DEBUG:INDIVIDUAL_REPAIR] Caller: {traceback.extract_stack()[-2]}", flush=True)

        logger.critical(f"[BABY_STEP_18] repair_emission_by_index called at t={current_time}")
        logger.critical(f"[BABY_STEP_18] CALLER: {traceback.format_stack()[-2].strip()}")
        logger.critical(
            f"[🧬 ID CHECK] [repair_emission_by_index] Self ID: {id(self)}, Name: {getattr(self, 'name', 'unnamed')}"
        )

        logger.critical(
            f"[🕵️ GLOBAL REPAIR ENTRY] Called with site={site_key}, emission_idx={emission_idx}, current_time={current_time}"
        )

        logger.critical(
            f"[repair_emission_by_index] 🚨 ENTERED for {site_key}, emission_idx={emission_idx}, t={current_time}"
        )

        logger.warning(f"[repair_emission_by_index] global_df ID: {id(self.emissions.emissions)}")

        # Add tech information for better tracing
        tech_names = []
        if hasattr(self, 'tech_objects') and self.tech_objects:
            tech_names = [getattr(tech, 'name', f"unknown_tech_{i}") for i, tech in enumerate(self.tech_objects)]

        logger.warning(
            f"[repair_emission_by_index] REPAIR ATTEMPT called for site {site_key}, emission {emission_idx} "
            f"by repair object {id(self)} (delay={self.repair_delay})"
        )
        logger.warning(f"[repair_emission_by_index] This repair object is used by technologies: {tech_names}")

        if site_key not in self.sitedict:
            logger.warning(f"[repair_emission_by_index] Site '{site_key}' not found in sitedict")
            return False

        # Fetch site‐level emissions
        site_data = self.sitedict[site_key]["parameters"]
        emissions_df = site_data.get_emissions_df()
        logger.info(f"[repair_emission_by_index] Got fresh emissions for site {site_key}, count: {len(emissions_df)}")

        if emission_idx not in emissions_df.index:
            logger.warning(f"[repair_emission_by_index] Invalid emission index {emission_idx} at site {site_key}")
            return False

        # Pre‐repair snapshot
        current_state = emissions_df.loc[emission_idx].to_dict()
        logger.warning(f"[repair_emission_by_index] BEFORE REPAIR - Emission state: {current_state}")

        # NEW: Explicit logging of the emission's repaired status before scheduling
        logger.warning(
            f"[🧪 REPAIR ATTEMPT CHECK] At t={current_time}, comp_key={current_state.get('comp_key')}, "
            f"UUID={current_state.get('emission_uuid')}, repaired={current_state.get('repaired')}, "
            f"end_time={current_state.get('end_time')}"
        )

        # Determine repair_time
        if hasattr(current_time, "current_time"):
            time_value = current_time.current_time
        else:
            time_value = float(current_time)
        repair_delay = self.repair_delay
        repair_time = time_value + repair_delay

        logger.info(
            f"[repair_emission_by_index] ⏱️ Delay logic → current_time={time_value:.2f}, "
            f"repair_delay={repair_delay:.2f}, scheduled_repair_time={repair_time:.2f}"
        )

        # Check simulation end
        if hasattr(self, 'time_obj') and hasattr(self.time_obj, 'end_time') and repair_time > self.time_obj.end_time:
            logger.warning(
                f"[repair_emission_by_index] ⚠️ Repair time ({repair_time:.2f}) exceeds simulation end "
                f"time ({self.time_obj.end_time:.2f}) - aborting"
            )
            return False

        # Schedule
        emission_uuid = emissions_df.at[emission_idx, "emission_uuid"]

        # Skip if this emission is already marked as repaired and end_time is not inf
        if emissions_df.at[emission_idx, "repaired"] and not np.isinf(emissions_df.at[emission_idx, "end_time"]):
            logger.warning(
                f"[repair_emission_by_index] 🔁 Emission UUID={emission_uuid} already repaired at site={site_key} "
                f"→ end_time={emissions_df.at[emission_idx, 'end_time']}, skipping re-scheduling"
            )
            return False

        start_time = emissions_df.at[emission_idx, "start_time"]
        if start_time > time_value:
            logger.warning(
                f"[repair_emission_by_index] ⏭ Emission UUID={emission_uuid} not yet active at t={time_value:.2f} "
                f"(start_time={start_time:.2f}) — skipping repair"
            )
            return False

        if not hasattr(self, "scheduled_repairs"):
            self.scheduled_repairs = []

        # Schedule repair (log and record it)
        logger.warning(
            f"[repair_emission_by_index] ⏳ Repair scheduled at t={repair_time:.2f} for "
            f"site={site_key}, UUID={emission_uuid}"
        )

        self.scheduled_repairs.append((repair_time, site_key, emission_idx, emission_uuid))

        # ADD THIS DEBUG LINE RIGHT AFTER IT:
        logger.critical(
            f"[BABY_STEP_19] Added to schedule: repair_time={repair_time}, site={site_key}, UUID={emission_uuid}")
        import traceback
        logger.critical(f"[BABY_STEP_19] WHO ADDED IT: {traceback.format_stack()[-2].strip()}")

        logger.info(
            f"[repair_emission_by_index] 📅 Scheduled repair at t={repair_time:.2f} for component {emission_uuid} at site {site_key}"
        )
        logger.info("[repair_emission_by_index] ✅ Repair has been queued for future execution — not applied now.")

        if not hasattr(self, "repair_log"):
            self.repair_log = []

        self.repair_log.append({
            "site": site_key,
            "component": emissions_df.at[emission_idx, "comp_key"],
            "equipment": emissions_df.at[emission_idx, "equipment_name"],
            "flux": emissions_df.at[emission_idx, "flux"],
            "start_time": emissions_df.at[emission_idx, "start_time"],
            "scheduled_repair_time": repair_time,
            "emission_uuid": emission_uuid,
            "repaired": False
        })

        # === GLOBAL UPDATE via UUID only ===
        global_df = self.emissions.emissions
        if "emission_uuid" not in global_df.columns:
            logger.error(f"[repair_emission_by_index] global_df missing required emission_uuid column")
            return False

        uuid_mask = global_df["emission_uuid"] == emission_uuid
        if not uuid_mask.any():
            logger.error(f"[repair_emission_by_index] ❌ Global update failed — UUID {emission_uuid} not found")
            return False

        logger.warning(
            f"[repair_emission_by_index] BEFORE UPDATE — global_df match = {global_df.loc[uuid_mask].to_dict(orient='records')}"
        )
        logger.warning(
            f"[repair_emission_by_index] BEFORE UPDATE — site_df[{emission_idx}] = {emissions_df.loc[emission_idx].to_dict()}"
        )

        site_row_id = id(emissions_df.loc[emission_idx])
        global_row_id = id(global_df.loc[uuid_mask].iloc[0])
        logger.critical(
            f"[repair_emission_by_index] 🔍 ID check — site_df row ID = {site_row_id}, global_df row ID = {global_row_id}"
        )

        # ✅ ACTUAL UPDATE
        global_df.loc[uuid_mask, "repaired"] = True
        global_df.loc[uuid_mask, "end_time"] = repair_time
        logger.info(f"[repair_emission_by_index] ✅ Global repair updated via UUID {emission_uuid}")

        # Confirm update worked
        after = global_df.loc[uuid_mask, ["repaired", "end_time"]]
        logger.info(
            f"[repair_emission_by_index] ✅ Updated global_df row(s) for UUID {emission_uuid}: {after.to_dict(orient='records')}")

        # ⚠️ Do NOT update site_df directly — it should re-pull from global_df
        # emissions_df.loc[emission_idx, "repaired"] = True
        # emissions_df.loc[emission_idx, "end_time"] = repair_time
        # logger.info(f"[repair_emission_by_index] 🔄 Skipping direct site_df update — will refresh from global_df instead")

        return True

        # Commented 09/25/2025 AT 11:28 AM
        # # === GLOBAL UPDATE via UUID only ===
        # global_df = self.emissions.emissions
        # if "emission_uuid" not in global_df.columns:
        #     logger.error(f"[repair_emission_by_index] global_df missing required emission_uuid column")
        #     return False
        #
        # uuid_mask = global_df["emission_uuid"] == emission_uuid
        # if not uuid_mask.any():
        #     logger.error(f"[repair_emission_by_index] ❌ Global update failed — UUID {emission_uuid} not found")
        #     return False
        #
        # logger.warning(
        #     f"[repair_emission_by_index] BEFORE UPDATE — global_df match = {global_df.loc[uuid_mask].to_dict(orient='records')}")
        #
        # logger.warning(
        #     f"[repair_emission_by_index] BEFORE UPDATE — site_df[{emission_idx}] = {emissions_df.loc[emission_idx].to_dict()}")
        #
        # site_row_id = id(emissions_df.loc[emission_idx])
        # global_row_id = id(global_df.loc[uuid_mask].iloc[0])
        #
        # logger.critical(
        #     f"[repair_emission_by_index] 🔍 ID check — site_df row ID = {site_row_id}, global_df row ID = {global_row_id}")
        #
        # # global_df.loc[uuid_mask, "repaired"] = True
        # # global_df.loc[uuid_mask, "end_time"] = repair_time
        # # logger.info(f"[repair_emission_by_index] ✅ Global repair updated via UUID {emission_uuid}")
        # #
        # # # Confirm
        # # after = global_df.loc[uuid_mask, ["repaired", "end_time"]]
        # #
        # # ##########################
        # # # Step 4: Update site_df row as well
        # # # emissions_df.loc[emission_idx, "repaired"] = True
        # # # emissions_df.loc[emission_idx, "end_time"] = repair_time
        # # # logger.info(
        # # #     f"[repair_emission_by_index] ✅ Site-level repair synced for index {emission_idx} at site {site_key}")
        # # # Do not update site_df — let it be recomputed from the global DataFrame
        # # logger.info(
        # #     f"[repair_emission_by_index] 🔄 Skipping direct site_df update — will refresh from global_df instead")
        # #
        # # logger.info(f"[repair_emission_by_index] ✅ Updated global_df row(s) for UUID {emission_uuid}:")
        # # logger.info(f"{after.to_dict(orient='records')}")
        #
        # return True

    def repair_equipment(self, site_key, equipment_name, current_time):
        import traceback
        print(f"[LOGGER-FALLBACK] 🚀 Called for site={site_key}, equipment={equipment_name}, t={current_time}",
              flush=True)

        # logger.warning(f"[repair_equipment:PRINT] 🚀 Called for site={site_key}, equipment={equipment_name}, t={current_time}")
        logger.warning(f"[repair_equipment:PRINT] 🚀 Called for site={site_key}, equipment={equipment_name}, t={current_time}")
        logger.warning("[repair_equipment:PRINT] Caller traceback:")
        logger.warning("".join(traceback.format_stack(limit=6)))

        if site_key not in self.sitedict:
            print(f"[repair_equipment:PRINT] ❌ Site '{site_key}' not found in sitedict")
            return 0

        site_data = self.sitedict[site_key]["parameters"]
        emissions_df = site_data.get_emissions_df()

        time_value = float(current_time.current_time) if hasattr(current_time, "current_time") else float(current_time)
        repair_time = time_value + self.repair_delay
        print(f"[repair_equipment:PRINT] ⏱️ Computed repair_time={repair_time} (delay={self.repair_delay})")

        if hasattr(self, 'time_obj') and hasattr(self.time_obj, 'end_time') and repair_time > self.time_obj.end_time:
            print(f"[repair_equipment:PRINT] ⚠️ Repair time {repair_time} exceeds simulation end — skipping")
            return 0

        # Get all unrepaired emissions for this equipment
        active_mask = (
                (emissions_df["equipment_name"] == equipment_name) &
                (emissions_df["repaired"] == False) &
                (emissions_df["start_time"] <= time_value)
        )

        active_emissions = emissions_df[active_mask]
        print(
            f"[repair_equipment:PRINT] 🔍 Found {len(active_emissions)} unrepaired components for equipment={equipment_name}")

        if active_emissions.empty:
            print(f"[repair_equipment:PRINT] ❌ No active emissions found for {equipment_name}")
            return 0

        repaired_count = 0
        for idx, row in active_emissions.iterrows():
            emission_uuid = row["emission_uuid"]
            comp_key = row["comp_key"]

            print(f"[repair_equipment:PRINT] 🧪 Checking emission {comp_key} (UUID={emission_uuid})", flush=True)
            print(f"[repair_equipment:PRINT]   → reparable: {row['reparable']}", flush=True)

            # 🚫 Skip non-reparable emissions (e.g., pneumatics)
            if not bool(row["reparable"]):
                print(f"[repair_equipment:PRINT] ⏭️ Skipping {comp_key} (UUID={emission_uuid}) — not reparable",
                      flush=True)
                continue

            # Skip if already scheduled
            if any(sched[3] == emission_uuid for sched in getattr(self, "scheduled_repairs", [])):
                print(f"[repair_equipment:PRINT] ⏭️ {comp_key} (UUID={emission_uuid}) already scheduled — skipping")
                continue

            # Schedule
            if not hasattr(self, "scheduled_repairs"):
                self.scheduled_repairs = []

            self.scheduled_repairs.append((repair_time, site_key, idx, emission_uuid))
            print(f"[repair_equipment:PRINT] 📅 Scheduled {comp_key} (UUID={emission_uuid}) at t={repair_time}")

            if not hasattr(self, "repair_log"):
                self.repair_log = []

            self.repair_log.append({
                "site": site_key,
                "component": comp_key,
                "equipment": row["equipment_name"],
                "flux": row["flux"],
                "start_time": row["start_time"],
                "scheduled_repair_time": repair_time,
                "emission_uuid": emission_uuid,
                "repaired": False
            })

            repaired_count += 1

        print(
            f"[repair_equipment:PRINT] ✅ Equipment={equipment_name} — scheduled {repaired_count} repairs at SAME repair_time={repair_time}")
        return repaired_count

    def action(self, site_inds=None, emit_inds=None):
        """
        adds emissions to the to_repair queue.
        :param site_inds: not used
        :param emit_inds: A list of emission indexes to repair
        :return: None
        """
        self.to_repair.extend(emit_inds)

    def _add_to_repair_queue(self, site_index, comp_index):
        """
        Add a component to the repair queue if it's not already in the queue.

        :param site_index: Site index
        :param comp_index: Component index
        """
        # Get current time for the repair timestamp
        current_time = 0
        if hasattr(self, 'time') and hasattr(self.time, 'current_time'):
            current_time = self.time.current_time

        # Get repair delay
        repair_delay = 0
        if hasattr(self, 'repair_delay'):
            repair_delay = self.repair_delay

        # Create repair entry
        repair_entry = {
            'site_index': site_index,
            'comp_index': comp_index,
            'repair_time': current_time + repair_delay
        }

        # Ensure repair_queue exists
        if not hasattr(self, 'repair_queue'):
            self.repair_queue = []

        # Check if this component is already in the repair queue
        for entry in self.repair_queue:
            if entry['site_index'] == site_index and entry['comp_index'] == comp_index:
                # Already in queue, don't add it again
                return

        # Add to repair queue
        self.repair_queue.append(repair_entry)

    def export_repair_log(self, output_dir):
        """
        Exports the repair log to a CSV file.
        """
        if not self.repair_log:
            logger.warning("[Repair.export_repair_log] No repairs to export.")
            return

        df = pd.DataFrame(self.repair_log)
        os.makedirs(output_dir, exist_ok=True)

        filename = os.path.join(output_dir, f"repair_log_{self.name}.csv")
        df.to_csv(filename, index=False)

        logger.info(f"[Repair.export_repair_log] 🧾 Repair log saved to: {filename}")
