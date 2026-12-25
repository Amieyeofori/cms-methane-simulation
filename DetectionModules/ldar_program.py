# Portions adapted from FEAST (https://github.com/FEAST-SEDLab/FEAST_PtE), Copyright (c) 2017 Chandler Kemp, MIT License.
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ldar_program.py - Leak Detection and Repair Program Module

This module defines the LDARProgram class, which manages detection methods and repair operations
for methane emissions in oil and gas facilities. It coordinates detection technologies and
repair workflows to simulate leak detection and repair processes.

Author: Oladamola Amieyeofori
Date: March 2025
"""

import logging
import os
import copy
import numpy as np
import pandas as pd
from collections import defaultdict


# Configure module logger
logger = logging.getLogger(__name__)


from DetectionModules.repair import Repair
from EmissionSimModules.result_classes import ResultDiscrete, ResultContinuous


class LDARProgram:
    """
    Leak Detection and Repair (LDAR) Program Manager

    An LDAR program contains one or more detection methods and repair methods. It coordinates:
    - Deployment of detection technologies
    - Processing of detection results
    - Dispatch of repair operations
    - Tracking of costs and emissions throughout the simulation

    Each detection method and repair method determines its own behavior at each time step,
    while the LDAR program manages their coordination and tracks overall results.
    """

    def __init__(self, gas_field, tech_dict=None, mc_num=None, time_obj=None, emissions=None, program_name=None):

    # def __init__(self, gas_field, tech_dict=None, mc_num=None, time_obj=None, emissions=None):

    # def __init__(self, gas_field, tech_dict=None, mc_num=None, time_obj=None):

    # def __init__(self, gas_field, tech_dict=None, mc_num=None):

    # def __init__(self, gas_field, tech_dict=None):
        """
        Initialize the LDAR program with detection methods and a gas field.

        Parameters:
        -----------
        gas_field : GasField object
            The gas field containing sites and emissions to be monitored

        tech_dict : dict, optional
            Dictionary of detection technologies in the format {"name": DetectionMethod}
            Each detection method should have a dispatch_object property that defines
            how it connects to repair methods
        """
        self.gas_field = gas_field  # Reference to the full gas field, including emissions

        # Validate emissions
        if hasattr(gas_field, 'emissions'):
            logger.info(f"[LDARProgram.__init__] Gas field has emissions object: {gas_field.emissions}")

            if hasattr(gas_field.emissions, 'emissions'):
                emission_df = gas_field.emissions.emissions

                if emission_df is None:
                    logger.error("[LDARProgram.__init__] Emissions DataFrame is None!")
                elif emission_df.empty:
                    logger.warning("[LDARProgram.__init__] Emissions DataFrame is empty!")
                else:
                    emission_count = len(emission_df)
                    logger.info(f"[LDARProgram.__init__] Loaded {emission_count} emissions")
                    print(f"[LDARProgram] Emission types:\n{emission_df['comp_name'].value_counts()}")
            else:
                logger.error("[LDARProgram.__init__] emissions object has no 'emissions' DataFrame!")
        else:
            logger.error("[LDARProgram.__init__] gas_field has no 'emissions' attribute!")

        # Initialize storage for tracking results
        self.emissions_timeseries = []
        self.vents_timeseries = []
        self.last_emissions_update_time = None
        self.repair_cost = ResultDiscrete(units='USD')

        # Detection technologies and repair logic
        self.tech_dict = tech_dict if tech_dict else {}
        self.mc_num = mc_num

        self.time = time_obj  # ✅ Stores the Time object (gives access to delta_t, time_vector, etc.)

        self.repair = {}
        self.parameters = {}

        logger.warning(f"[LDARProgram.__init__] Techs received by LDARProgram: {list(self.tech_dict.keys())}")

        # Setup repair objects from tech_dict
        self._initialize_repair_methods()

        logger.info(f"[LDARProgram.__init__] Initialized LDAR Program with {len(self.tech_dict)} detection technologies")

        # self.emissions = gas_field.emissions

        # self.emissions = emissions if emissions is not None else gas_field.emissions

        self.emissions = self.gas_field.emissions

        # ✅ Ensure each dispatch object's emissions points to this same Emission object
        for tech in self.tech_dict.values():
            if hasattr(tech, "dispatch_object") and tech.dispatch_object is not None:
                tech.dispatch_object.emissions = self.emissions
                logger.critical(
                    f"[LDARProgram.__init__] 🔗 Synced dispatch object's emissions to LDARProgram.emissions (ID: {id(self.emissions.emissions)})"
                )

        logger.critical(f"[LDARProgram.__init__] Assigned self.emissions.emissions with ID: {id(self.emissions.emissions)}")

        # Initialize temporal coverage tracking per site
        self.temporal_coverage_tracker = {site_name: [] for site_name in self.gas_field.sites}
        logger.info(
            f"[LDARProgram.__init__] Temporal coverage tracking initialized for {len(self.temporal_coverage_tracker)} sites")

        logger.info(f"[LDARProgram.__init__] Assigned self.emissions for convenience (ID: {id(self.emissions)})")

        self.program_name = program_name

    def save_equipment_temporal_coverage_summary(self):
        """
        Forward method to the detection tech that supports temporal coverage export.
        """
        for tech_name, tech_obj in self.tech_dict.items():
            if hasattr(tech_obj, "save_equipment_temporal_coverage_summary"):
                return tech_obj.save_equipment_temporal_coverage_summary()
        raise AttributeError(
            "[LDARProgram.save_equipment_temporal_coverage_summary] ❌ No detection tech exposes that method"
        )

    def _initialize_repair_methods(self):
        """
        Initialize repair methods by extracting them from the detection technologies' dispatch objects.
        Logs and validates each repair method instance.
        """
        logger.info("[LDARProgram._initialize_repair_methods] Initializing repair methods...")

        for tech_name, tech in self.tech_dict.items():
            if not hasattr(tech, 'dispatch_object'):
                logger.warning(f"[LDARProgram._initialize_repair_methods] Tech '{tech_name}' has no dispatch_object")
                continue

            dispatch_obj = tech.dispatch_object

            if not hasattr(dispatch_obj, 'name'):
                logger.error(
                    f"[LDARProgram._initialize_repair_methods] Dispatch object for '{tech_name}' is missing a 'name' attribute")
                continue

            repair_key = f"{tech_name} {dispatch_obj.name}"

            if repair_key in self.repair:
                logger.warning(
                    f"[LDARProgram._initialize_repair_methods] Duplicate repair key detected: {repair_key}. Skipping.")
                continue

            # Check method existence
            if not hasattr(dispatch_obj, 'repair_emission_by_index') and not hasattr(dispatch_obj, 'action'):
                logger.error(
                    f"[LDARProgram._initialize_repair_methods] Dispatch object '{repair_key}' has no repair logic defined.")
                continue

            self.repair[repair_key] = dispatch_obj
            logger.critical(
                f"[🧬 INIT CHECK] Registered repair object for key '{repair_key}' → ID: {id(dispatch_obj)}, Name: {dispatch_obj.name}"
            )

            logger.info(f"[LDARProgram._initialize_repair_methods] Registered repair method under key: {repair_key}")

            # Diagnostic code to trace repair_delay -- starts
            if hasattr(dispatch_obj, 'repair_delay'):
                logger.info(
                    f"[LDARProgram._initialize_repair_methods] Repair '{repair_key}' has repair_delay: {dispatch_obj.repair_delay}")
            else:
                logger.warning(
                    f"[LDARProgram._initialize_repair_methods] Repair '{repair_key}' has no repair_delay attribute")

    def action(self, current_time_min, gas_field, site_met_data=None):
        """
        Execute detection and
         actions for the current time step.
        This method:
        1. Runs detection for each technology
        2. Processes detected emissions
        3. Dispatches repair operations
        4. Updates repair status
        """

        logger.critical(f"[🧪 VALIDATION ENTRY] At time={current_time_min}")
        logger.critical(f"[🧪 VALIDATION ENTRY] LDARProgram.global_df ID: {id(self.emissions.emissions)}")
        logger.critical(f"[🧪 VALIDATION ENTRY] gas_field.emissions ID: {id(gas_field.emissions)}")
        logger.critical(f"[🧪 VALIDATION ENTRY] gas_field.emissions.emissions ID: {id(gas_field.emissions.emissions)}")

        logger.warning(f"[LDARProgram.action] Running action at time {current_time_min}")

        # Debugging purposes only!
        # ADD THIS DEBUG CHECK AT THE VERY BEGINNING (only runs once at t=0):
        # Run every timestep (for debugging only)
        df = gas_field.emissions.emissions
        pneumatic_emissions = df[df["comp_key"].str.contains("pneumatic", case=False)]
        if len(pneumatic_emissions) > 0 and int(current_time_min) % 100 == 0:  # Every 100 timesteps
            logger.critical(
                f"[DEBUG:PNEUMATIC_CHECK@{current_time_min}] Found {len(pneumatic_emissions)} pneumatic emissions")
            logger.critical(
                f"[DEBUG:PNEUMATIC_CHECK@{current_time_min}] Reparable values: {pneumatic_emissions['reparable'].value_counts().to_dict()}")

        # if int(current_time_min) == 0:
        #     df = gas_field.emissions.emissions
        #     pneumatic_emissions = df[df["comp_key"].str.contains("pneumatic", case=False)]
        #     logger.critical(f"[DEBUG:PNEUMATIC_CHECK] Found {len(pneumatic_emissions)} pneumatic emissions")
        #     logger.critical(
        #         f"[DEBUG:PNEUMATIC_CHECK] Reparable values: {pneumatic_emissions['reparable'].value_counts().to_dict()}")
        #
        #     # Show first few pneumatic emissions
        #     for idx, row in pneumatic_emissions.head(3).iterrows():
        #         logger.critical(f"[DEBUG:PNEUMATIC_CHECK] {row['comp_key']}: reparable={row['reparable']}")
        #
        # logger.critical(f"[🧪 VALIDATION ENTRY] At time={current_time_min}")
        # Debugging purposes only!

        # === Emission Summary Logging ===
        if hasattr(gas_field, 'emissions') and hasattr(gas_field.emissions, 'emissions'):
            df = gas_field.emissions.emissions

            active_count = len(df[(df["start_time"] <= current_time_min) & (df["end_time"] > current_time_min)])
            repaired_count = len(df[df["repaired"] == True])
            future_count = len(df[df["start_time"] > current_time_min])
            ended_count = len(df[(df["end_time"] <= current_time_min) & (df["repaired"] != True)])
            reparable_count = len(df[(df["start_time"] <= current_time_min) &
                                     (df["end_time"] > current_time_min) &
                                     (df["reparable"] == True) & (df["repaired"] != True)])

            logger.info(f"[LDARProgram.action] Emission status at t={current_time_min:.2f}:")
            logger.info(f"[LDARProgram.action] - Total emissions: {len(df)}")
            logger.info(f"[LDARProgram.action] - Active emissions: {active_count}")
            logger.info(f"[LDARProgram.action] - Reparable active emissions: {reparable_count}")
            logger.info(f"[LDARProgram.action] - Repaired emissions: {repaired_count}")
            logger.info(f"[LDARProgram.action] - Future emissions: {future_count}")
            logger.info(f"[LDARProgram.action] - Naturally ended emissions: {ended_count}")

        # === Update repair time context ===
        for repair_method in self.repair.values():
            repair_method.current_time = current_time_min

        # === Apply any scheduled repairs ===
        for repair_method in self.repair.values():
            repair_method.apply_scheduled_repairs(current_time_min)

        # === Detection and Equipment-Level Repair ===
        for tech_name, tech in self.tech_dict.items():
            logger.warning(f"[LDARProgram.action] Checking tech: {tech_name}")
            current_emissions = gas_field.emissions.get_current_emissions(current_time_min)

            logger.warning(
                f"[LDARProgram.action] 🔔 Calling detect() for tech '{tech_name}' at t={current_time_min:.2f} sec")

            detected_results = tech.detect(
                time=current_time_min,
                gas_field=gas_field,
                emissions=current_emissions,
                site_met_data=site_met_data,
                repair=self.repair.get(tech_name)
            )

            # Debugging starts here....
            logger.warning(f"[LDARProgram.action] DETECTION RESULTS from {tech_name} at t={current_time_min:.2f}:")
            logger.warning(f"[LDARProgram.action] Detected sites: {detected_results.get('detected_sites', [])}")
            logger.warning(
                f"[LDARProgram.action] Detected components count: {sum(len(comps) for comps in detected_results.get('detected_components', {}).values())}")

            # === Aggregate detection coverage across sensors for each equipment ===
            if isinstance(detected_results, dict) and "sensor_readings" in detected_results:
                coverage_summary = []

                for site_name, sensor_data in detected_results["sensor_readings"].items():
                    # Track which unique sensors detected each equipment using sets
                    equipment_detections = defaultdict(set)
                    equipment_temporal_coverage = defaultdict(set)

                    # Record each sensor's detections
                    for sensor_id, equipment_signals in sensor_data.items():
                        for equipment_name, vals in equipment_signals.items():
                            if vals.get("temporal_coverage", 0) == 1:
                                equipment_temporal_coverage[equipment_name].add(sensor_id)
                            if vals.get("detected", 0) == 1:
                                equipment_detections[equipment_name].add(sensor_id)

                    # Count how many sensors were deployed at this site
                    total_sensors = len(sensor_data.keys())

                    # Process all equipment that had any detection or temporal coverage
                    all_equipment = set(list(equipment_detections.keys()) + list(equipment_temporal_coverage.keys()))

                    for equipment_name in all_equipment:
                        # Get the specific sensors that detected this equipment
                        detecting_sensors = equipment_detections[equipment_name]
                        temporal_sensors = equipment_temporal_coverage[equipment_name]

                        coverage_summary.append({
                            "mc_num": self.mc_num,
                            "timestep_sec": current_time_min,
                            "site_name": site_name,
                            "equipment_name": equipment_name,
                            "num_sensors_detected": len(detecting_sensors),
                            "num_sensors_temporal_coverage": len(temporal_sensors),
                            "total_sensors_on_site": total_sensors,
                            "fraction_sensors_detected": len(
                                detecting_sensors) / total_sensors if total_sensors > 0 else 0,
                            "fraction_temporal_coverage": len(
                                temporal_sensors) / total_sensors if total_sensors > 0 else 0,
                            "detecting_sensors": ",".join(sorted(detecting_sensors)),
                            # Add details on which sensors detected
                            "temporal_sensors": ",".join(sorted(temporal_sensors))
                            # Add details on temporal coverage sensors
                        })

                        logger.info(
                            f"[LDARProgram.action] Site={site_name}, Equipment={equipment_name} | "
                            f"Detected by {len(detecting_sensors)}/{total_sensors} sensors ({sorted(list(detecting_sensors))}) | "
                            f"Temporal coverage: {len(temporal_sensors)}/{total_sensors} ({sorted(list(temporal_sensors))})"
                        )

                # Store result in tech object (later dumped to CSV)
                if not hasattr(tech, "equipment_coverage_summary"):
                    tech.equipment_coverage_summary = []

                tech.equipment_coverage_summary.extend(coverage_summary)

                logger.info(f"[LDARProgram.action] 🧮 Added {len(coverage_summary)} rows to equipment_coverage_summary")

                for row in coverage_summary:
                    logger.info(
                        f"[LDARProgram.action] [SummaryRow] MC={row['mc_num']} | t={row['timestep_sec']} sec | "
                        f"Site={row['site_name']} | Equip={row['equipment_name']} | "
                        f"Detected by {row['num_sensors_detected']}/{row['total_sensors_on_site']} | "
                        f"Temporal={row['num_sensors_temporal_coverage']}/{row['total_sensors_on_site']} "
                        f"(Fracs: {row['fraction_sensors_detected']:.2f}, {row['fraction_temporal_coverage']:.2f})"
                    )

                logger.info(f"[LDARProgram.action] 🧮 Added {len(coverage_summary)} rows to equipment_coverage_summary")
                # Added

                # === Save equipment coverage summary to CSV ===
                if hasattr(tech, "coverage_summary_dir") and hasattr(tech,
                                                                     "equipment_coverage_summary") and tech.equipment_coverage_summary:
                    # Filter for current timestep (to avoid writing files with no data for this timestep)
                    current_timestep_data = [entry for entry in tech.equipment_coverage_summary
                                             if entry.get("timestep_sec") == current_time_min]

                    # Only create CSV if we have data for this timestep
                    if current_timestep_data:
                        coverage_df = pd.DataFrame(current_timestep_data)
                        out_path = os.path.join(
                            tech.coverage_summary_dir,
                            f"equipment_coverage_summary_t{int(current_time_min)}.csv"
                        )

                        # Use temporary file for safety
                        temp_path = f"{out_path}.tmp"
                        try:
                            coverage_df.to_csv(temp_path, index=False)

                            # Validate temp file
                            if os.path.getsize(temp_path) > 0:
                                # Replace existing file if any
                                if os.path.exists(out_path):
                                    os.remove(out_path)
                                os.rename(temp_path, out_path)
                                logger.info(
                                    f"[LDARProgram.action] 🧾 Equipment coverage summary saved to: {out_path} with {len(coverage_df)} rows")
                            else:
                                logger.warning(f"[LDARProgram.action] Empty temp file created, skipping CSV generation")
                                os.remove(temp_path)
                        except Exception as e:
                            logger.error(f"[LDARProgram.action] Error saving coverage CSV: {str(e)}")
                            if os.path.exists(temp_path):
                                try:
                                    os.remove(temp_path)
                                except:
                                    pass
                    else:
                        logger.debug(
                            f"[LDARProgram.action] No coverage data for timestep {current_time_min}, skipping CSV generation")
                else:
                    logger.debug(f"[LDARProgram.action] No coverage data available for tech '{tech_name}'")

            if detected_results:
                logger.warning(f"[LDARProgram.action] DETECTIONS at t={current_time_min}: {detected_results}")
            else:
                logger.warning(f"[LDARProgram.action] No detections at t={current_time_min}")

            # === REPAIR LOGIC: based on equipment detected ===
            if isinstance(detected_results, dict) and "detected_sites" in detected_results:
                for site_name in detected_results["detected_sites"]:
                    site_obj = gas_field.sitedict[site_name]["parameters"]
                    emissions_df = getattr(site_obj, "emissions_df", None)

                    if emissions_df is None or emissions_df.empty:
                        logger.warning(f"[LDARProgram.action] No emissions to repair at site {site_name}")
                        continue

                    active_rows = emissions_df[
                        (emissions_df["start_time"] <= current_time_min) &
                        (emissions_df["end_time"] > current_time_min) &
                        (emissions_df["reparable"] == True) &
                        (emissions_df["repaired"] != True)
                        ]

                    if active_rows.empty:
                        logger.warning(f"[LDARProgram.action] No active, reparable emissions at site {site_name}")
                        continue

                    detected_eq_set = set(detected_results.get("detected_equipment", {}).get(site_name, []))
                    # print(f"[🧪 STEP 2] At site={site_name}, detected_eq_set={detected_eq_set}", flush=True)

                    logger.warning(f"[LDARProgram.action] Detected equipment at site {site_name}: {detected_eq_set}")
                    # print(f"[🧪 STEP 5] detected_eq_set at site={site_name}: {detected_eq_set}", flush=True)
                    # print(f"[🧪 STEP 5] full detected_equipment dict = {detected_results.get('detected_equipment', {})}",
                    #       flush=True)

                    repair_count = 0

                    equipment_persistence = detected_results.get("equipment_persistence", {})
                    logger.critical(f"[LDARProgram.action] Equipment persistence data: {equipment_persistence}")

                    # 2. This works for repairs per equipment batch
                    for equip_name in detected_eq_set:
                        persistence_info = equipment_persistence.get(equip_name, {})
                        is_persistent = persistence_info.get("persistent", False)
                        history_count = persistence_info.get("history_count", 0)
                        required = persistence_info.get("required", 50)

                        logger.critical(
                            f"[LDARProgram.action] Equipment={equip_name}: persistent={is_persistent}, history={history_count}/{required}")

                        if not is_persistent:
                            logger.warning(
                                f"[LDARProgram.action] ❌ Skipping {equip_name} — Only {history_count}/{required} persistent detections")
                            continue

                        # logger.critical(f"[🧪 STEP 1] Type of repair[{tech_name}] = {type(self.repair[tech_name])}")

                        # NEW: Call repair_equipment to batch repair ALL components at once
                        try:
                            # Check if repair method has repair_equipment
                            if hasattr(self.repair[tech_name], 'repair_equipment'):
                                repaired_count = self.repair[tech_name].repair_equipment(
                                    site_key=site_name,
                                    equipment_name=equip_name,
                                    current_time=current_time_min
                                )
                                repair_count += repaired_count
                                logger.critical(
                                    f"[LDARProgram.action] ✅ BATCH REPAIRED {repaired_count} components for equipment {equip_name} at site {site_name}")
                            else:
                                # Fallback to old component-by-component if repair_equipment doesn't exist
                                logger.warning(
                                    f"[LDARProgram.action] repair_equipment not available, falling back to individual repairs")

                                comp_keys = [
                                    ck for ck, c in site_obj.comp_dict.items()
                                    if c.get("equipment_name") == equip_name
                                ]

                                to_repair = emissions_df[
                                    (emissions_df["comp_key"].isin(comp_keys)) &
                                    (emissions_df["start_time"] <= current_time_min) &
                                    (emissions_df["end_time"] > current_time_min) &
                                    (emissions_df["repaired"] != True) &
                                    (emissions_df["reparable"] == True)
                                    ]

                                # ADD THIS DEBUG:
                                # ADD THIS CRITICAL LOG:
                                logger.critical(
                                    f"[DEBUG:REPAIR_CHECK] After reparable filter, {len(to_repair)} components to repair")
                                for idx, row in to_repair.iterrows():
                                    logger.critical(
                                        f"[DEBUG:REPAIR_CHECK]   → {row['comp_key']}: reparable={row['reparable']}")

                                for idx in to_repair.index:
                                    component_key = emissions_df.at[idx, "comp_key"]
                                    self.repair[tech_name].queue_repair(
                                        site=site_name,
                                        comp_key=component_key,
                                        current_time=current_time_min
                                    )
                                    repair_count += 1

                        except Exception as e:
                            logger.error(
                                f"[LDARProgram.action] ❌ Failed to batch repair equipment {equip_name}: {e}")
                        # 2. This works for repairs per equipment batch
                    # 1. This works for repairs per component
                    # for equip_name in detected_eq_set:
                    #     persistence_info = equipment_persistence.get(equip_name, {})
                    #     is_persistent = persistence_info.get("persistent", False)
                    #     history_count = persistence_info.get("history_count", 0)
                    #     required = persistence_info.get("required", 50)
                    #
                    #     logger.critical(
                    #         f"[LDARProgram.action] Equipment={equip_name}: persistent={is_persistent}, history={history_count}/{required}")
                    #
                    #     if not is_persistent:
                    #         logger.warning(
                    #             f"[LDARProgram.action] ❌ Skipping {equip_name} — Only {history_count}/{required} persistent detections")
                    #         continue
                    #     comp_keys = [
                    #         ck for ck, c in site_obj.comp_dict.items()
                    #         if c.get("equipment_name") == equip_name
                    #     ]
                    #
                    #     to_repair = emissions_df[
                    #         (emissions_df["comp_key"].isin(comp_keys)) &
                    #         (emissions_df["start_time"] <= current_time_min) &
                    #         (emissions_df["end_time"] > current_time_min) &
                    #         (emissions_df["repaired"] != True) &
                    #         (emissions_df["reparable"] == True)
                    #         ]
                    #
                    #     for idx in to_repair.index:
                    #         component_key = emissions_df.at[idx, "comp_key"]
                    #         start = emissions_df.at[idx, "start_time"]
                    #         expected_repair = current_time_min + self.repair[tech_name].repair_delay
                    #
                    #         logger.critical(
                    #             f"[LDARProgram.action] 🎯 Scheduling repair: site={site_name}, equipment={equip_name}, "
                    #             f"component={component_key}, start={start}, detection={current_time_min}, "
                    #             f"expected repair={expected_repair:.2f}"
                    #         )
                    #
                    #         if emissions_df.at[idx, "repaired"] is True:
                    #             logger.debug(
                    #                 f"[LDARProgram.action] Skipping repair for {emissions_df.at[idx, 'comp_key']} "
                    #                 f"(already repaired at site={site_name}, idx={idx})"
                    #             )
                    #             continue
                    #
                    #         try:
                    #             self.repair[tech_name].queue_repair(
                    #                 site=site_name,
                    #                 comp_key=component_key,
                    #                 current_time=current_time_min
                    #             )
                    #             repair_count += 1
                    #             logger.info(
                    #                 f"[LDARProgram.action] ✅ Queued repair for {component_key} at site {site_name} (t={current_time_min})"
                    #             )
                    #         except Exception as e:
                    #             logger.error(
                    #                 f"[LDARProgram.action] ❌ Failed to queue repair for {component_key} at site {site_name}: {e}"
                    #             )
                    # 1. This works for repairs per component
                    logger.warning(f"[LDARProgram.action] 🔁 Repairs scheduled at site {site_name}: {repair_count}")

            # === Call follow-up tech-specific action method ===
            tech.action(results=detected_results, time=current_time_min, current_time_step=current_time_min)

            # === CONSISTENCY CHECK: Site-level vs Global repairs ===
            for site_name in detected_results.get("detected_sites", []):
                site_obj = gas_field.sitedict[site_name]["parameters"]
                site_df = site_obj.emissions_df
                global_df = self.emissions.emissions

                logger.warning(
                    f"[🧪 RepairSync] site_df ID: {id(site_df)}, global_df ID: {id(global_df)}")  # 🔍 INSERT HERE

                logger.critical(
                    f"[LDARProgram.action] Emissions object ID at t={current_time_min} = {id(self.emissions.emissions)}")

                logger.critical(
                    f"[🧪 LDARProgram.global_df_check] Global DF ID at t={current_time_min}: {id(global_df)}")
                if "repaired" in global_df.columns:
                    repaired_rows = global_df[global_df["repaired"] == True]
                    logger.critical(
                        f"[🧪 LDARProgram.global_df_check] Repaired count at t={current_time_min}: {len(repaired_rows)}")
                    logger.critical(
                        f"[🧪 LDARProgram.global_df_check] Sample repaired rows: {repaired_rows[['comp_key', 'end_time']].head(3).to_dict(orient='records')}")
                else:
                    logger.error("[🧪 LDARProgram.global_df_check] ❌ 'repaired' column missing in global_df!")

                repaired_site = site_df[site_df["repaired"] == True]
                repaired_global = global_df[global_df["repaired"] == True]

                logger.info(f"[🧪 RepairSync] Site '{site_name}': {len(repaired_site)} repaired in site_df")
                logger.info(f"[🧪 RepairSync] Site '{site_name}': {len(repaired_global)} repaired in global_df")

                for _, s_row in repaired_site.iterrows():
                    match = global_df[
                        (global_df["comp_key"] == s_row["comp_key"]) &
                        (global_df["site_index"] == s_row["site_index"]) &
                        (np.isclose(global_df["start_time"], s_row["start_time"]))
                        ]
                    for _, g_row in match.iterrows():
                        logger.critical(
                            f"[🧪 ASSERT DEBUG] Checking comp_key = {s_row['comp_key']} at t = {current_time_min}")
                        logger.critical(
                            f"[🧪 ASSERT DEBUG] → site_row.repaired: {s_row['repaired']}, end_time: {s_row['end_time']}")
                        logger.critical(
                            f"[🧪 ASSERT DEBUG] → global_row.repaired: {g_row['repaired']}, end_time: {g_row['end_time']}")

                logger.info(
                    f"[🧪 RepairSync] ✅ Sync confirmed for {len(repaired_site)} components at site '{site_name}'")

        # === Update emissions time series ===
        if hasattr(self, "emissions_timeseries") and hasattr(gas_field, "emissions"):
            em_rate = gas_field.emissions.em_rate_in_range(current_time_min, current_time_min + self.time.delta_t)
            self.emissions_timeseries.append(em_rate)
            logger.info(
                f"[LDARProgram.action] ✅ Updated emissions_timeseries at t={current_time_min:.2f} with {em_rate:.4f} g/s")
        else:
            logger.warning("[LDARProgram.action] ⚠️ Could not append to emissions_timeseries — missing attribute")

    # Commented 07/09/2025 AT 9:49 PM
    # def action(self, current_time_min, gas_field, site_met_data=None):
    #     """
    #     Execute detection and
    #      actions for the current time step.
    #     This method:
    #     1. Runs detection for each technology
    #     2. Processes detected emissions
    #     3. Dispatches repair operations
    #     4. Updates repair status
    #     """
    #
    #     logger.critical(f"[🧪 VALIDATION ENTRY] At time={current_time_min}")
    #     logger.critical(f"[🧪 VALIDATION ENTRY] LDARProgram.global_df ID: {id(self.emissions.emissions)}")
    #     logger.critical(f"[🧪 VALIDATION ENTRY] gas_field.emissions ID: {id(gas_field.emissions)}")
    #     logger.critical(f"[🧪 VALIDATION ENTRY] gas_field.emissions.emissions ID: {id(gas_field.emissions.emissions)}")
    #
    #     logger.warning(f"[LDARProgram.action] Running action at time {current_time_min}")
    #
    #     # === Emission Summary Logging ===
    #     if hasattr(gas_field, 'emissions') and hasattr(gas_field.emissions, 'emissions'):
    #         df = gas_field.emissions.emissions
    #
    #         active_count = len(df[(df["start_time"] <= current_time_min) & (df["end_time"] > current_time_min)])
    #         repaired_count = len(df[df["repaired"] == True])
    #         future_count = len(df[df["start_time"] > current_time_min])
    #         ended_count = len(df[(df["end_time"] <= current_time_min) & (df["repaired"] != True)])
    #         reparable_count = len(df[(df["start_time"] <= current_time_min) &
    #                                  (df["end_time"] > current_time_min) &
    #                                  (df["reparable"] == True) & (df["repaired"] != True)])
    #
    #         logger.info(f"[LDARProgram.action] Emission status at t={current_time_min:.2f}:")
    #         logger.info(f"[LDARProgram.action] - Total emissions: {len(df)}")
    #         logger.info(f"[LDARProgram.action] - Active emissions: {active_count}")
    #         logger.info(f"[LDARProgram.action] - Reparable active emissions: {reparable_count}")
    #         logger.info(f"[LDARProgram.action] - Repaired emissions: {repaired_count}")
    #         logger.info(f"[LDARProgram.action] - Future emissions: {future_count}")
    #         logger.info(f"[LDARProgram.action] - Naturally ended emissions: {ended_count}")
    #
    #     # === Update repair time context ===
    #     for repair_method in self.repair.values():
    #         repair_method.current_time = current_time_min
    #
    #     # === Apply any scheduled repairs ===
    #     for repair_method in self.repair.values():
    #         repair_method.apply_scheduled_repairs(current_time_min)
    #
    #     # === Detection and Equipment-Level Repair ===
    #     for tech_name, tech in self.tech_dict.items():
    #         logger.warning(f"[LDARProgram.action] Checking tech: {tech_name}")
    #         current_emissions = gas_field.emissions.get_current_emissions(current_time_min)
    #
    #         logger.warning(
    #             f"[LDARProgram.action] 🔔 Calling detect() for tech '{tech_name}' at t={current_time_min:.2f} sec")
    #
    #         detected_results = tech.detect(
    #             time=current_time_min,
    #             gas_field=gas_field,
    #             emissions=current_emissions,
    #             site_met_data=site_met_data,
    #             repair=self.repair.get(tech_name)
    #         )
    #
    #         # Debugging starts here....
    #         logger.warning(f"[LDARProgram.action] DETECTION RESULTS from {tech_name} at t={current_time_min:.2f}:")
    #         logger.warning(f"[LDARProgram.action] Detected sites: {detected_results.get('detected_sites', [])}")
    #         logger.warning(
    #             f"[LDARProgram.action] Detected components count: {sum(len(comps) for comps in detected_results.get('detected_components', {}).values())}")
    #
    #         # === Aggregate detection coverage across sensors for each equipment ===
    #         if isinstance(detected_results, dict) and "sensor_readings" in detected_results:
    #             coverage_summary = []
    #
    #             for site_name, sensor_data in detected_results["sensor_readings"].items():
    #                 # Track which unique sensors detected each equipment using sets
    #                 equipment_detections = defaultdict(set)
    #                 equipment_temporal_coverage = defaultdict(set)
    #
    #                 # Record each sensor's detections
    #                 for sensor_id, equipment_signals in sensor_data.items():
    #                     for equipment_name, vals in equipment_signals.items():
    #                         if vals.get("temporal_coverage", 0) == 1:
    #                             equipment_temporal_coverage[equipment_name].add(sensor_id)
    #                         if vals.get("detected", 0) == 1:
    #                             equipment_detections[equipment_name].add(sensor_id)
    #
    #                 # Count how many sensors were deployed at this site
    #                 total_sensors = len(sensor_data.keys())
    #
    #                 # Process all equipment that had any detection or temporal coverage
    #                 all_equipment = set(list(equipment_detections.keys()) + list(equipment_temporal_coverage.keys()))
    #
    #                 for equipment_name in all_equipment:
    #                     # Get the specific sensors that detected this equipment
    #                     detecting_sensors = equipment_detections[equipment_name]
    #                     temporal_sensors = equipment_temporal_coverage[equipment_name]
    #
    #                     coverage_summary.append({
    #                         "mc_num": self.mc_num,
    #                         "timestep_sec": current_time_min,
    #                         "site_name": site_name,
    #                         "equipment_name": equipment_name,
    #                         "num_sensors_detected": len(detecting_sensors),
    #                         "num_sensors_temporal_coverage": len(temporal_sensors),
    #                         "total_sensors_on_site": total_sensors,
    #                         "fraction_sensors_detected": len(
    #                             detecting_sensors) / total_sensors if total_sensors > 0 else 0,
    #                         "fraction_temporal_coverage": len(
    #                             temporal_sensors) / total_sensors if total_sensors > 0 else 0,
    #                         "detecting_sensors": ",".join(sorted(detecting_sensors)),
    #                         # Add details on which sensors detected
    #                         "temporal_sensors": ",".join(sorted(temporal_sensors))
    #                         # Add details on temporal coverage sensors
    #                     })
    #
    #                     logger.info(
    #                         f"[LDARProgram.action] Site={site_name}, Equipment={equipment_name} | "
    #                         f"Detected by {len(detecting_sensors)}/{total_sensors} sensors ({sorted(list(detecting_sensors))}) | "
    #                         f"Temporal coverage: {len(temporal_sensors)}/{total_sensors} ({sorted(list(temporal_sensors))})"
    #                     )
    #
    #             # Store result in tech object (later dumped to CSV)
    #             if not hasattr(tech, "equipment_coverage_summary"):
    #                 tech.equipment_coverage_summary = []
    #
    #             tech.equipment_coverage_summary.extend(coverage_summary)
    #
    #             logger.info(f"[LDARProgram.action] 🧮 Added {len(coverage_summary)} rows to equipment_coverage_summary")
    #
    #             for row in coverage_summary:
    #                 logger.info(
    #                     f"[LDARProgram.action] [SummaryRow] MC={row['mc_num']} | t={row['timestep_sec']} sec | "
    #                     f"Site={row['site_name']} | Equip={row['equipment_name']} | "
    #                     f"Detected by {row['num_sensors_detected']}/{row['total_sensors_on_site']} | "
    #                     f"Temporal={row['num_sensors_temporal_coverage']}/{row['total_sensors_on_site']} "
    #                     f"(Fracs: {row['fraction_sensors_detected']:.2f}, {row['fraction_temporal_coverage']:.2f})"
    #                 )
    #
    #             logger.info(f"[LDARProgram.action] 🧮 Added {len(coverage_summary)} rows to equipment_coverage_summary")
    #             # Added
    #
    #             # === Save equipment coverage summary to CSV ===
    #             if hasattr(tech, "coverage_summary_dir") and hasattr(tech,
    #                                                                  "equipment_coverage_summary") and tech.equipment_coverage_summary:
    #                 # Filter for current timestep (to avoid writing files with no data for this timestep)
    #                 current_timestep_data = [entry for entry in tech.equipment_coverage_summary
    #                                          if entry.get("timestep_sec") == current_time_min]
    #
    #                 # Only create CSV if we have data for this timestep
    #                 if current_timestep_data:
    #                     coverage_df = pd.DataFrame(current_timestep_data)
    #                     out_path = os.path.join(
    #                         tech.coverage_summary_dir,
    #                         f"equipment_coverage_summary_t{int(current_time_min)}.csv"
    #                     )
    #
    #                     # Use temporary file for safety
    #                     temp_path = f"{out_path}.tmp"
    #                     try:
    #                         coverage_df.to_csv(temp_path, index=False)
    #
    #                         # Validate temp file
    #                         if os.path.getsize(temp_path) > 0:
    #                             # Replace existing file if any
    #                             if os.path.exists(out_path):
    #                                 os.remove(out_path)
    #                             os.rename(temp_path, out_path)
    #                             logger.info(
    #                                 f"[LDARProgram.action] 🧾 Equipment coverage summary saved to: {out_path} with {len(coverage_df)} rows")
    #                         else:
    #                             logger.warning(f"[LDARProgram.action] Empty temp file created, skipping CSV generation")
    #                             os.remove(temp_path)
    #                     except Exception as e:
    #                         logger.error(f"[LDARProgram.action] Error saving coverage CSV: {str(e)}")
    #                         if os.path.exists(temp_path):
    #                             try:
    #                                 os.remove(temp_path)
    #                             except:
    #                                 pass
    #                 else:
    #                     logger.debug(
    #                         f"[LDARProgram.action] No coverage data for timestep {current_time_min}, skipping CSV generation")
    #             else:
    #                 logger.debug(f"[LDARProgram.action] No coverage data available for tech '{tech_name}'")
    #
    #         if detected_results:
    #             logger.warning(f"[LDARProgram.action] DETECTIONS at t={current_time_min}: {detected_results}")
    #         else:
    #             logger.warning(f"[LDARProgram.action] No detections at t={current_time_min}")
    #
    #         # === REPAIR LOGIC: based on equipment detected ===
    #         if isinstance(detected_results, dict) and "detected_sites" in detected_results:
    #             for site_name in detected_results["detected_sites"]:
    #                 site_obj = gas_field.sitedict[site_name]["parameters"]
    #                 emissions_df = getattr(site_obj, "emissions_df", None)
    #
    #                 if emissions_df is None or emissions_df.empty:
    #                     logger.warning(f"[LDARProgram.action] No emissions to repair at site {site_name}")
    #                     continue
    #
    #                 active_rows = emissions_df[
    #                     (emissions_df["start_time"] <= current_time_min) &
    #                     (emissions_df["end_time"] > current_time_min) &
    #                     (emissions_df["reparable"] == True) &
    #                     (emissions_df["repaired"] != True)
    #                     ]
    #
    #                 if active_rows.empty:
    #                     logger.warning(f"[LDARProgram.action] No active, reparable emissions at site {site_name}")
    #                     continue
    #
    #                 detected_eq_set = set(detected_results.get("detected_equipment", {}).get(site_name, []))
    #                 logger.warning(f"[LDARProgram.action] Detected equipment at site {site_name}: {detected_eq_set}")
    #
    #                 repair_count = 0
    #
    #                 for equip_name in detected_eq_set:
    #                     comp_keys = [
    #                         ck for ck, c in site_obj.comp_dict.items()
    #                         if c.get("equipment_name") == equip_name
    #                     ]
    #
    #                     to_repair = emissions_df[
    #                         (emissions_df["comp_key"].isin(comp_keys)) &
    #                         (emissions_df["start_time"] <= current_time_min) &
    #                         (emissions_df["end_time"] > current_time_min) &
    #                         (emissions_df["repaired"] != True) &
    #                         (emissions_df["reparable"] == True)
    #                         ]
    #
    #                     for idx in to_repair.index:
    #                         component_key = emissions_df.at[idx, "comp_key"]
    #                         start = emissions_df.at[idx, "start_time"]
    #                         expected_repair = current_time_min + self.repair[tech_name].repair_delay
    #
    #                         logger.critical(
    #                             f"[LDARProgram.action] 🎯 Scheduling repair: site={site_name}, equipment={equip_name}, "
    #                             f"component={component_key}, start={start}, detection={current_time_min}, "
    #                             f"expected repair={expected_repair:.2f}"
    #                         )
    #
    #                         if emissions_df.at[idx, "repaired"] is True:
    #                             logger.debug(
    #                                 f"[LDARProgram.action] Skipping repair for {emissions_df.at[idx, 'comp_key']} "
    #                                 f"(already repaired at site={site_name}, idx={idx})"
    #                             )
    #                             continue
    #
    #                         try:
    #                             self.repair[tech_name].queue_repair(
    #                                 site=site_name,
    #                                 comp_key=component_key,
    #                                 current_time=current_time_min
    #                             )
    #                             repair_count += 1
    #                             logger.info(
    #                                 f"[LDARProgram.action] ✅ Queued repair for {component_key} at site {site_name} (t={current_time_min})"
    #                             )
    #                         except Exception as e:
    #                             logger.error(
    #                                 f"[LDARProgram.action] ❌ Failed to queue repair for {component_key} at site {site_name}: {e}"
    #                             )
    #
    #                 logger.warning(f"[LDARProgram.action] 🔁 Repairs scheduled at site {site_name}: {repair_count}")
    #
    #         # === Call follow-up tech-specific action method ===
    #         tech.action(results=detected_results, time=current_time_min, current_time_step=current_time_min)
    #
    #         # === CONSISTENCY CHECK: Site-level vs Global repairs ===
    #         for site_name in detected_results.get("detected_sites", []):
    #             site_obj = gas_field.sitedict[site_name]["parameters"]
    #             site_df = site_obj.emissions_df
    #             global_df = self.emissions.emissions
    #
    #             logger.warning(
    #                 f"[🧪 RepairSync] site_df ID: {id(site_df)}, global_df ID: {id(global_df)}")  # 🔍 INSERT HERE
    #
    #             logger.critical(
    #                 f"[LDARProgram.action] Emissions object ID at t={current_time_min} = {id(self.emissions.emissions)}")
    #
    #             logger.critical(
    #                 f"[🧪 LDARProgram.global_df_check] Global DF ID at t={current_time_min}: {id(global_df)}")
    #             if "repaired" in global_df.columns:
    #                 repaired_rows = global_df[global_df["repaired"] == True]
    #                 logger.critical(
    #                     f"[🧪 LDARProgram.global_df_check] Repaired count at t={current_time_min}: {len(repaired_rows)}")
    #                 logger.critical(
    #                     f"[🧪 LDARProgram.global_df_check] Sample repaired rows: {repaired_rows[['comp_key', 'end_time']].head(3).to_dict(orient='records')}")
    #             else:
    #                 logger.error("[🧪 LDARProgram.global_df_check] ❌ 'repaired' column missing in global_df!")
    #
    #             repaired_site = site_df[site_df["repaired"] == True]
    #             repaired_global = global_df[global_df["repaired"] == True]
    #
    #             logger.info(f"[🧪 RepairSync] Site '{site_name}': {len(repaired_site)} repaired in site_df")
    #             logger.info(f"[🧪 RepairSync] Site '{site_name}': {len(repaired_global)} repaired in global_df")
    #
    #             for _, s_row in repaired_site.iterrows():
    #                 match = global_df[
    #                     (global_df["comp_key"] == s_row["comp_key"]) &
    #                     (global_df["site_index"] == s_row["site_index"]) &
    #                     (np.isclose(global_df["start_time"], s_row["start_time"]))
    #                     ]
    #                 for _, g_row in match.iterrows():
    #                     logger.critical(
    #                         f"[🧪 ASSERT DEBUG] Checking comp_key = {s_row['comp_key']} at t = {current_time_min}")
    #                     logger.critical(
    #                         f"[🧪 ASSERT DEBUG] → site_row.repaired: {s_row['repaired']}, end_time: {s_row['end_time']}")
    #                     logger.critical(
    #                         f"[🧪 ASSERT DEBUG] → global_row.repaired: {g_row['repaired']}, end_time: {g_row['end_time']}")
    #
    #             logger.info(
    #                 f"[🧪 RepairSync] ✅ Sync confirmed for {len(repaired_site)} components at site '{site_name}'")
    #
    #     # === Update emissions time series ===
    #     if hasattr(self, "emissions_timeseries") and hasattr(gas_field, "emissions"):
    #         em_rate = gas_field.emissions.em_rate_in_range(current_time_min, current_time_min + self.time.delta_t)
    #         self.emissions_timeseries.append(em_rate)
    #         logger.info(
    #             f"[LDARProgram.action] ✅ Updated emissions_timeseries at t={current_time_min:.2f} with {em_rate:.4f} g/s")
    #     else:
    #         logger.warning("[LDARProgram.action] ⚠️ Could not append to emissions_timeseries — missing attribute")
    #

class NullProgram(LDARProgram):
    def __init__(self, gas_field, tech_dict=None, emissions=None, program_name=None, mc_num=None):
        super().__init__(
            gas_field=gas_field,
            tech_dict=tech_dict or {},
            emissions=emissions,
            program_name=program_name,
            mc_num=mc_num
        )
        self.is_null_program = True  # Mark for special handling

    # def __init__(self, gas_field, tech_dict=None, emissions=None):
    #     super().__init__(
    #         gas_field=gas_field,
    #         tech_dict=tech_dict or {},
    #         emissions=emissions
    #     )
    #     self.is_null_program = True  # Mark for special handling

    def action(self, time, gas_field, site_met_data=None):
        """
        Do nothing — override to disable all detection/repair logic.
        """

        logging.debug(f"[NullProgram.action] Skipping action at t={getattr(time, 'current_time', time)}")
        return {}
