#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
initialization_classes.py - Provides classes for initializing simulation components.

This module contains the classes needed to create sites, components, equipment, and LDAR programs
for the continuous monitoring system simulations. It supports creating simulation objects from
configuration files and provides utility functions for customizing these objects.

Key Classes:
- SiteInitializer: Creates site dictionaries with components
- LDARProgramInitializer: Creates detection technology configurations

Author: Oladamola Amieyeofori
Date: March 2025
"""

import random
import uuid
from functools import partial
from DetectionModules.ldar_program import NullProgram


# Import required modules
from EmissionSimModules.infrastructure_classes import GasField
from EmissionSimModules.emission_class_functions import episodic_emission_maker

from DetectionModules.site_monitor_utils import Sensor
from DetectionModules.point_sensor import PointSensor
from DetectionModules.path_length_sensor import PathLengthSensor

from DetectionModules.imaging_sensor import ImagingSensor

from DetectionModules.repair import Repair
from DetectionModules.ldar_program import LDARProgram


import logging


# Configure module logger
logger = logging.getLogger(__name__)

import os
import copy
import math
import json
import logging
import numpy as np
import pandas as pd
from collections import Counter
from collections import defaultdict

from EmissionSimModules.infrastructure_classes import Site, Component

# Configure module logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


# Top-level picklable emission maker for general components
def wrapped_emission_maker(comp_name, site, time, **kwargs):
    from EmissionSimModules.emission_class_functions import create_emission
    return create_emission(comp_name=comp_name, site=site, time=time)


def make_custom_emission_maker(comp_type):
    """
    Returns a picklable emission maker function based on the component type.
    Episodic emitters use a partial to delay component binding until after creation.
    """
    if "large_emitter" in comp_type:
        return partial(episodic_emission_maker, component=None)
    else:
        return wrapped_emission_maker  # ← No more nested function

class SiteInitializer:
    def __init__(self, site_count, gas_field_df, site_df, equipment_df, component_df,
                 site_dim, weather_dict, emission_distribution_path, time_obj):
        self.site_count = site_count
        self.gfield_params = gas_field_df
        self.site_params = site_df.copy()
        self.equip_params = equipment_df.copy()
        self.comp_params = component_df.copy()
        self.site_width, self.site_height = site_dim
        self.weather_dict = weather_dict
        self.emission_distribution_path = emission_distribution_path

        # Added 10/07/2025
        # ADD THESE DEBUG LINES RIGHT HERE:
        print(f"[DEBUG SiteInitializer.__init__] Received emission_distribution_path = {emission_distribution_path}")
        logger.critical(
            f"[DEBUG SiteInitializer.__init__] Set self.emission_distribution_path = {self.emission_distribution_path}")
        # Added 10/07/2025

        self.sitedict = {}

        self._site_level_emissions = []
        self.components = {}
        self.site_index_counter = 0
        self.emissions_df = pd.DataFrame()
        self.sitect_from_dist = False
        self.returncomps = False  # Default behavior unless overridden
        self.emitter_frequency = False  # Can be overridden
        self.emitter_duration = False  # Can be overridden
        self.time = time_obj
        self.time_obj = time_obj

        # 🔑 Normalize names immediately so matching works later
        self.site_params["Site_type"] = self.site_params["Site_type"].apply(self.normalize_name)
        self.site_params["Equipment_type"] = self.site_params["Equipment_type"].apply(self.normalize_name)

        self.equip_params["Equipment_Type"] = self.equip_params["Equipment_Type"].apply(self.normalize_name)
        self.equip_params["Component_type"] = self.equip_params["Component_type"].apply(self.normalize_name)

        self.comp_params["Component_type"] = self.comp_params["Component_type"].apply(self.normalize_name)

        # Debugging: confirm normalization worked
        logger.debug(
            f"[SiteInitializer] Normalized site_params Equipment_type: {self.site_params['Equipment_type'].unique()}")
        logger.debug(
            f"[SiteInitializer] Normalized equip_params Equipment_Type: {self.equip_params['Equipment_Type'].unique()}")
        logger.debug(
            f"[SiteInitializer] Normalized comp_params Component_type: {self.comp_params['Component_type'].unique()}")

    # class SiteInitializer:
#     def __init__(self, site_count, gas_field_df, site_df, equipment_df, component_df, site_dim, weather_dict, emission_distribution_path, time_obj):
#         self.site_count = site_count
#         self.gfield_params = gas_field_df
#         self.site_params = site_df
#         self.equip_params = equipment_df
#         self.comp_params = component_df
#         self.site_width, self.site_height = site_dim
#         self.weather_dict = weather_dict
#         self.emission_distribution_path = emission_distribution_path
#         self.sitedict = {}
#
#         self._site_level_emissions = []
#         self.components = {}
#         self.site_index_counter = 0
#         self.emissions_df = pd.DataFrame()
#         self.sitect_from_dist = False
#         self.returncomps = False  # Default behavior unless overridden
#         self.emitter_frequency = False  # Can be overridden
#         self.emitter_duration = False  # Can be overridden
#         self.time = time_obj
#
#         self.time_obj = time_obj

    def site_maker(self, component_dict=None, well_dist=None):
        if len(self.components) == 0:
            if component_dict is not None:
                self.components = component_dict
            else:
                self.component_maker()

        logger.info("[site_maker] Creating site dictionary")

        gf_params = copy.deepcopy(well_dist) if self.sitect_from_dist else self.gfield_params
        self.site_index_counter = 0
        total_sites = 0

        for _, row in gf_params.iterrows():
            site_type = row['site_type']
            site_count = int(row['site_count'])

            logger.info(f"[site_maker] Creating {site_count} sites of type '{site_type}'")

            for i in range(1, site_count + 1):
                site_key = f"site_{total_sites + i}"

                self.sitedict[site_key] = {
                    'site_type': site_type,
                    'site_id': i,
                    'parameters': None,
                    'site_dimensions': {
                        'site_width': self.site_width,
                        'site_height': self.site_height
                    }
                }

                equip_dict = self._create_equipment_for_site_type(site_type)

                # With this block
                logger.warning(
                    f"[site_maker] 🌬️ Creating {site_key} with wind_speed[0]={self.weather_dict['wind_speed'][0]:.2f}, "
                    f"wind_direction[0]={self.weather_dict['wind_direction'][0]:.2f}, temperature[0]={self.weather_dict['temperature'][0]:.2f}"
                )

                # Find timesteps with meaningful wind data (wind speed > 0.1 m/s)
                valid_wind_indices = np.where(self.weather_dict['wind_speed'] > 0.1)[0]
                data_length = len(self.weather_dict['wind_speed'])

                # Sample from valid wind periods, with replacement to maintain original time series length
                sampled_indices = np.random.choice(valid_wind_indices, size=data_length, replace=True)

                # Each site gets different timesteps from the TMY distribution (non-zero periods only)
                site_wind_speed = self.weather_dict['wind_speed'][sampled_indices]
                site_wind_direction = self.weather_dict['wind_direction'][sampled_indices]
                site_temperature = self.weather_dict['temperature'][sampled_indices]

                logger.critical(
                    f"[site_maker] 🌬️ {site_key} sampled meteorology - wind_speed[0:3]={site_wind_speed[:3]}, wind_dir[0:3]={site_wind_direction[:3]}")
                logger.critical(
                    f"[site_maker] 🌬️ {site_key} sampled from {len(valid_wind_indices)} valid wind periods (out of {data_length} total)")
                site_obj = Site(
                    name=site_key,
                    comp_dict={},
                    equip_dict=equip_dict,
                    site_width=self.site_width,
                    site_height=self.site_height,
                    wind_speed=site_wind_speed,
                    wind_direction=site_wind_direction,
                    temperature=site_temperature
                )
                # With this block

                site_obj.parameters = row

                site_obj.site_index = self.site_index_counter
                site_obj.site_inds = [self.site_index_counter, self.site_index_counter + 1]

                # logger.warning(
                    # f"[site_maker] 🧪 DEBUG: self.components before assignment has keys: {list(self.components.keys())}")

                # site_obj.comp_dict = self.assign_components_to_equipment(site_obj, equip_dict, site_type)

                site_obj.comp_dict = self.assign_components_to_equipment(site_obj, equip_dict, site_type,
                                                                         self.components)

                # logger.debug(f"[site_maker] Assigned site_index={site_obj.site_index} to {site_key}")

                self.sitedict[site_key]["parameters"] = site_obj

                if self.sitedict[site_key]["parameters"] is None:
                    raise RuntimeError(f"[site_maker] ❌ Site {site_key} failed to receive a valid Site object.")

                self.site_index_counter += 1

            total_sites += site_count

        logger.info(
            f"[site_maker] Created {total_sites} sites with sequential indices 0 to {self.site_index_counter - 1}")

        # === Collect emissions after all site creation is done ===
        if not hasattr(self, "_site_level_emissions") or len(self._site_level_emissions) == 0:
            raise RuntimeError("[site_maker] ❌ _site_level_emissions is empty or not initialized!")

        all_emissions = [df for df in self._site_level_emissions if isinstance(df, pd.DataFrame) and not df.empty]

        if len(all_emissions) == 0:
            raise ValueError("[site_maker] ❌ No valid emissions collected from any site.")

        # === Construct the master emissions DataFrame ===
        self.emissions_df = pd.concat(all_emissions, ignore_index=True)
        logger.info(f"[site_maker] Final emissions DataFrame shape: {self.emissions_df.shape}, "
                    f"columns: {self.emissions_df.columns.tolist()}")

        # 🔁 Link each site's emissions_df to the global one by filtering site_index

        for site_key, site_data in self.sitedict.items():
            site_obj = site_data["parameters"]
            site_index = site_obj.site_index

            # matching_rows = self.emissions_df[self.emissions_df["site_index"] == site_index]
            # site_obj.emissions_df = self.emissions_df.loc[matching_rows.index]  # view, not copy

            site_uuids = self.emissions_df.loc[
                self.emissions_df["site_index"] == site_index, "emission_uuid"
            ].tolist()

            site_obj.emissions_df = self.emissions_df[
                self.emissions_df["emission_uuid"].isin(site_uuids)
            ]

            logger.info(
                f"[site_maker] 🔗 Linked site {site_key} to global emissions_df with {len(site_obj.emissions_df)} rows"
            )

        self._site_level_emissions = []  # clear to avoid stale data in future runs

        # === CRITICAL CHECK: Fail on invalid comp_name ===
        for idx, row in self.emissions_df.iterrows():
            if not isinstance(row["comp_name"], str) or row["comp_name"].strip().lower() in ["", "nan"]:
                raise ValueError(
                    f"[site_maker] ❌ Invalid comp_name in emissions_df row {idx}: "
                    f"{row['comp_name']} (type: {type(row['comp_name'])})"
                )

        # === Optional audit logs ===
        emitter_counts = self.emissions_df['comp_name'].value_counts().to_dict()
        total_flux = self.emissions_df['flux'].sum()

        logger.info(f"[site_maker] Emission breakdown by component type:")
        for emitter, count in emitter_counts.items():
            logger.info(f"[site_maker]   {emitter}: {count} emissions")
        logger.info(f"[site_maker] Total emissions across all sites: {len(self.emissions_df)} "
                    f"(Total flux: {total_flux:.2f} g/s)")

        # Debugging purposes only...
        # === DEBUG COMPONENT TYPES ACROSS SITES ===
        for site_key, site_data in self.sitedict.items():
            comp_names = list(site_data['parameters'].comp_dict.keys())
            logger.critical(f"[site_maker] 🔍 {site_key} components → {comp_names}")
        # Debugging purposes only...

        return self.sitedict, self.emissions_df

    def _create_equipment_for_site_type(self, site_type):
        """
        Create dictionary of equipment instances for a given site type.

        Args:
            site_type (str): The site type (e.g., 'production') to filter equipment.

        Returns:
            dict: Dictionary with equipment instance names (e.g., Wellheads_1) as keys.
        """
        logger.info(f"[SiteInitializer._create_equipment_for_site_type] Creating equipment for site type: {site_type}")

        st_equip = self.site_params.loc[
            (self.site_params.Site_type == site_type) &
            (self.site_params.Equipment_Count > 0)
            ].copy()

        equip_dict = {}

        for _, row in st_equip.iterrows():
            eq_type = row['Equipment_type']
            eq_count = int(row['Equipment_Count'])
            height = float(row['Equipment_height'])

            for i in range(1, eq_count + 1):
                eq_name = f"{eq_type}_{i}"
                equip_dict[eq_name] = {
                    'type': eq_type,
                    'height': height,
                    'count': 1  # ✅ Needed by assign_components_to_equipment
                }

                logger.debug(
                    f"[SiteInitializer._create_equipment_for_site_type] Added equipment: {eq_name} | type={eq_type} | height={height} m"
                )

        return equip_dict

    def _get_equipment_height(self, equipment_type):
        """
        Get the height of the equipment from the Site sheet.

        Args:
            equipment_type (str): Name of the equipment

        Returns:
            float: Height of the equipment

        Raises:
            ValueError: If the equipment type is not found or has no height
        """
        try:
            height_values = self.site_params.loc[
                self.site_params['Equipment_type'] == equipment_type, 'Equipment_height'
            ].values

            if len(height_values) == 0:
                raise ValueError(
                    f"[get_equipment_height] No height found for equipment '{equipment_type}' in Site sheet")

            return float(height_values[0])

        except Exception as e:
            logger.error(f"[get_equipment_height] Failed to retrieve height for equipment '{equipment_type}': {e}")
            raise

    def component_maker(self):
        """
        Create components with emission parameters based on configuration data.
        Creates both leak (reparable=yes) and vent (reparable=no) versions.
        """
        logger.info("[component_maker] Creating components based on Excel configuration")

        # Added 10/07/2025
        logger.info("[component_maker] Creating components based on Excel configuration")

        # ADD THIS DEBUG LINE HERE:
        logger.critical(f"[DEBUG] self.emission_distribution_path = {self.emission_distribution_path}")
        print(f"[DEBUG] self.emission_distribution_path = {self.emission_distribution_path}")
        # Added 10/07/2025

        # Get relevant types used in simulation
        site_types_used = self.gfield_params['site_type'].unique()
        equipment_types_used = self.site_params.loc[
            self.site_params['Site_type'].isin(site_types_used),
            'Equipment_type'
        ].dropna().unique()

        component_types_used = self.equip_params.loc[
            (self.equip_params['Equipment_Type'].isin(equipment_types_used)) &
            (self.equip_params['Component_Count'] != 0),
            'Component_type'
        ].dropna().unique()

        logger.info(f"[component_maker] Component types to create: {list(component_types_used)}")

        # Load emission distribution once
        emission_distribution_dict = self._load_custom_emission_data(self.emission_distribution_path)

        component_counter = 0

        for comp_type in component_types_used:
            # Get ALL rows for this component type (both reparable=yes and no)
            rows = self.comp_params[self.comp_params['Component_type'] == comp_type]
            if rows.empty:
                logger.warning(f"[component_maker] No config found for component type '{comp_type}'")
                continue

            # Process each version (reparable and non-reparable if both exist)
            for _, row in rows.iterrows():
                # Parse reparable status
                reparable_value = str(row.get('reparable', '')).strip().lower()
                reparable = reparable_value in ['true', 'yes', '1']

                if reparable:
                    val = row.get("episodic_duration")
                    episodic_emission_duration = float(val) if pd.notna(val) and str(val).strip() != '' else 0
                else:
                    episodic_emission_duration = 0

                # Read episodic interval from Excel
                if reparable:
                    interval_val = row.get("episodic_interval")
                    episodic_emission_interval = float(interval_val) if pd.notna(interval_val) and str(
                        interval_val).strip() != '' else 0
                else:
                    episodic_emission_interval = 0

                # Create key suffix based on reparable status
                reparable_key = "reparable" if reparable else "nonreparable"
                logger.info(
                    f"[component_maker] Creating {comp_type}_{reparable_key} components (reparable={reparable})")

                # Get emission distribution for this component type
                emission_category = self._get_emission_category(comp_type)
                true_emission_distribution = self._get_custom_distribution(
                    emission_distribution_dict, comp_type, emission_category
                )

                # Parse leak parameters (only used if reparable=yes)
                leak_generation_probability = float(row.get('leak_generation_probability', 0)) if reparable else 0

                # Parse vent parameters (only used if reparable=no)
                vent_sizes = self._parse_vent_parameter(row.get('vent_sizes'), is_list=True) if not reparable else [0]
                vent_period = float(row.get('vent_period', 0)) if pd.notna(
                    row.get('vent_period')) and not reparable else 0
                vent_starts = self._parse_vent_parameter(row.get('vent_starts'), is_list=True) if not reparable else [0]

                # Handle 'inf' for vent_duration
                vent_duration_raw = row.get('vent_duration', 0)
                if not reparable and pd.notna(vent_duration_raw):
                    if str(vent_duration_raw).lower() == 'inf':
                        vent_duration = np.inf
                    else:
                        vent_duration = float(vent_duration_raw)
                else:
                    vent_duration = 0

                # Create 10-20 component instances for statistical diversity
                num_components = min(max(10, 20), 20)  # Always create 10-20 instances

                for j in range(num_components):
                    # Use clear naming: comp_type_reparable/nonreparable_index
                    comp_instance_key = f"{comp_type}_{reparable_key}_{j}"

                    # Parse vent generation probability for non-reparable components
                    if not reparable and 'vent_generation_probability' in row and pd.notna(
                            row.get('vent_generation_probability')):
                        vent_generation_prob = float(row.get('vent_generation_probability'))
                    else:
                        vent_generation_prob = None

                    component = Component(
                        name=comp_type,
                        base_reparable=reparable,
                        repair_cost_path=None,
                        emission_per_comp=leak_generation_probability,
                        emission_distribution=true_emission_distribution,
                        episodic_emission_duration=episodic_emission_duration,
                        episodic_emission_interval=episodic_emission_interval,
                        # episodic_emission_per_day=0,
                        # rate_of_episodic_events_per_component_per_day=0,
                        vent_sizes=vent_sizes,
                        vent_period=vent_period,
                        vent_starts=vent_starts,
                        vent_duration=vent_duration,
                        emission_data_path=self.emission_distribution_path,
                        dist_type='custom',
                        custom_emission_maker=make_custom_emission_maker(comp_type),
                        comp_index=component_counter
                    )

                    # Set the type attribute after creation
                    component.type = comp_type

                    # Set vent_generation_probability as an attribute if it exists
                    if vent_generation_prob is not None:
                        component.vent_generation_probability = vent_generation_prob

                    # Special handling for large emitters if needed
                    if "large_emitter" in comp_type:
                        component.custom_emission_maker = partial(episodic_emission_maker, component)

                    self.components[comp_instance_key] = component
                    component_counter += 1

                # for j in range(num_components):
                #     # Use clear naming: comp_type_reparable/nonreparable_index
                #     comp_instance_key = f"{comp_type}_{reparable_key}_{j}"
                #
                #     # Parse vent generation probability for non-reparable components
                #     if not reparable and 'vent_generation_probability' in row and pd.notna(
                #             row.get('vent_generation_probability')):
                #         vent_generation_prob = float(row.get('vent_generation_probability'))
                #     else:
                #         vent_generation_prob = None
                #
                #     # Build component parameters
                #     component_params = {
                #         'name': comp_type,
                #         'base_reparable': reparable,
                #         'repair_cost_path': None,
                #         'emission_per_comp': leak_generation_probability,
                #         'emission_distribution': true_emission_distribution,
                #         'episodic_emission_per_day': 0,
                #         'episodic_emission_duration': 0,
                #         'rate_of_episodic_events_per_component_per_day': 0,
                #         'vent_sizes': vent_sizes,
                #         'vent_period': vent_period,
                #         'vent_starts': vent_starts,
                #         'vent_duration': vent_duration,
                #         'emission_data_path': self.emission_distribution_path,
                #         'dist_type': 'custom',
                #         'custom_emission_maker': make_custom_emission_maker(comp_type),
                #         'comp_index': component_counter
                #     }
                #
                #     # Only add vent_generation_probability if it exists
                #     if vent_generation_prob is not None:
                #         component_params['vent_generation_probability'] = vent_generation_prob
                #
                #     component = Component(**component_params)
                #
                #     # Set the type attribute after creation
                #     component.type = comp_type
                #
                #     # Special handling for large emitters if needed
                #     if "large_emitter" in comp_type:
                #         component.custom_emission_maker = partial(episodic_emission_maker, component)
                #
                #     self.components[comp_instance_key] = component
                #     component_counter += 1

                # for j in range(num_components):
                #     # Use clear naming: comp_type_reparable/nonreparable_index
                #     comp_instance_key = f"{comp_type}_{reparable_key}_{j}"
                #
                #
                #     component = Component(
                #         name=comp_type,
                #         base_reparable=reparable,
                #         repair_cost_path=None,
                #         emission_per_comp=leak_generation_probability,
                #         emission_distribution=true_emission_distribution,
                #         episodic_emission_per_day=0,
                #         episodic_emission_duration=0,
                #         rate_of_episodic_events_per_component_per_day=0,
                #         vent_sizes=vent_sizes,
                #         vent_period=vent_period,
                #         vent_starts=vent_starts,
                #         vent_duration=vent_duration,
                #         emission_data_path=self.emission_distribution_path,
                #         dist_type='custom',
                #         custom_emission_maker=make_custom_emission_maker(comp_type),
                #         comp_index=component_counter
                #     )
                #
                #
                #     # Set the type attribute after creation
                #     component.type = comp_type
                #
                #     # Special handling for large emitters if needed
                #     if "large_emitter" in comp_type:
                #         component.custom_emission_maker = partial(episodic_emission_maker, component)
                #
                #     self.components[comp_instance_key] = component
                #     component_counter += 1

                    logger.debug(f"[component_maker] Created component {comp_instance_key}: "
                                 f"reparable={reparable}, "
                                 f"leak_prob={leak_generation_probability}, "
                                 f"vent_flux={vent_sizes[0] if vent_sizes and not reparable else 0}")

            logger.info(f"[component_maker] Total components created: {len(self.components)}")

            # Log summary
            reparable_components = sum(1 for k in self.components.keys() if "_reparable_" in k)
            nonreparable_components = sum(1 for k in self.components.keys() if "_nonreparable_" in k)
            logger.info(
                f"[component_maker] Created {reparable_components} reparable and {nonreparable_components} non-reparable components")



    # Commented 09/02/2025 AT 7:58 AM
    # def component_maker(self):
    #     """
    #     Create components with emission parameters based on configuration data.
    #     Creates both leak (reparable=yes) and vent (reparable=no) versions.
    #     """
    #     logger.info("[component_maker] Creating components based on Excel configuration")
    #
    #     # Get relevant types used in simulation
    #     site_types_used = self.gfield_params['site_type'].unique()
    #     equipment_types_used = self.site_params.loc[
    #         self.site_params['Site_type'].isin(site_types_used),
    #         'Equipment_type'
    #     ].dropna().unique()
    #
    #     component_types_used = self.equip_params.loc[
    #         (self.equip_params['Equipment_Type'].isin(equipment_types_used)) &
    #         (self.equip_params['Component_Count'] != 0),
    #         'Component_type'
    #     ].dropna().unique()
    #
    #     logger.info(f"[component_maker] Component types to create: {list(component_types_used)}")
    #
    #     # Load emission distribution once
    #     emission_distribution_dict = self._load_custom_emission_data(self.emission_distribution_path)
    #
    #     component_counter = 0
    #
    #     for comp_type in component_types_used:
    #         # Get ALL rows for this component type (both reparable=yes and no)
    #         rows = self.comp_params[self.comp_params['Component_type'] == comp_type]
    #         if rows.empty:
    #             logger.warning(f"[component_maker] No config found for component type '{comp_type}'")
    #             continue
    #
    #         # Process each version (reparable and non-reparable)
    #         for _, row in rows.iterrows():
    #             # Parse reparable status
    #             reparable_value = str(row.get('reparable', '')).strip().lower()
    #             reparable = reparable_value in ['true', 'yes', '1']
    #
    #             # Add suffix to distinguish versions
    #             version_suffix = "_leak" if reparable else "_vent"
    #             logger.info(
    #                 f"[component_maker] Creating {comp_type}{version_suffix} components (reparable={reparable})")
    #
    #             # Get emission distribution for this component type
    #             emission_category = self._get_emission_category(comp_type)
    #             true_emission_distribution = self._get_custom_distribution(
    #                 emission_distribution_dict, comp_type, emission_category
    #             )
    #
    #             # Parse leak parameters (only used if reparable=yes)
    #             leak_generation_probability = float(row.get('leak_generation_probability', 0))
    #
    #             # Parse vent parameters (only used if reparable=no)
    #             vent_sizes = self._parse_vent_parameter(row.get('vent_sizes'), is_list=True)
    #             vent_period = float(row.get('vent_period', 0)) if pd.notna(row.get('vent_period')) else 0
    #             vent_starts = self._parse_vent_parameter(row.get('vent_starts'), is_list=True)
    #
    #             # Handle 'inf' for vent_duration
    #             vent_duration_raw = row.get('vent_duration', 0)
    #             if pd.notna(vent_duration_raw):
    #                 if str(vent_duration_raw).lower() == 'inf':
    #                     vent_duration = np.inf
    #                 else:
    #                     vent_duration = float(vent_duration_raw)
    #             else:
    #                 vent_duration = 0
    #
    #             # Create 10-20 component instances for statistical diversity
    #             num_components = min(max(10, 20), 20)  # Always create 10-20 instances
    #
    #             for j in range(num_components):
    #                 # Use reparable status in the key name for clarity
    #                 comp_instance_key = f"{comp_type}_{reparable}_{j}"
    #
    #                 component = Component(
    #                     name=comp_type,
    #                     # type=comp_type,  # Make sure type is set
    #                     base_reparable=reparable,
    #                     repair_cost_path=None,  # Not using repair cost files for now
    #                     emission_per_comp=leak_generation_probability if reparable else 0,
    #                     emission_distribution=true_emission_distribution,
    #                     episodic_emission_per_day=0,  # Not using episodic for now
    #                     episodic_emission_duration=0,
    #                     rate_of_episodic_events_per_component_per_day=0,
    #                     vent_sizes=vent_sizes if not reparable else [0],
    #                     vent_period=vent_period if not reparable else 0,
    #                     vent_starts=vent_starts if not reparable else [0],
    #                     vent_duration=vent_duration if not reparable else 0,
    #                     emission_data_path=self.emission_distribution_path,
    #                     dist_type='custom',
    #                     custom_emission_maker=make_custom_emission_maker(comp_type),
    #                     comp_index=component_counter
    #                 )
    #
    #                 # Special handling for large emitters if needed
    #                 if "large_emitter" in comp_type:
    #                     component.custom_emission_maker = partial(episodic_emission_maker, component)
    #
    #                 self.components[comp_instance_key] = component
    #                 component_counter += 1
    #
    #                 logger.debug(f"[component_maker] Created component {comp_instance_key}: "
    #                              f"reparable={reparable}, "
    #                              f"leak_prob={leak_generation_probability if reparable else 0}, "
    #                              f"vent_flux={vent_sizes[0] if vent_sizes and not reparable else 0}")
    #
    #     logger.info(f"[component_maker] Total components created: {len(self.components)}")
    #
    #     # Log summary
    #     leak_components = sum(1 for k in self.components.keys() if "_True_" in k)
    #     vent_components = sum(1 for k in self.components.keys() if "_False_" in k)
    #     logger.info(
    #         f"[component_maker] Created {leak_components} leak components and {vent_components} vent components")

    def _parse_vent_parameter(self, value, is_list=False):
        """
        Helper to parse vent parameters which might be empty, single values, or lists.
        """
        if pd.isna(value) or value == '' or value is None:
            return [0] if is_list else 0

        if isinstance(value, (int, float)):
            return [float(value)] if is_list else float(value)

        if isinstance(value, str):
            try:
                # Try to parse as a single number
                num_val = float(value)
                return [num_val] if is_list else num_val
            except ValueError:
                # Maybe it's a list-like string
                if ',' in value:
                    values = [float(x.strip()) for x in value.split(',')]
                    return values if is_list else values[0]

        return [0] if is_list else 0

    # Commented 09/01/2025 AT 7:25PM
    # def component_maker(self):
    #     """
    #     Create components with emission parameters based on configuration data.
    #     This uses the passed-in DataFrames from the Excel file.
    #     """
    #     logger.info("[component_maker] Creating components based on Excel configuration")
    #
    #     # Step 1: Get relevant types used in simulation
    #     site_types_used = self.gfield_params['site_type'].unique()
    #     equipment_types_used = self.site_params.loc[
    #         self.site_params['Site_type'].isin(site_types_used),
    #         'Equipment_type'
    #     ].dropna().unique()
    #
    #     component_types_used = self.equip_params.loc[
    #         (self.equip_params['Equipment_Type'].isin(equipment_types_used)) &
    #         (self.equip_params['Component_Count'] != 0),
    #         'Component_type'
    #     ].dropna().unique()
    #
    #     print("[🧪 DEBUG] Columns in Components sheet:", list(self.comp_params.columns))
    #
    #     # ADD THE NEW DEBUG RIGHT HERE:
    #     logger.critical(f"🔍 COLUMNS DEBUG: {list(self.comp_params.columns)}")
    #     logger.critical(f"🔍 FIRST FEW ROWS:\n{self.comp_params.head()}")
    #
    #     logger.warning("[component_maker] 🧪 First 5 rows of self.comp_params:")
    #     logger.warning(self.comp_params.head(n=5).to_string())
    #
    #     logger.warning("[component_maker] 🧪 Getting types used...")
    #     site_types_used = self.gfield_params['site_type'].unique()
    #     logger.warning(f"[component_maker] ✅ Site types used: {site_types_used}")
    #
    #     equipment_types_used = self.site_params.loc[
    #         self.site_params['Site_type'].isin(site_types_used),
    #         'Equipment_type'
    #     ].dropna().unique()
    #     logger.warning(f"[component_maker] ✅ Equipment types selected: {equipment_types_used}")
    #
    #     component_types_used = self.equip_params.loc[
    #         (self.equip_params['Equipment_Type'].isin(equipment_types_used)) &
    #         (self.equip_params['Component_Count'] != 0),
    #         'Component_type'
    #     ].dropna().unique()
    #     logger.warning(f"[component_maker] ✅ Component types selected for use: {component_types_used}")
    #
    #     for comp_key in ['general_fugitive', 'tank_fugitive', 'large_emitter_se']:
    #         value = self.comp_params.loc[self.comp_params['Component_type'] == comp_key, 'reparable']
    #         print(f"[🧪 DEBUG] reparable for {comp_key}: {value.values if not value.empty else 'MISSING'}")
    #
    #     logger.info(f"[component_maker] Unique component types: {list(component_types_used)}")
    #
    #     component_counter = 0  # Unique ID for all components
    #
    #     for comp_type in component_types_used:
    #         #############################################
    #         row = self.comp_params[self.comp_params['Component_type'] == comp_type]
    #         if row.empty:
    #             logger.warning(f"[component_maker] No config row found for component type '{comp_type}'")
    #             continue
    #         row = row.iloc[0]
    #
    #         logger.critical(f"🔍 EXCEL ROW DEBUG for {comp_type}:")
    #         logger.critical(f"  Raw vent_sizes from Excel: {row.get('vent_sizes', 'MISSING')}")
    #         logger.critical(f"  Raw vent_period from Excel: {row.get('vent_period', 'MISSING')}")
    #         logger.critical(f"  Raw vent_duration from Excel: {row.get('vent_duration', 'MISSING')}")
    #         logger.critical(f"  Raw vent_starts from Excel: {row.get('vent_starts', 'MISSING')}")
    #
    #         # Parse if reparable
    #         reparable_value = str(row.get('reparable', '')).strip().lower()
    #         reparable = reparable_value in ['true', 'yes', '1']
    #         repair_cost_path = row.get('repair_cost_file', None)
    #
    #         # Load emission distribution
    #         emission_category = self._get_emission_category(comp_type)
    #         emission_distribution_dict = self._load_custom_emission_data(self.emission_distribution_path)
    #         true_emission_distribution = self._get_custom_distribution(
    #             emission_distribution_dict, comp_type, emission_category
    #         )
    #
    #         # Parse emission-related parameters
    #         leak_generation_probability = float(row['leak_generation_probability'])
    #         # episodic_per_day = float(row.get('rate_of_episodic_events_per_component_per_day', 0))
    #         episodic_per_day = float(row.get('expected_episodic_emissions_events_per_simulation', 0))
    #         # episodic_duration = float(row.get('episodic_emission_duration_min', 0))
    #         episodic_duration = float(row.get('episodic_emission_duration_sec', 0))
    #
    #         # Revert to original Poisson sampling for performance
    #         # avg_component_count = int(row.get("Component_Count", 1))
    #         # num_components = np.random.poisson(lam=avg_component_count)
    #
    #         # Defensible approach: Create optimal number of templates for statistical diversity
    #         avg_component_count = int(row.get("Component_Count", 1))
    #
    #         # Create enough templates for statistical diversity (10-20 per type)
    #         # This provides realistic component heterogeneity without performance penalty
    #         num_components = min(max(avg_component_count, 10), 20)
    #
    #         logger.info(
    #             f"[component_maker] 🎯 Creating {num_components} '{comp_type}' templates for statistical diversity")
    #
    #         if num_components == 0 and avg_component_count > 0:
    #             logger.warning(f"[component_maker] ⚠️ Poisson draw for '{comp_type}' returned 0 — forcing at least one")
    #             num_components = 1
    #
    #         logger.info(f"[component_maker] 🎲 Creating {num_components} '{comp_type}' components")
    #
    #         ##################################################
    #         for j in range(num_components):
    #             comp_instance_key = f"{comp_type}_{j}"  # For dictionary storage
    #
    #             component = Component(
    #                 name=comp_type,  # ← Clean name without suffix
    #                 base_reparable=reparable,
    #                 repair_cost_path=repair_cost_path,
    #                 emission_per_comp=leak_generation_probability,
    #                 emission_distribution=true_emission_distribution,
    #                 episodic_emission_per_day=episodic_per_day,
    #                 episodic_emission_duration=episodic_duration,
    #                 # rate_of_episodic_events_per_component_per_day=episodic_per_day,
    #                 rate_of_episodic_events_per_component_per_day=episodic_per_day,
    #
    #                 # vent_sizes=[float(row['vent_sizes'])] if pd.notna(row['vent_sizes']) and row[
    #                 #     'vent_sizes'] > 0 else [0], # commented 07/27/2025 11:16 PM
    #
    #                 vent_sizes=[float(row['vent_sizes'])] if pd.notna(row['vent_sizes']) else [0],
    #
    #                 vent_period=float(row['vent_period']) if pd.notna(row['vent_period']) else 0,
    #                 vent_starts=[float(row['vent_starts'])] if pd.notna(row['vent_starts']) else [0],
    #                 vent_duration=float(row['vent_duration']) if pd.notna(row['vent_duration']) else 0,
    #
    #                 emission_data_path=self.emission_distribution_path,
    #                 dist_type='custom',
    #                 custom_emission_maker=make_custom_emission_maker(comp_type),
    #                 comp_index=component_counter
    #             )
    #
    #             # For large emitters, bind the episodic maker now that component exists
    #             if "large_emitter" in comp_type:
    #                 component.custom_emission_maker = partial(episodic_emission_maker, component)
    #
    #             self.components[comp_instance_key] = component  # Store with suffix key
    #             component_counter += 1
    #
    #     logger.info(f"[component_maker] 🕒 Total simulation time = {self.time_obj.total_time_steps} min")
    #     logger.info(f"[component_maker] Total components created: {len(self.components)}")
    #
    #     # # Debugging log!
    #     # # ADD THIS DEBUG BLOCK HERE:
    #     # logger.critical("🔍 COMPONENT MAKER DEBUG - Final component values:")
    #     # for comp_key, comp_obj in self.components.items():
    #     #     if "large_emitter" in comp_key:
    #     #         logger.critical(f"  {comp_key}:")
    #     #         logger.critical(f"    vent_sizes: {getattr(comp_obj, 'vent_sizes', 'MISSING')}")
    #     #         logger.critical(f"    vent_period: {getattr(comp_obj, 'vent_period', 'MISSING')}")
    #     #         logger.critical(f"    vent_duration: {getattr(comp_obj, 'vent_duration', 'MISSING')}")
    #     #         logger.critical(f"    vent_starts: {getattr(comp_obj, 'vent_starts', 'MISSING')}")
    #     # # Debugging log!

    # @staticmethod
    # def normalize_name(name) -> str:
    #     """
    #     Normalize names across Equipment, Components, and Site sheets.
    #     - Handles NaN/missing values safely.
    #     - Lowercases + replaces spaces with underscores.
    #     """
    #     if pd.isna(name):  # if cell is empty or NaN
    #         return ""
    #     return str(name).strip().lower().replace(" ", "_")
    @staticmethod
    def normalize_name(name) -> str:
        """
        Normalize names across Equipment, Components, and Site sheets.
        - Handles NaN/missing values safely.
        - Lowercases + replaces spaces with underscores.
        """
        if pd.isna(name):  # if cell is empty or NaN
            return ""
        return str(name).strip().lower().replace(" ", "_")

    def assign_components_to_equipment(self, site, equip_dict, site_type, comp_dict):
        """
        Assign components to equipment for a given site.
        - Part A: Place equipment in tight clusters (pad-like grouping).
        - Part B: Attach pneumatics/exhausts to host equipment instead of standalone placement.
        """
        comp_index = 0
        site_w, site_h = site.site_width, site.site_height

        # Define cluster zones for main equipment
        equipment_clusters = {
            "wellhead": {"x_range": (0.0 * site_w, 0.25 * site_w), "y_range": (0.0 * site_h, 0.33 * site_h)},
            "line_heater": {"x_range": (0.25 * site_w, 0.5 * site_w), "y_range": (0.0 * site_h, 0.33 * site_h)},
            "separator": {"x_range": (0.5 * site_w, 0.75 * site_w), "y_range": (0.0 * site_h, 0.33 * site_h)},
            "dehydrator": {"x_range": (0.75 * site_w, 1.0 * site_w), "y_range": (0.0 * site_h, 0.33 * site_h)},
            "tank": {"x_range": (0.0 * site_w, 0.33 * site_w), "y_range": (0.33 * site_h, 0.67 * site_h)},
            "compressor": {"x_range": (0.33 * site_w, 0.67 * site_w), "y_range": (0.33 * site_h, 0.67 * site_h)},
            # "flare": {"x_range": (0.67 * site_w, 1.0 * site_w), "y_range": (0.33 * site_h, 1.0 * site_h)},
            #  "flare": {"x_range": (0.93 * site_w, 1.0 * site_w),
            # "y_range": (0.85 * site_h, 1.0 * site_h)},
            "flare": {"x_range": (0.97 * site_w, 1.02 * site_w),
                      "y_range": (0.90 * site_h, 1.02 * site_h)},

            # exhaust & pneumatics handled separately
        }

        # Group equipment by type
        equipment_by_type = defaultdict(list)
        for eq_name, equip_info in equip_dict.items():
            equip_type = self.normalize_name(equip_info['type'])
            equipment_by_type[equip_type].append((eq_name, equip_info))

        final_comp_dict = {}

        # --- Place each equipment type ---
        for equip_type, equip_list in equipment_by_type.items():
            total_count = len(equip_list)

            # === Part B: Handle special cases ===
            if equip_type == "pneumatic_device":
                # Attach to wellheads/separators/dehydrators
                possible_hosts = [k for k, v in site.equip_dict.items()
                                  if v["type"] in ["wellhead", "separator", "dehydrator"]]
                if not possible_hosts:
                    logger.warning("[assign_components] No hosts found for Pneumatics, skipping placement")
                    continue

                for eq_name, equip_info in equip_list:
                    host_key = random.choice(possible_hosts)
                    host_pos = site.equip_dict[host_key]["position"]
                    offset = np.random.uniform(-0.5, 0.5, size=2)
                    x, y, z = host_pos[0] + offset[0], host_pos[1] + offset[1], host_pos[2]
                    equip_info["position"] = (x, y, z)
                    equip_info["attached_to"] = host_key
                continue

            if equip_type == "exhaust":
                # Attach to compressors or line heaters
                possible_hosts = [k for k, v in site.equip_dict.items()
                                  if v["type"] in ["compressor", "line_heater"]]
                if not possible_hosts:
                    logger.warning("[assign_components] No hosts found for Exhaust, skipping placement")
                    continue

                for eq_name, equip_info in equip_list:
                    host_key = random.choice(possible_hosts)
                    host_pos = site.equip_dict[host_key]["position"]
                    offset = np.random.uniform(-0.5, 0.5, size=2)
                    x, y, z = host_pos[0] + offset[0], host_pos[1] + offset[1], host_pos[2] + 1.0
                    equip_info["position"] = (x, y, z)
                    equip_info["attached_to"] = host_key
                continue

            # === Part A: Normal cluster-based placement ===
            cluster = equipment_clusters.get(equip_type, {"x_range": (0, site_w), "y_range": (0, site_h)})
            x_range, y_range = cluster["x_range"], cluster["y_range"]
            cluster_width = x_range[1] - x_range[0]
            cluster_height = y_range[1] - y_range[0]

            cols = int(np.ceil(np.sqrt(total_count)))
            rows = int(np.ceil(total_count / cols))
            x_spacing = cluster_width / cols
            y_spacing = cluster_height / rows

            for idx, (eq_name, equip_info) in enumerate(equip_list):
                row_idx = idx // cols
                col_idx = idx % cols
                x = x_range[0] + (col_idx + 0.5) * x_spacing
                y = y_range[0] + (row_idx + 0.5) * y_spacing
                x += np.random.uniform(-0.1, 0.1) * x_spacing
                y += np.random.uniform(-0.1, 0.1) * y_spacing
                z = equip_info["height"]

                equip_info["position"] = (x, y, z)

        # --- Assign components (unchanged logic) ---
        for equip_type, equip_list in equipment_by_type.items():
            for eq_name, equip_info in equip_list:
                position = equip_info.get("position")
                if not position:
                    continue

                comp_rows = self.equip_params[
                    (self.equip_params.Equipment_Type.apply(self.normalize_name) == equip_type) &
                    (self.equip_params.Component_Count > 0)
                    ]

                for _, row in comp_rows.iterrows():
                    comp_type = self.normalize_name(row["Component_type"])
                    comp_count = int(row["Component_Count"])

                    # Determine reparable vs nonreparable
                    emitter_mode_check = self.equip_params[
                        (self.equip_params.Equipment_Type.apply(self.normalize_name) == equip_type) &
                        (self.equip_params.Component_type.apply(self.normalize_name) == comp_type)
                        ]
                    component_emitter_mode = None
                    if not emitter_mode_check.empty:
                        vals = emitter_mode_check["Emitter_Mode"].dropna()
                        if not vals.empty:
                            component_emitter_mode = str(vals.iloc[0]).strip().lower()

                    if component_emitter_mode in ['continuous_vent', 'episodic_vent']:
                        component_suffix = "nonreparable"
                        is_vent = True
                    else:
                        component_suffix = "reparable"
                        is_vent = False

                    matching_keys = [k for k in comp_dict if k.startswith(f"{comp_type}_{component_suffix}_")]
                    if not matching_keys:
                        matching_keys = [k for k in comp_dict if k.startswith(f"{comp_type}_")]
                        if not matching_keys:
                            continue
                    random.shuffle(matching_keys)

                    for i in range(comp_count):
                        selected_key = matching_keys[i % len(matching_keys)]
                        equipment_name = eq_name.replace(' ', '_')
                        comp_key = f"{equipment_name}_{comp_type}_{comp_index}"

                        component_obj = copy.deepcopy(comp_dict[selected_key])
                        component_obj.comp_index = comp_index
                        component_obj.site_index = site.site_index
                        component_obj.equipment_name = equipment_name
                        component_obj.comp_key = comp_key

                        final_comp_dict[comp_key] = {
                            "parameters": component_obj,
                            "position": position,
                            "height": position[2],
                            "comp_indexes": [comp_index],
                            "equipment_name": equipment_name,
                            "type": component_obj.type,
                            "is_vent": is_vent,
                            "emitter_mode": component_emitter_mode
                        }
                        comp_index += 1

        site.comp_dict = final_comp_dict
        site.emissions_df = pd.DataFrame()

        # Generate emissions for each component
        for comp_key, comp_data in final_comp_dict.items():
            component = comp_data["parameters"]
            from EmissionSimModules.emission_class_functions import create_emission
            emissions = create_emission(
                comp_name=comp_key,
                site=site,
                time=self.time,
                emitter_mode=comp_data.get("emitter_mode", None)
            )
            if emissions is None or (isinstance(emissions, list) and len(emissions) == 0):
                continue
            if not isinstance(emissions, pd.DataFrame):
                emissions = pd.DataFrame(emissions)
            if emissions.empty:
                continue
            if "emission_uuid" not in emissions.columns:
                emissions["emission_uuid"] = [str(uuid.uuid4()) for _ in range(len(emissions))]
            if "repair_cost" not in emissions.columns:
                emissions["repair_cost"] = 0.0

            site.emissions_df = pd.concat([site.emissions_df, emissions], ignore_index=True)

        self._site_level_emissions.append(site.emissions_df)
        return final_comp_dict

    # Commented 9/16/2025 AT 9:43 AM. This used to work but I realized that in a site there are potential overlaps
    # within equipment position..

    # def assign_components_to_equipment(self, site, equip_dict, site_type, comp_dict):
    #     """
    #     Assign components to equipment for a given site.
    #     """
    #     comp_index = 0
    #     site_w, site_h = site.site_width, site.site_height
    #
    #     equipment_clusters = {
    #         "Wellhead": {"x_range": (0.0 * site_w, 0.25 * site_w), "y_range": (0.0 * site_h, 0.33 * site_h)},
    #         "Line_Heater": {"x_range": (0.25 * site_w, 0.5 * site_w), "y_range": (0.0 * site_h, 0.33 * site_h)},
    #         "Separator": {"x_range": (0.5 * site_w, 0.75 * site_w), "y_range": (0.0 * site_h, 0.33 * site_h)},
    #         "Dehydrator": {"x_range": (0.75 * site_w, 1.0 * site_w), "y_range": (0.0 * site_h, 0.33 * site_h)},
    #         "Tank": {"x_range": (0.0 * site_w, 0.33 * site_w), "y_range": (0.33 * site_h, 0.67 * site_h)},
    #         "Compressor": {"x_range": (0.33 * site_w, 0.67 * site_w), "y_range": (0.33 * site_h, 0.67 * site_h)},
    #         "Flare": {"x_range": (0.67 * site_w, 1.0 * site_w), "y_range": (0.33 * site_h, 1.0 * site_h)},
    #         "Exhaust": {"x_range": (0.0 * site_w, 0.5 * site_w), "y_range": (0.67 * site_h, 1.0 * site_h)},
    #         "Pneumatic_Device": {"x_range": (0.5 * site_w, 1.0 * site_w), "y_range": (0.67 * site_h, 1.0 * site_h)}
    #     }
    #
    #     equipment_by_type = defaultdict(list)
    #     for eq_name, equip_info in equip_dict.items():
    #         equip_type = self.normalize_name(equip_info['type'])
    #         equipment_by_type[equip_type].append((eq_name, equip_info))
    #
    #     # # This is for debugging purposes only!
    #     # # ADD THIS DEBUG LINE HERE:
    #     # for equip_type in equipment_by_type.keys():
    #     #     if "exhaust" in equip_type.lower():
    #     #         logger.critical(f"[CHECK] Found Exhaust equipment type: {equip_type}")
    #     # # This is for debugging purposes only!
    #
    #     final_comp_dict = {}
    #
    #     for equip_type, equip_list in equipment_by_type.items():
    #         total_count = len(equip_list)
    #         site_equip_rows = self.site_params[
    #             (self.site_params.Site_type == site_type) & (self.site_params.Equipment_type == equip_type)
    #             ]
    #         if site_equip_rows.empty:
    #             raise ValueError(
    #                 f"[assign_components_to_equipment] No matching rows for '{equip_type}' at site type '{site_type}'")
    #
    #         cluster = equipment_clusters.get(equip_type, {"x_range": (0, site_w), "y_range": (0, site_h)})
    #         x_range, y_range = cluster["x_range"], cluster["y_range"]
    #
    #         cols = int(np.ceil(np.sqrt(total_count)))
    #         rows = int(np.ceil(total_count / cols))
    #         x_spacing = (x_range[1] - x_range[0]) / cols
    #         y_spacing = (y_range[1] - y_range[0]) / rows
    #
    #         for idx, (eq_name, equip_info) in enumerate(equip_list):
    #             row_idx = idx // cols
    #             col_idx = idx % cols
    #             x = x_range[0] + col_idx * x_spacing + x_spacing / 2
    #             y = y_range[0] + row_idx * y_spacing + y_spacing / 2
    #             z = equip_info["height"]
    #
    #             site.equip_dict[eq_name]['position'] = (x, y, z)
    #
    #             # Read Emitter_Mode for this equipment type
    #             emitter_mode = None
    #             if 'Emitter_Mode' in self.equip_params.columns:
    #
    #                 # For Debugging purposes only!
    #                 # ADD THESE DEBUG LINES HERE:
    #                 if "exhaust" in equip_type.lower():
    #                     logger.critical(f"[CHECK] Looking for Exhaust in Equipment_Type column")
    #                     logger.critical(
    #                         f"[CHECK] Equipment types in Excel: {self.equip_params['Equipment_Type'].unique()}")
    #                     exhaust_rows = self.equip_params[self.equip_params['Equipment_Type'].str.lower() == 'exhaust']
    #                     logger.critical(f"[CHECK] Found {len(exhaust_rows)} Exhaust rows")
    #                     if not exhaust_rows.empty:
    #                         logger.critical(
    #                             f"[CHECK] Exhaust Emitter_Mode values: {exhaust_rows['Emitter_Mode'].values}")
    #                 # For Debugging purposes only!
    #
    #                 # emitter_mode_check = self.equip_params[
    #                 #     self.equip_params.Equipment_Type.apply(self.normalize_name) == equip_type
    #                 #     ]
    #
    #                 # emitter_mode_check = self.equip_params[
    #                 #     (self.equip_params.Equipment_Type.apply(self.normalize_name) == equip_type) &
    #                 #     (self.equip_params.Component_type.apply(self.normalize_name) == comp_type)
    #                 #     ]
    #                 #
    #                 # logger.critical(f"[DEBUG] Matching emitter_mode for equip='{equip_type}', component='{comp_type}'")
    #                 # logger.critical(emitter_mode_check)
    #                 #
    #                 # logger.critical(f"[DEBUG] Matching rows for equip_type='{equip_type}':\n{emitter_mode_check}")
    #
    #                 # emitter_mode_check = self.equip_params[
    #                 #     self.equip_params.Equipment_Type == equip_type
    #                 #     ]
    #                 # if not emitter_mode_check.empty:
    #                 #     # emitter_mode_value = emitter_mode_check['Emitter_Mode'].iloc[0]
    #                 #
    #                 #     # ✅ DEBUG: Show the raw Emitter_Mode from Excel before anything is done
    #                 #     print("[DEBUG] Raw Emitter_Mode cell value:",
    #                 #           repr(emitter_mode_check.loc[emitter_mode_check.index[0], "Emitter_Mode"]))
    #
    #                     # Get the first non-null Emitter_Mode value
    #                     emitter_mode_values = emitter_mode_check['Emitter_Mode'].dropna()
    #                     if not emitter_mode_values.empty:
    #                         emitter_mode_value = emitter_mode_values.iloc[0]
    #                     else:
    #                         emitter_mode_value = emitter_mode_check['Emitter_Mode'].iloc[0]
    #
    #                     # # This is for debugging purposes only!
    #                     # # ADD THIS NEW LINE HERE:
    #                     # if "exhaust" in equip_type.lower():
    #                     #     logger.critical(
    #                     #         f"[CHECK] Exhaust raw emitter_mode_value from Excel = '{emitter_mode_value}'")
    #                     # # This is for debugging purposes only!
    #
    #                     if pd.notna(emitter_mode_value):
    #                         emitter_mode = emitter_mode_value
    #                         logger.warning(f"[DEBUG] Using emitter_mode='{emitter_mode}' for equip_type='{equip_type}'")
    #
    #                         logger.info(f"[assign_components] Found Emitter_Mode='{emitter_mode}' for {equip_type}")
    #
    #                         # # This is for debugging purposes only!
    #                         # # ADD THIS NEW LINE HERE:
    #                         # if "exhaust" in equip_type.lower():
    #                         #     logger.critical(f"[CHECK] Exhaust emitter_mode = {emitter_mode}")
    #                         # # This is for debugging purposes only!
    #
    #             # comp_rows = self.equip_params[
    #             #     (self.equip_params.Equipment_Type == equip_type) & (self.equip_params.Component_Count > 0)
    #             #     ]
    #             comp_rows = self.equip_params[
    #                 (self.equip_params.Equipment_Type.apply(self.normalize_name) == equip_type) &
    #                 (self.equip_params.Component_Count > 0)
    #                 ]
    #
    #             for _, row in comp_rows.iterrows():
    #                 comp_type = self.normalize_name(row["Component_type"])
    #                 comp_count = int(row["Component_Count"])
    #
    #                 # This way
    #                 # ✅ Now that comp_type is known, check for emitter_mode match:
    #                 emitter_mode_check = self.equip_params[
    #                     (self.equip_params.Equipment_Type.apply(self.normalize_name) == equip_type) &
    #                     (self.equip_params.Component_type.apply(self.normalize_name) == comp_type)
    #                     ]
    #
    #                 logger.critical(f"[DEBUG] Matching emitter_mode for equip='{equip_type}', component='{comp_type}'")
    #                 logger.critical(emitter_mode_check)
    #
    #                 # Grab the emitter_mode (if any)
    #                 component_emitter_mode = None
    #                 if not emitter_mode_check.empty:
    #                     emitter_mode_values = emitter_mode_check["Emitter_Mode"].dropna()
    #                     if not emitter_mode_values.empty:
    #                         component_emitter_mode = str(emitter_mode_values.iloc[0]).strip().lower()
    #
    #                 # This way
    #
    #                 # Determine which component version to use based on emitter_mode
    #                 if component_emitter_mode in ['continuous_vent', 'episodic_vent']:
    #                 # if emitter_mode in ['continuous_vent', 'episodic_vent']:
    #                     # For vents, look for non-reparable components
    #                     component_suffix = "nonreparable"
    #                     is_vent = True
    #                     logger.info(
    #                         f"[assign_components] Selecting non-reparable {comp_type} for {equip_type} (vent mode)")
    #                 else:
    #                     # For leaks, look for reparable components
    #                     component_suffix = "reparable"
    #                     is_vent = False
    #                     logger.info(f"[assign_components] Selecting reparable {comp_type} for {equip_type} (leak mode)")
    #
    #                 # Get matching component keys
    #                 matching_keys = [k for k in comp_dict
    #                                  if k.startswith(f"{comp_type}_{component_suffix}_")]
    #
    #                 if not matching_keys:
    #                     logger.error(f"[assign_components] No {component_suffix} components found for {comp_type}")
    #                     # Fallback: try to find any component of this type
    #                     matching_keys = [k for k in comp_dict if k.startswith(f"{comp_type}_")]
    #                     if not matching_keys:
    #                         logger.error(f"[assign_components] No components found at all for {comp_type}")
    #                         continue
    #
    #                 # Shuffle to ensure fair random selection
    #                 random.shuffle(matching_keys)
    #
    #                 # Create components
    #                 for i in range(comp_count):
    #                     if not matching_keys:
    #                         logger.warning(f"[assign_components] No '{comp_type}' components available")
    #                         break
    #
    #                     # Cycle through available templates
    #                     selected_key = matching_keys[i % len(matching_keys)]
    #
    #                     equipment_name = eq_name.replace(' ', '_')
    #                     comp_name = comp_type
    #                     comp_key = f"{equipment_name}_{comp_name}_{comp_index}"
    #
    #                     component_obj = copy.deepcopy(comp_dict[selected_key])
    #                     component_obj.comp_index = comp_index
    #                     component_obj.site_index = site.site_index
    #                     component_obj.equipment_name = equipment_name
    #                     component_obj.comp_key = comp_key
    #
    #                     # Ensure component has correct type attribute
    #                     if not hasattr(component_obj, 'type'):
    #                         component_obj.type = comp_type
    #
    #                     logger.debug(
    #                         f"[assign_components] Created component: comp_key='{comp_key}', "
    #                         f"reparable={getattr(component_obj, 'base_reparable', True)}, "
    #                         f"emitter_mode={emitter_mode}")
    #
    #                     final_comp_dict[comp_key] = {
    #                         "parameters": component_obj,
    #                         "position": (x, y, z),
    #                         "height": z,
    #                         "comp_indexes": [comp_index],
    #                         "equipment_name": equipment_name,
    #                         "type": component_obj.type,
    #                         "is_vent": is_vent,
    #                         "emitter_mode": component_emitter_mode
    #                         # "emitter_mode": emitter_mode
    #                     }
    #
    #                     comp_index += 1
    #
    #     site.comp_dict = final_comp_dict
    #     site.emissions_df = pd.DataFrame()
    #
    #     # Generate emissions for each component
    #     for comp_key, comp_data in final_comp_dict.items():
    #         component = comp_data["parameters"]
    #
    #         # Use the custom emission maker
    #         from EmissionSimModules.emission_class_functions import create_emission
    #         # emissions = create_emission(comp_name=comp_key, site=site, time=self.time)
    #         logger.critical(f"[CHECK] Calling create_emission() with emitter_mode={comp_data.get('emitter_mode')}")
    #
    #         emissions = create_emission(
    #             comp_name=comp_key,
    #             site=site,
    #             time=self.time,
    #             emitter_mode=comp_data.get("emitter_mode", None)
    #         )
    #
    #         if emissions is None or (isinstance(emissions, list) and len(emissions) == 0):
    #             logger.warning(f"[assign_components] No emissions generated for {comp_key}")
    #             continue
    #
    #         if not isinstance(emissions, pd.DataFrame):
    #             try:
    #                 emissions = pd.DataFrame(emissions)
    #             except Exception as e:
    #                 logger.error(f"[assign_components] Failed to convert emissions to DataFrame for {comp_key}: {e}")
    #                 continue
    #
    #         if emissions.empty:
    #             logger.info(f"[assign_components] Empty emissions from {comp_key}")
    #             continue
    #
    #         if "emission_uuid" not in emissions.columns:
    #             emissions["emission_uuid"] = [str(uuid.uuid4()) for _ in range(len(emissions))]
    #
    #         if "repair_cost" not in emissions.columns:
    #             emissions["repair_cost"] = 0.0
    #
    #         site.emissions_df = pd.concat([site.emissions_df, emissions], ignore_index=True)
    #         logger.info(f"[assign_components] Added {len(emissions)} emissions from {comp_key}")
    #
    #     logger.info(f"[assign_components] Total components added: {len(final_comp_dict)}")
    #
    #     if not site.emissions_df.empty:
    #         logger.info(f"[assign_components] Total emissions for site: {len(site.emissions_df)}")
    #
    #     self._site_level_emissions.append(site.emissions_df)
    #
    #     return final_comp_dict

    # # This works. Do not delete! 09/02/2025 AT 7:58AM
    # def assign_components_to_equipment(self, site, equip_dict, site_type, comp_dict):
    #     """
    #     Assign components to equipment for a given site.
    #     """
    #     # logger.info(f"[assign_components_to_equipment] 🚧 Starting component assignment for site '{site.name}'")
    #     # logger.warning(f"[assign_components_to_equipment] ⚠️ Component types available: {list(comp_dict.keys())}")
    #     for comp_key, comp_obj in comp_dict.items():
    #         logger.warning(f"[assign_components_to_equipment]   - {comp_key}: type={type(comp_obj)}")
    #
    #     comp_index = 0
    #     site_w, site_h = site.site_width, site.site_height
    #
    #     # equipment_clusters = {
    #     #     "Wellheads": {"x_range": (0.0 * site_w, 0.3 * site_w), "y_range": (0.0 * site_h, 0.5 * site_h)},
    #     #     "Separators": {"x_range": (0.3 * site_w, 0.6 * site_w), "y_range": (0.0 * site_h, 0.5 * site_h)},
    #     #     "Storage Tanks": {"x_range": (0.0 * site_w, 0.3 * site_w), "y_range": (0.5 * site_h, 1.0 * site_h)},
    #     #     "Dehydrators": {"x_range": (0.3 * site_w, 0.6 * site_w), "y_range": (0.5 * site_h, 1.0 * site_h)},
    #     #     "Combustors/Flares": {"x_range": (0.6 * site_w, 1.0 * site_w), "y_range": (0.0 * site_h, 1.0 * site_h)}
    #     # }
    #
    #     equipment_clusters = {
    #         "Wellhead": {
    #             "x_range": (0.0 * site_w, 0.25 * site_w),
    #             "y_range": (0.0 * site_h, 0.33 * site_h)
    #         },
    #         "Line_Heater": {
    #             "x_range": (0.25 * site_w, 0.5 * site_w),
    #             "y_range": (0.0 * site_h, 0.33 * site_h)
    #         },
    #         "Separator": {
    #             "x_range": (0.5 * site_w, 0.75 * site_w),
    #             "y_range": (0.0 * site_h, 0.33 * site_h)
    #         },
    #         "Dehydrator": {
    #             "x_range": (0.75 * site_w, 1.0 * site_w),
    #             "y_range": (0.0 * site_h, 0.33 * site_h)
    #         },
    #         "Tank": {
    #             "x_range": (0.0 * site_w, 0.33 * site_w),
    #             "y_range": (0.33 * site_h, 0.67 * site_h)
    #         },
    #         "Compressor": {
    #             "x_range": (0.33 * site_w, 0.67 * site_w),
    #             "y_range": (0.33 * site_h, 0.67 * site_h)
    #         },
    #         "Flare": {
    #             "x_range": (0.67 * site_w, 1.0 * site_w),
    #             "y_range": (0.33 * site_h, 1.0 * site_h)
    #         },
    #         "Exhaust": {
    #             "x_range": (0.0 * site_w, 0.5 * site_w),
    #             "y_range": (0.67 * site_h, 1.0 * site_h)
    #         },
    #         "Pneumatic Device": {
    #             "x_range": (0.5 * site_w, 1.0 * site_w),
    #             "y_range": (0.67 * site_h, 1.0 * site_h)
    #         }
    #     }
    #
    #     # This works
    #     # equipment_clusters = {
    #     #     "Wellhead": {
    #     #         "x_range": (0.0 * site_w, 0.25 * site_w),
    #     #         "y_range": (0.0 * site_h, 0.33 * site_h)
    #     #     },
    #     #     "Line_Heater": {  # Added Line Heaters
    #     #         "x_range": (0.25 * site_w, 0.5 * site_w),
    #     #         "y_range": (0.0 * site_h, 0.33 * site_h)
    #     #     },
    #     #     "Separator": {
    #     #         "x_range": (0.5 * site_w, 0.75 * site_w),
    #     #         "y_range": (0.0 * site_h, 0.33 * site_h)
    #     #     },
    #     #     "Dehydrator": {
    #     #         "x_range": (0.75 * site_w, 1.0 * site_w),
    #     #         "y_range": (0.0 * site_h, 0.33 * site_h)
    #     #     },
    #     #     "Tank": {
    #     #         "x_range": (0.0 * site_w, 0.33 * site_w),
    #     #         "y_range": (0.33 * site_h, 0.67 * site_h)
    #     #     },
    #     #     "Compressor": {
    #     #         "x_range": (0.33 * site_w, 0.67 * site_w),
    #     #         "y_range": (0.33 * site_h, 0.67 * site_h)
    #     #     },
    #     #     "Flare": {
    #     #         "x_range": (0.67 * site_w, 1.0 * site_w),
    #     #         "y_range": (0.33 * site_h, 1.0 * site_h)
    #     #     }
    #
    #     # }
    #
    #     equipment_by_type = defaultdict(list)
    #     for eq_name, equip_info in equip_dict.items():
    #         # equip_type = equip_info['type']
    #         equip_type = self.normalize_name(equip_info['type'])
    #
    #         equipment_by_type[equip_type].append((eq_name, equip_info))
    #
    #     # logger.critical(f"🔍 EQUIPMENT TYPES FOUND: {list(equipment_by_type.keys())}")
    #
    #     final_comp_dict = {}
    #     for equip_type, equip_list in equipment_by_type.items():
    #         total_count = len(equip_list)
    #         site_equip_rows = self.site_params[
    #             (self.site_params.Site_type == site_type) & (self.site_params.Equipment_type == equip_type)
    #             ]
    #         if site_equip_rows.empty:
    #             raise ValueError(
    #                 f"[assign_components_to_equipment] ❌ No matching rows for '{equip_type}' at site type '{site_type}'")
    #
    #         cluster = equipment_clusters.get(equip_type, {"x_range": (0, site_w), "y_range": (0, site_h)})
    #
    #         # ADD THIS LINE RIGHT AFTER:
    #         logger.critical(
    #             f"🔍 CLUSTER LOOKUP: equip_type='{equip_type}' → found_cluster={'YES' if equip_type in equipment_clusters else 'NO, using fallback'}")
    #
    #         x_range, y_range = cluster["x_range"], cluster["y_range"]
    #         cols = int(np.ceil(np.sqrt(total_count)))
    #         rows = int(np.ceil(total_count / cols))
    #         x_spacing = (x_range[1] - x_range[0]) / cols
    #         y_spacing = (y_range[1] - y_range[0]) / rows
    #
    #         for idx, (eq_name, equip_info) in enumerate(equip_list):
    #
    #             row_idx = idx // cols
    #             col_idx = idx % cols
    #             x = x_range[0] + col_idx * x_spacing + x_spacing / 2
    #             y = y_range[0] + row_idx * y_spacing + y_spacing / 2
    #             z = equip_info["height"]
    #
    #             site.equip_dict[eq_name]['position'] = (x, y, z)
    #
    #             logger.info(
    #                 f"[assign_components_to_equipment] 📌 Equipment '{eq_name}' (type={equip_type}) placed at position (x={x:.2f}, y={y:.2f}, z={z:.2f})")
    #
    #             # logger.critical(
    #             #     f"🔍 EQUIPMENT DEBUG: {eq_name} → type={equip_type}, position=({x:.2f}, {y:.2f}, {z:.2f})")
    #
    #             comp_rows = self.equip_params[
    #                 (self.equip_params.Equipment_Type == equip_type) & (self.equip_params.Component_Count > 0)
    #                 ]
    #             # Read Emitter_Mode for this equipment type if it exists
    #             # emitter_mode = None
    #             # if 'Emitter_Mode' in row.columns:
    #             #     emitter_mode = row.get('Emitter_Mode', None)
    #             #     if pd.notna(emitter_mode):
    #             #         logger.info(f"[assign_components] Found Emitter_Mode='{emitter_mode}' for {equip_type}")
    #
    #             # Read Emitter_Mode for this equipment type if it exists
    #             emitter_mode = None
    #             if 'Emitter_Mode' in self.equip_params.columns:
    #                 emitter_mode_check = self.equip_params[
    #                     (self.equip_params.Equipment_Type == equip_type)
    #                 ]
    #                 if not emitter_mode_check.empty:
    #                     emitter_mode = emitter_mode_check['Emitter_Mode'].iloc[0]
    #                     if pd.notna(emitter_mode):
    #                         logger.info(f"[assign_components] Found Emitter_Mode='{emitter_mode}' for {equip_type}")
    #
    #
    #             for _, row in comp_rows.iterrows():
    #                 # comp_type = row["Component_type"]
    #                 comp_type = self.normalize_name(row["Component_type"])
    #
    #                 comp_count = int(row["Component_Count"])
    #
    #                 # Step 1: Get all component names that match this type
    #                 matching_keys = [k for k in comp_dict if k.startswith(f"{comp_type}_")]
    #
    #                 # Filter components based on emitter_mode
    #                 if emitter_mode in ['continuous_vent', 'episodic_vent']:
    #                     # For vents, look for components where reparable=no
    #                     matching_keys = [k for k in comp_dict
    #                                      if k.startswith(f"{comp_type}_")
    #                                      and not getattr(comp_dict[k], 'base_reparable', True)]
    #                 else:
    #                     # For leaks, look for components where reparable=yes
    #                     matching_keys = [k for k in comp_dict
    #                                      if k.startswith(f"{comp_type}_")
    #                                      and getattr(comp_dict[k], 'base_reparable', True)]
    #
    #                 if not matching_keys:
    #                     logger.error(
    #                         f"[assign_components_to_equipment] ❌ No keys starting with '{comp_type}_' found in comp_dict")
    #                     logger.error(
    #                         f"[assign_components_to_equipment] 🔍 Available comp_dict keys: {list(comp_dict.keys())}")
    #                     raise KeyError(
    #                         f"[assign_components_to_equipment] ❌ No components found in comp_dict for type '{comp_type}'")
    #
    #                 # Step 2: Shuffle to ensure fair random selection
    #                 random.shuffle(matching_keys)
    #
    #                 # Step 3: Loop through the requested number using component reuse
    #                 for i in range(comp_count):
    #                     if not matching_keys:
    #                         logger.warning(
    #                             f"[assign_components_to_equipment] ⚠️ No '{comp_type}' components available")
    #                         break
    #
    #                     # Cycle through available templates instead of depleting them
    #                     selected_key = matching_keys[i % len(matching_keys)]
    #
    #                     # [assign_components_to_equipment] Fix comp_name and comp_key structure
    #                     equipment_name = eq_name.replace(' ', '_')
    #                     comp_name = comp_type  # Clean emitter type name (e.g., "general_fugitive")
    #                     comp_key = f"{equipment_name}_{comp_name}_{comp_index}"  # Use actual comp_index
    #
    #                     # # Debugging only!
    #                     # # ADD THIS DEBUG LINE RIGHT AFTER:
    #                     # if "large_emitter" in comp_type:
    #                     #     logger.critical(
    #                     #         f"🔍 COMPONENT CREATION DEBUG: Created comp_key={comp_key}, comp_type={comp_type}")
    #                     # # Debugging only!
    #
    #                     component_obj = copy.deepcopy(comp_dict[selected_key])
    #
    #                     # # Debugging log!
    #                     # # ADD THIS DEBUG BLOCK RIGHT HERE:
    #                     # if "large_emitter" in comp_type:
    #                     #     logger.critical(f"🔍 DEEPCOPY DEBUG for {comp_key}:")
    #                     #     logger.critical(
    #                     #         f"  BEFORE deepcopy - vent_sizes: {getattr(comp_dict[selected_key], 'vent_sizes', 'MISSING')}")
    #                     #     logger.critical(
    #                     #         f"  AFTER deepcopy - vent_sizes: {getattr(component_obj, 'vent_sizes', 'MISSING')}")
    #                     #     logger.critical(
    #                     #         f"  AFTER deepcopy - vent_period: {getattr(component_obj, 'vent_period', 'MISSING')}")
    #                     # # Debugging log!
    #
    #                     component_obj.comp_index = comp_index
    #                     component_obj.site_index = site.site_index
    #                     component_obj.equipment_name = equipment_name
    #                     component_obj.comp_key = comp_key
    #
    #                     logger.debug(
    #                         f"[assign_components_to_equipment] Created component: comp_name='{comp_name}', comp_key='{comp_key}', comp_index={comp_index}")
    #
    #                     # final_comp_dict[comp_key] = {  # Use comp_key instead of comp_name
    #                     #     "parameters": component_obj,
    #                     #     "position": (x, y, z),
    #                     #     "height": z,
    #                     #     "comp_indexes": [comp_index],
    #                     #     "equipment_name": equipment_name,
    #                     #     "type": component_obj.type
    #                     # }
    #
    #                     # final_comp_dict[comp_key] = {
    #                     #     "parameters": component_obj,
    #                     #     "position": (x, y, z),
    #                     #     "height": z,
    #                     #     "comp_indexes": [comp_index],
    #                     #     "equipment_name": equipment_name,
    #                     #     "type": component_obj.type,
    #                     #     "is_vent": (
    #                     #             hasattr(component_obj, "vent_sizes")
    #                     #             and any(v > 0 for v in getattr(component_obj, "vent_sizes", []))
    #                     #     )
    #                     # }
    #
    #                     # # Decide vent/leak based on reparable flag in the Components sheet
    #                     # is_reparable = str(getattr(component_obj, "reparable", "yes")).lower() == "yes"
    #                     #
    #                     # final_comp_dict[comp_key] = {
    #                     #     "parameters": component_obj,
    #                     #     "position": (x, y, z),
    #                     #     "height": z,
    #                     #     "comp_indexes": [comp_index],
    #                     #     "equipment_name": equipment_name,
    #                     #     "type": component_obj.type,
    #                     #     "is_vent": not is_reparable
    #                     # }
    #
    #                     is_vent_flag = (
    #                             hasattr(component_obj, "vent_sizes")
    #                             and getattr(component_obj, "vent_sizes", None) not in [None, [], 0]
    #                     )
    #
    #                     final_comp_dict[comp_key] = {
    #                         "parameters": component_obj,
    #                         "position": (x, y, z),
    #                         "height": z,
    #                         "comp_indexes": [comp_index],
    #                         "equipment_name": equipment_name,
    #                         "type": component_obj.type,
    #                         "is_vent": is_vent_flag,
    #                         "emitter_mode": emitter_mode
    #                     }
    #
    #                     comp_index += 1
    #                     logger.critical(
    #                         f"[assign_components_to_equipment] comp_key={comp_key}, comp_type={comp_type}, is_vent={is_vent_flag}, vent_sizes={getattr(component_obj, 'vent_sizes', 'MISSING')}"
    #                     )
    #
    #     site.comp_dict = final_comp_dict
    #     site.emissions_df = pd.DataFrame()
    #
    #     for comp_key, comp_data in final_comp_dict.items():
    #         component = comp_data["parameters"]
    #
    #         # # Debugging only!
    #         # # ADD THIS DEBUG LINE:
    #         # if "large_emitter" in comp_key:
    #         #     logger.critical(f"🔍 EMISSION MAKER DEBUG: Processing {comp_key}")
    #         # # Debugging only!
    #
    #         # Pass the full comp_key - create_emission() needs to find it in site.comp_dict
    #         emissions = component.custom_emission_maker(comp_name=comp_key, site=site, time=self.time)
    #
    #         # # Debugging purposes only!
    #         # # ADD THIS DEBUG LINE RIGHT BEFORE IT:
    #         # if "large_emitter" in comp_name:
    #         #     logger.critical(
    #         #         f"🔍 EMISSION MAKER DEBUG: {comp_name} uses emission maker: {component.custom_emission_maker}")
    #         # # Debugging purposes only!
    #
    #         # Added 07/27/2025 AT 11:41 PM
    #         # For large emitters, also call create_emission for vent creation
    #         if "large_emitter" in comp_key:
    #             logger.critical(f"🔍 CALLING create_emission for {comp_key}")
    #             from EmissionSimModules.emission_class_functions import create_emission
    #             vent_emissions = create_emission(comp_name=comp_key, site=site, time=self.time)
    #
    #             # Convert to DataFrame if needed and combine
    #             if vent_emissions and len(vent_emissions) > 0:
    #                 vent_df = pd.DataFrame(vent_emissions)
    #                 if isinstance(emissions, pd.DataFrame) and not emissions.empty:
    #                     emissions = pd.concat([emissions, vent_df], ignore_index=True)
    #                 else:
    #                     emissions = vent_df
    #                 logger.critical(f"🔍 COMBINED emissions: {len(emissions)} total")
    #         # Added 07/27/2025 AT 11:41 PM
    #
    #         if emissions is None or (isinstance(emissions, list) and len(emissions) == 0):
    #             logger.warning(f"[assign_components_to_equipment] ⚠️ {comp_name}: No emissions generated")
    #             continue
    #
    #         if not isinstance(emissions, pd.DataFrame):
    #             try:
    #                 emissions = pd.DataFrame(emissions)
    #             except Exception as e:
    #                 logger.error(
    #                     f"[assign_components_to_equipment] ❌ Failed to convert emissions to DataFrame for {comp_name}: {e}")
    #                 continue
    #
    #         if emissions.empty:
    #             logger.info(f"[assign_components_to_equipment] ℹ️ Skipping empty emissions from {comp_name}")
    #             continue
    #
    #         if "comp_key" not in emissions.columns or emissions["comp_key"].isnull().any():
    #             logger.error(f"[assign_components_to_equipment] ❌ Invalid comp_key in emissions for {comp_name}")
    #             raise ValueError(
    #                 f"[assign_components_to_equipment] ❌ Null or missing comp_key in emissions from {comp_name}")
    #
    #         if "emission_uuid" not in emissions.columns:
    #             emissions["emission_uuid"] = [str(uuid.uuid4()) for _ in range(len(emissions))]
    #
    #         if "repair_cost" not in emissions.columns:
    #             emissions["repair_cost"] = np.nan  # or use a default value if needed
    #
    #         site.emissions_df = pd.concat([site.emissions_df, emissions], ignore_index=True)
    #         logger.info(f"[assign_components_to_equipment] ✅ {comp_name}: {len(emissions)} emissions added")
    #
    #     logger.info(f"[assign_components_to_equipment] ✅ Total components added: {len(final_comp_dict)}")
    #
    #     if not site.emissions_df.empty:
    #
    #         late = site.emissions_df[site.emissions_df["end_time"] > 100]
    #         logger.debug(f"[assign_components_to_equipment] Emissions > 100 min: {len(late)}")
    #         logger.debug(
    #             f"[assign_components_to_equipment] Sample late ends: {late['end_time'].sort_values().tail().tolist()}")
    #
    #     self._site_level_emissions.append(site.emissions_df)
    #
    #     return final_comp_dict

    def load_emissions_data(self, emissions_file_path):
        """
        Load emissions data from a dedicated Excel file.

        Args:
            emissions_file_path (str): Path to emissions Excel file

        Returns:
            dict: Dictionary mapping component types to emission parameters
        """
        # Load the emissions Excel file
        emissions_df = pd.read_excel(emissions_file_path)

        # Create a dictionary to store emissions data by component type
        emissions_data = {}

        # Process each row in the emissions data
        for index, row in emissions_df.iterrows():
            comp_type = row['Component_type']  # Assuming there's a column for component type

            # Store all emission-related parameters
            emissions_data[comp_type] = {
                'emission_per_comp': row.get('emission_per_component', 0),
                'emission_prod_rate': row.get('emission_production_rate', 0),
                'episodic_sizes': self._parse_emission_value(row.get('episodic_emission_sizes', 0)),
                'episodic_per_day': row.get('episodic_emission_per_day', 0),
                'episodic_duration': row.get('episodic_emission_duration', 0),
                'vent_sizes': self._parse_emission_value(row.get('vent_sizes', 0)),
                'vent_period': row.get('vent_period', np.inf),
                'vent_duration': row.get('vent_duration', 0)
            }

        return emissions_data

    def _parse_emission_value(self, value):
        """Parse emission value which might be a single number or comma-separated list."""
        if isinstance(value, str) and ',' in value:
            # Parse comma-separated list
            return [float(x.strip()) for x in value.split(',')]
        elif isinstance(value, (int, float)) and not np.isnan(value):
            # Single numeric value
            return [float(value)]
        else:
            # Default
            return [0.0]

    def _get_emission_category(self, comp_type):
        """Determine emission category based on component type."""
        if "tank" in comp_type.lower():
            return "tank"
        elif "large_emitter" in comp_type.lower():
            return "large_emitter"
        else:
            return "general"

    def _load_custom_emission_data(self, emissions_file):
        """
        Load custom emission distribution data from Excel, CSV, JSON, or Pickle.

        Args:
            emissions_file (str): Path to the emission distribution file

        Returns:
            dict: Dictionary with emission distributions by category
        """
        import pandas as pd
        import json
        import pickle
        import os

        if not emissions_file:
            raise ValueError("[_load_custom_emission_data] No emissions file path provided.")

        emission_data = {
            'general': [],
            'tank': [],
            'large_emitter': []
        }

        def normalize_column_mapping(df):
            mapping = {
                'general': None,
                'tank': None,
                'large_emitter': None
            }
            for col in df.columns:
                col_lower = col.lower()
                if 'general' in col_lower:
                    mapping['general'] = col
                elif 'tank' in col_lower:
                    mapping['tank'] = col
                elif 'large' in col_lower or 'super' in col_lower:
                    mapping['large_emitter'] = col
            return mapping

        if emissions_file.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(emissions_file)

        elif emissions_file.endswith('.csv'):
            df = pd.read_csv(emissions_file)

        elif emissions_file.endswith('.json'):
            with open(emissions_file, 'r') as f:
                json_data = json.load(f)
            for category in emission_data.keys():
                if category in json_data:
                    emission_data[category] = json_data[category]
            logger.info(
                f"[_load_custom_emission_data] ✅ Loaded emission data from JSON with keys: {list(json_data.keys())}")
            return emission_data

        elif emissions_file.endswith('.pkl'):
            with open(emissions_file, 'rb') as f:
                data = pickle.load(f)
            if isinstance(data, dict):
                for category in emission_data:
                    if category in data:
                        emission_data[category] = data[category]
                logger.info(
                    f"[_load_custom_emission_data] ✅ Loaded emission data from Pickle dict with keys: {list(data.keys())}")
                return emission_data
            elif isinstance(data, pd.DataFrame):
                df = data
            else:
                raise TypeError(f"[_load_custom_emission_data] Unsupported pickle content type: {type(data)}")

        else:
            raise ValueError(f"[_load_custom_emission_data] Unsupported file format: {emissions_file}")

        # If we reached here, we have a DataFrame (from Excel, CSV, or pkl)
        column_mapping = normalize_column_mapping(df)
        for category, col in column_mapping.items():
            if col and col in df.columns:
                emission_data[category] = df[col].dropna().tolist()

        logger.info(
            f"[_load_custom_emission_data] ✅ Loaded emission data from {os.path.basename(emissions_file)} with {len(df)} rows")
        return emission_data

    def _get_custom_distribution(self, emission_data, comp_type, emission_category):
        """
        Get emission distribution from custom data based on component type.

        Args:
            emission_data (dict): Dictionary with emission data
            comp_type (str): Component type
            emission_category (str): Emission category

        Returns:
            list: Emission distribution values
        """
        # First try exact component name match
        if comp_type in emission_data:
            return emission_data[comp_type]

        # Then try category match
        if emission_category in emission_data and emission_data[emission_category]:
            return emission_data[emission_category]

        # Return empty list if no match found
        return []

    def _get_emission_params(self, comp_type):
        """
        Get emission parameters for a component type.

        Args:
            comp_type (str): Component type

        Returns:
            dict: Emission parameters
        """
        params = {
            'emission_per_comp': self._get_numeric_param(comp_type, 'emission_per_component', 0),
            'emission_production_rate': self._get_numeric_param(comp_type, 'emission_production_rate', 0),
            'episodic_emission_sizes': self._parse_emission_sizes(comp_type),
            'episodic_emission_per_day': self._get_numeric_param(comp_type, 'episodic_emission_per_day', 0),
            'episodic_emission_duration': self._get_numeric_param(comp_type, 'episodic_emission_duration', 0),
            'vent_sizes': self._parse_vent_sizes(comp_type),
            'vent_period': self._get_numeric_param(comp_type, 'vent_period', np.inf),
            'vent_starts': self._parse_vent_starts(comp_type),
            'vent_duration': self._get_numeric_param(comp_type, 'vent_duration', 0)
        }

        # Apply overrides for large emitters if specified
        if 'large_emitter' in comp_type.lower():
            if self.emitter_frequency is not False:
                params['episodic_emission_per_day'] = self.emitter_frequency
            if self.emitter_duration is not False:
                params['episodic_emission_duration'] = self.emitter_duration

        return params

    def equipment_maker(self, component_dict=None):
        """
        Create equipment dictionary with component assignments.

        Args:
            component_dict (dict): Optional existing component dictionary

        Returns:
            dict: Dictionary of equipment if returnequips is True
        """
        # Generate components if needed
        if len(self.components) == 0:
            if component_dict is not None:
                self.components = component_dict
            else:
                self.component_maker()

        logger.info("[equipment_maker] Creating equipment dictionary")

        # Get equipment types used in simulation
        site_types_used = self.gfield_params.site_type.unique()
        equipment_types_used = self.site_params.loc[
            self.site_params.Site_type.isin(site_types_used),
            'Equipment_type'
        ].unique()

        # Initialize equipment dictionary
        self.equipment = {equip: {} for equip in equipment_types_used}

        # Populate equipment dictionary with components
        for equip_type in equipment_types_used:
            # Get components for this equipment type
            equip_components = self.equip_params.loc[
                self.equip_params.Equipment_Type == equip_type,
                'Component_type'
            ].values

            # Add each component to equipment
            for comp_type in equip_components:
                # Skip invalid components
                if comp_type not in self.components or self.components[comp_type] is None:
                    logger.warning(f"[equipment_maker] Component {comp_type} not found or invalid")
                    continue

                # Create equipment-component name
                name = f"{equip_type}__{comp_type}"

                # Get component count
                comp_count = self.equip_params.loc[
                    (self.equip_params.Equipment_Type == equip_type) &
                    (self.equip_params.Component_type == comp_type),
                    'Component_Count'
                ].values[0]

                # Add to equipment dictionary
                self.equipment[equip_type][name] = {
                    'number': comp_count,
                    'parameters': copy.deepcopy(self.components[comp_type])
                }

                logger.debug(f"[equipment_maker] Added {comp_count} {comp_type} to {equip_type}")

        logger.info(f"[equipment_maker] Created equipment dictionary with {len(self.equipment)} equipment types")

        if self.returnequips:
            return self.equipment

    # Helper methods for parsing emission parameters
    def _get_numeric_param(self, comp_type, param_name, default=None):
        """Get numeric parameter with fallback to default if NaN."""
        value = self.comp_params.loc[self.comp_params.Component_type == comp_type, param_name].values[0]
        if pd.isna(value):
            return default
        return value


    def _parse_vent_sizes(self, comp_type):
        """Parse vent sizes for a component."""
        sizes = self.comp_params.loc[self.comp_params.Component_type == comp_type, 'vent_sizes'].values[0]

        if isinstance(sizes, str):
            if sizes == 'None':
                return [0]
            # Parse comma-separated list
            if ',' in sizes:
                cleaned = sizes.strip('[]() ')
                return [float(x.strip()) for x in cleaned.split(',')]
            # Single value as string
            return [float(sizes)]
        elif pd.isna(sizes):
            return [0]

        # Single numeric value
        return [float(sizes)]

    def _parse_vent_starts(self, comp_type):
        """Parse vent start times for a component."""
        starts = self.comp_params.loc[self.comp_params.Component_type == comp_type, 'vent_starts'].values[0]

        if isinstance(starts, str):
            if starts == 'None':
                return np.array([])
            # Parse comma-separated list
            if ',' in starts:
                cleaned = starts.strip('[]() ')
                return np.array([float(x.strip()) for x in cleaned.split(',')])
            # Single value as string
            return np.array([float(starts)])
        elif pd.isna(starts):
            return np.array([])

        # Single numeric value
        return np.array([float(starts)])

    def _is_reparable(self, comp_type):
        """Check if component is reparable based on config."""
        rep_cat = self.comp_params.loc[self.comp_params.Component_type == comp_type, 'reparable'].values[0]
        return rep_cat == 'yes'

    def _get_repair_cost_file(self, comp_type):
        """Get repair cost file path or None."""
        rep_cost = self.comp_params.loc[self.comp_params.Component_type == comp_type, 'Repair_costs'].values[0]

        if isinstance(rep_cost, str) and rep_cost != 'None' and self.feast_data_path:
            # Look for repair cost file in DataObjectInstances directory
            data_objects_dir = os.path.join(self.feast_data_path, "DataObjectInstances")
            if os.path.exists(data_objects_dir):
                matching_files = [f for f in os.listdir(data_objects_dir) if rep_cost in f]
                if matching_files:
                    return os.path.join(data_objects_dir, matching_files[0])

        return None


class LDARProgramInitializer:
    """
    Class to create LDAR (Leak Detection and Repair) programs for simulations.

    This class initializes LDAR programs based on configuration parameters and
    technology specifications from Excel sheets and JSON files.
    """
    def __init__(self, techs_file, json_techs_files, t_obj, g_obj,
                 programs_selection=None, time_steps_per_day=None,
                 total_time_steps=None, sitedict=None, emissions=None, mc_num=None):
        """
        Initialize the LDAR program initializer.

        Args:
            techs_file (str): Path to Excel file with LDAR technology parameters
            json_techs_files (list): List of paths to JSON files with technology descriptions
            t_obj (Time): Time object for simulation
            g_obj (GasField): Gas field object with emissions and sites
            programs_selection (list): List of program names to initialize
            time_steps_per_day (int): Number of time steps per day
            total_time_steps (int): Total number of time steps in simulation
            sitedict (dict): Dictionary of sites
            emissions (object): Emissions object
        """

        # ── INSERT #1: immediately after entering __init__, before any logic ──
        logger.info(f"[DEBUG][LDARProgramInitializer.__init__] passed-in g_obj id = {id(g_obj)}")
        # ── END INSERT #1 ─────────────────────────────────────────────────────

        print(f"[DEBUG] Received programs_selection: {programs_selection}")
        self.mc_num = mc_num

        # Load LDAR program and technology parameters from Excel
        self.tech_params = pd.read_excel(techs_file, sheet_name="LDAR_Techs")
        self.prog_params = pd.read_excel(techs_file, sheet_name="LDAR_Programs")

        # Store initialization parameters
        self.techs_file = techs_file
        self.json_techs_files = json_techs_files
        self.t_obj = t_obj
        self.g_obj = g_obj
        self.programs_selection = programs_selection
        self.time_steps_per_day = time_steps_per_day
        self.total_time_steps = total_time_steps
        self.emissions = emissions

        # ── INSERT #2: right after binding g_obj, before any possible reload ──
        # here we print self.g_obj (same as g_obj) to confirm nothing’s been swapped
        logger.info(f"[DEBUG][LDARProgramInitializer.__init__] self.g_obj id = {id(self.g_obj)}")
        # ── END INSERT #2 ─────────────────────────────────────────────────────

        # Initialize site dictionary
        if sitedict is None:
            self.sitedict = getattr(g_obj, 'sites', {})
            if not self.sitedict:
                self.sitedict = getattr(g_obj, 'sitedict', {})
        else:
            self.sitedict = sitedict

        # Validate sitedict
        if not self.sitedict:
            logger.error("[LDARProgramInitializer] sitedict is empty")
            raise ValueError("sitedict is empty after initialization")

        # Initialize dictionaries for LDAR programs and technologies
        self.ldar_tech_dict = {}
        self.ldar_prog_dict = {}

        # Set JSON files directory and load tech files
        if isinstance(json_techs_files, list) and json_techs_files:
            self.json_files_dir = os.path.dirname(json_techs_files[0])
            self.json_techs_file = json_techs_files
        else:
            # Try to find techs directory
            module_dir = os.path.dirname(os.path.abspath(__file__))
            self.json_files_dir = os.path.join(os.path.dirname(module_dir), 'Development', 'ldar_techs')
            self.json_techs_file = []

            if os.path.exists(self.json_files_dir):
                self.json_techs_file = [
                    os.path.join(self.json_files_dir, f)
                    for f in os.listdir(self.json_files_dir)
                    if f.endswith('.json')
                ]

        logger.info(f"[LDARProgramInitializer] Loaded {len(self.json_techs_file)} JSON tech files")

    def ldar_progs(self, time_steps_per_day=None, total_time_steps=None, mc_num=None):
        """
        Method to create and configure LDAR program dictionary based on specified configurations.

        Args:
            time_steps_per_day (int, optional): Number of time steps per day
            total_time_steps (int, optional): Total number of time steps in the simulation
            mc_num (int, optional): Monte Carlo iteration index

        Returns:
            dict: Dictionary of LDARProgram instances keyed by program name
        """
        self.mc_num = mc_num
        if time_steps_per_day is not None:
            self.time_steps_per_day = time_steps_per_day
        if total_time_steps is not None:
            self.total_time_steps = total_time_steps

        # Determine which programs to build
        if self.programs_selection is not None:
            program_names = [self.programs_selection] if isinstance(self.programs_selection,
                                                                    str) else self.programs_selection
        else:
            program_names = self.prog_params.program_name.values

        # Only call ldar_techs() if any non-null program is requested
        if all("null" in pname.lower() for pname in program_names):
            logger.info("[ldar_progs] All programs are null — skipping ldar_techs()")
        else:
            self.ldar_techs()

        # Re-fetch program names (in case ldar_techs modified anything)
        if self.programs_selection is not None:
            program_names = [self.programs_selection] if isinstance(self.programs_selection,
                                                                    str) else self.programs_selection
        else:
            program_names = self.prog_params.program_name.values

        self.ldar_prog_dict = {}

        for pname in program_names:
            prog = self.prog_params.loc[self.prog_params.program_name == pname]
            if prog.empty:
                continue

            prog_clean = prog.dropna(axis=1)

            # Build the tech_dict for this program
            if "null" in pname.lower():
                tech_dict = {}
            else:
                tech_names = prog_clean.loc[:, prog_clean.columns.str.contains('tier')].values[0]
                tech_dict = {}
                for tech_name in tech_names:
                    if tech_name not in self.ldar_tech_dict:
                        logger.warning(f"[ldar_progs] Technology '{tech_name}' not found in ldar_tech_dict. Skipping.")
                        continue
                    tech_dict[tech_name] = self.ldar_tech_dict[tech_name]

                    # # Added 08/01/2025
                    # # ✅ EXPLICIT: Add detection_tech to tech_dict if not already included
                    # if hasattr(self.ldar_tech_dict[tech_name], "__class__") and "sensor" in self.ldar_tech_dict[
                    #     tech_name].__class__.__name__.lower():
                    #     # Reassign the detection tech using its original key
                    #     detection_tech = self.ldar_tech_dict[tech_name]
                    #     tech_dict[tech_name] = detection_tech  # this already exists — fine to overwrite
                    #     logger.info(f"[ldar_progs] ✅ Confirmed detection tech '{tech_name}' registered")
                    #
                    #     # Store a reference for debug export loop (NOT as a separate 'detection' key)
                    #     self.ldar_prog_dict[pname].detection_tech = detection_tech
                    # # Added 08/01/2025

            logger.warning(f"[ldar_progs] Creating program '{pname}' with techs: {list(tech_dict.keys())}")

            # Debugging here!
            # 🔍 LOG before creating LDARProgram
            logger.critical(f"[LDAR_INIT] Creating program '{pname}'")
            logger.critical(f"[LDAR_INIT] g_obj id = {id(self.g_obj)}")
            logger.critical(f"[LDAR_INIT] g_obj.emissions id = {id(self.g_obj.emissions)}")
            logger.critical(f"[LDAR_INIT] g_obj.emissions.emissions_df id = {id(self.g_obj.emissions.emissions)}")
            # Debugging here!

            gas_field_copy = copy.deepcopy(self.g_obj)

            # ✅ Log what we're about to use
            logger.critical(f"[LDAR_INIT][FIXED] Creating program '{pname}'")
            logger.critical(f"[LDAR_INIT][FIXED] deepcopy g_obj id = {id(gas_field_copy)}")
            logger.critical(f"[LDAR_INIT][FIXED] deepcopy emissions id = {id(gas_field_copy.emissions)}")
            logger.critical(f"[LDAR_INIT][FIXED] deepcopy emissions_df id = {id(gas_field_copy.emissions.emissions)}")

            # # Instantiate the LDARProgram
            # self.ldar_prog_dict[pname] = LDARProgram(
            #     # gas_field=self.g_obj,
            #     gas_field=gas_field_copy,
            #     tech_dict=tech_dict,
            #     mc_num=self.mc_num,
            #     time_obj=self.t_obj,
            #     # emissions=self.g_obj.emissions,
            #     emissions=gas_field_copy.emissions,
            #     program_name=pname
            # )

            # Instantiate the correct LDARProgram class
            if "null" in pname.lower():
                self.ldar_prog_dict[pname] = NullProgram(
                    gas_field=gas_field_copy,
                    tech_dict=tech_dict,
                    emissions=gas_field_copy.emissions,
                    program_name=pname,
                    mc_num=self.mc_num
                )
            else:
                self.ldar_prog_dict[pname] = LDARProgram(
                    gas_field=gas_field_copy,
                    tech_dict=tech_dict,
                    mc_num=self.mc_num,
                    time_obj=self.t_obj,
                    emissions=gas_field_copy.emissions,
                    program_name=pname
                )

            # Skip repair setup for null programs
            if "null" in pname.lower():
                logger.info(f"[ldar_progs] Skipping repair object creation for Null program: {pname}")
                continue

            # === Repair dispatch logic ===
            repair_dict = {}
            for tech_name in tech_dict:
                # — Baby step: look up dispatch_name from your LDAR_Techs sheet, not from monitor.parameters
                dispatch_row = self.tech_params.loc[self.tech_params["name"] == tech_name]
                if dispatch_row.empty:
                    raise ValueError(f"[ldar_progs] No tech_params entry found for tech '{tech_name}'")
                dispatch_name = dispatch_row["dispatch_name"].values[0]
                if pd.isnull(dispatch_name):
                    raise ValueError(f"[ldar_progs] 'dispatch_name' missing for tech '{tech_name}' in tech_params")
                logger.info(f"[ldar_progs] Dispatch for tech '{tech_name}' resolved to '{dispatch_name}'")

                # Now find that dispatch tech’s repair_delay
                repair_row = self.tech_params.loc[self.tech_params["name"] == dispatch_name]
                if repair_row.empty:
                    raise ValueError(f"[ldar_progs] No matching repair tech found for dispatch '{dispatch_name}'")
                repair_delay_val = repair_row["repair_delay"].values[0]
                if pd.isnull(repair_delay_val):
                    raise ValueError(f"[ldar_progs] 'repair_delay' missing for dispatch '{dispatch_name}'")

                # # Instantiate the Repair object
                # repair_obj = Repair(
                #     repair_delay=repair_delay_val,
                #     sitedict=self.sitedict,
                #     time_obj=self.t_obj,
                #     emissions=self.g_obj.emissions
                # )
                # Use the one already attached to the tech's dispatch object:
                dispatch_obj = tech_dict[tech_name].dispatch_object

                # Confirm it's valid
                if not hasattr(dispatch_obj, 'apply_scheduled_repairs'):
                    raise ValueError(f"[ldar_progs] Dispatch object for '{tech_name}' lacks repair capabilities")

                # Use that as your repair object
                repair_obj = dispatch_obj
                repair_dict[tech_name] = repair_obj
                # Attach it to the LDARProgram
                self.ldar_prog_dict[pname].repair = repair_dict

            logger.warning(f"[ldar_progs] Assigned repair keys for program '{pname}': {list(repair_dict.keys())}")

        return self.ldar_prog_dict

    def common_tech_params(self, tech_name, tech_type):
        """
        Simplified common parameter extractor for continuous monitors (site_monitor only).
        Loads from JSON, assigns time object and dispatch object.
        """

        import json

        # Locate the corresponding JSON file for the tech_type
        tech_json = [f for f in self.json_techs_file if tech_type in f]
        if not tech_json:
            logging.warning(f"No JSON configuration found for technology '{tech_type}'")
            return None

        with open(tech_json[0], 'r') as f:
            tech_params = json.load(f)

            # Debugging purposes only
            print(f"[DEBUG_JSON_LOAD] Loaded JSON file: {tech_json[0]}")
            print(f"[DEBUG_SENSOR_COUNT] sensor_count = {tech_params.get('sensor_count')}")
            print(f"[DEBUG_SENSOR_POSITIONS] sensor_positions count = {len(tech_params.get('sensor_positions', []))}")
            # Debugging purposes only

        # Set basic time object
        tech_params['time'] = self.t_obj

        # Assign dispatch object (repair program)
        dispatch_name = self.tech_params.loc[self.tech_params.name == tech_name, 'dispatch_name'].values[0]
        if dispatch_name in self.ldar_tech_dict:
            tech_params['dispatch_object'] = self.ldar_tech_dict[dispatch_name]
        else:
            tech_params['dispatch_object'] = None  # or raise error

        # Handle optional wind direction envelope if present
        if 'op_envelope' not in tech_params:
            tech_params['op_envelope'] = None

        return tech_params

    def repair_type(self, params, sitedict=None):
        """
        Constructs a Repair object based on LDAR_Techs parameters.

        Supports optional advanced repair logic:
        - rep_emiss_thresh: percentile (e.g., 75 = repair top 25% flux emissions)
        - rep_thresh_delay: delay in hours for high-flux repairs
        - If both are defined, flux-based repair logic is activated
        """

        # === Validate required base column ===
        if "repair_delay" not in params.columns:
            raise KeyError("[repair_type] Missing required column 'repair_delay' in LDAR_Techs sheet.")

        repair_delay = float(params["repair_delay"].values[0])
        repair_args = {"repair_delay": repair_delay}

        repair_args["time_obj"] = self.t_obj

        # === Optional: pass in full site dictionary for access during repair ===
        if sitedict is not None:
            repair_args["sitedict"] = sitedict

        # === Optional: pass in emissions object from GasField ===
        if hasattr(self, "g_obj") and hasattr(self.g_obj, "emissions"):
            repair_args["emissions"] = self.g_obj.emissions

        # === Handle advanced flux threshold repair configuration ===
        use_flux_thresh = False

        if "rep_emiss_thresh" in params.columns and "rep_thresh_delay" in params.columns:
            rep_emiss_thresh_val = params["rep_emiss_thresh"].values[0]
            rep_thresh_delay_val = params["rep_thresh_delay"].values[0]

            if pd.notna(rep_emiss_thresh_val) and pd.notna(rep_thresh_delay_val):
                rep_emiss_thresh = float(rep_emiss_thresh_val)
                rep_thresh_delay = float(rep_thresh_delay_val)

                if hasattr(self.g_obj, "emissions") and hasattr(self.g_obj.emissions, "emissions"):
                    all_flux = self.g_obj.emissions.emissions["flux"]
                    flux_threshold = np.percentile(all_flux, rep_emiss_thresh)

                    repair_args["flux_threshold"] = flux_threshold
                    repair_args["flux_threshold_delay"] = rep_thresh_delay
                    use_flux_thresh = True
                else:
                    raise AttributeError("[repair_type] Cannot compute flux threshold — emissions data missing.")

        if use_flux_thresh:
            logger.info(
                f"[repair_type] Flux-based repair active: "
                f"threshold={flux_threshold:.3f} g/s (percentile={rep_emiss_thresh}%), "
                f"delay={rep_thresh_delay:.2f} hr"
            )
        else:
            logger.info("[repair_type] Using standard repair delay only (no flux threshold logic)")

        return Repair(**repair_args)

    def sitemonitor_type(self, name, tech_type, num_sensors, mc_num=None):
        """
        Instantiate and return a site monitor (PointSensor, PathSensor, Imaging).
        All JSON config lives under one `parameters` dict, matching the monitor __init__ signature.
        """

        # 1) Pick the right class
        monitor_mapping = {
            "point_sensor": PointSensor,
            "path_sensor": PathLengthSensor,
            "imaging_sensor": ImagingSensor,
        }
        base_type = next((k for k in monitor_mapping if tech_type.startswith(k)), None)
        if base_type is None:
            raise ValueError(f"[sitemonitor_type] Unknown tech_type '{tech_type}'")
        MonitorClass = monitor_mapping[base_type]
        logger.info(f"[sitemonitor_type] Creating '{name}' as {MonitorClass.__name__} (type={tech_type})")

        # 2) Find dispatch object
        row = self.tech_params.loc[self.tech_params.name == name]
        if row.empty:
            raise ValueError(f"[sitemonitor_type] No tech_params for '{name}'")
        dispatch_name = row["dispatch_name"].values[0]
        if dispatch_name not in self.ldar_tech_dict:
            raise ValueError(f"[sitemonitor_type] Dispatch '{dispatch_name}' not found")
        dispatch_obj = self.ldar_tech_dict[dispatch_name]

        # 3) Pull JSON config dict for this monitor
        parameters = self.initialize_site_monitor(
            monitor_type=tech_type,
            num_sensors=num_sensors,
            total_time_steps=self.total_time_steps,
            gas_field=self.g_obj,
            time_obj=self.t_obj,
            debug=True,
        )
        logger.debug(f"[sitemonitor_type] Loaded parameters keys: {list(parameters.keys())}")

        # 🚨 COMPREHENSIVE DEBUGGING 🚨
        print("\n--- COMPREHENSIVE sitemonitor_type DEBUG ---")
        print(f"Monitor Class: {MonitorClass.__name__}")
        print("Constructor Arguments:")
        print(f"time: {self.t_obj}")
        print(f"parameters keys: {list(parameters.keys())}")
        print(f"parameters detection_threshold_ppb: {parameters.get('detection_threshold_ppb')}")
        print(f"gas_field: {self.g_obj}")
        print(f"sitedict keys: {list(self.sitedict.keys())}")
        print(f"dispatch_object: {dispatch_obj}")
        print(f"mc_num: {mc_num}")
        print(f"program_name: {name}")
        print("--- END COMPREHENSIVE sitemonitor_type DEBUG ---\n")

        # 4) Build constructor kwargs matching PointSensor.__init__(…, parameters, gas_field, sitedict, dispatch_object,
        # mc_num, program_name)
        ctor_kwargs = {
            "time": self.t_obj,
            "parameters": parameters,
            "gas_field": self.g_obj,
            "sitedict": self.sitedict,
            "dispatch_object": dispatch_obj,
            "mc_num": mc_num,
            "program_name": name,
            "tech_params": self.tech_params
        }

        # # Add these lines EXACTLY HERE, right before creating the ctor_kwargs
        # logger.critical(f"[DEBUG] Tech type: {tech_type}")
        # logger.critical(f"[DEBUG] Parameters keys: {list(parameters.keys())}")
        # logger.critical(f"[DEBUG] Detection threshold: {parameters.get('detection_threshold_ppb')}")

        # ✅ Add missing required argument
        ctor_kwargs["tech_params"] = self.tech_params

        logger.info(f"[sitemonitor_type] Instantiating {MonitorClass.__name__} for '{name}' with dispatch='{dispatch_name}'")

        # Debugging only!
        # Optional: print out the arguments
        print("DEBUG: About to create sensor with these constructor arguments:")
        for key, value in sorted(ctor_kwargs.items()):
            try:
                print(f"{key}: {type(value)} = {repr(value)}")
            except Exception as e:
                print(f"{key}: {type(value)} - Could not repr: {e}")
        # Debugging only!

        # 5) Return the new monitor
        return MonitorClass(**ctor_kwargs)

    def initialize_site_monitor(self, monitor_type, num_sensors, total_time_steps, gas_field, time_obj, debug=False):
        """
        Initialize a site monitor using JSON configuration only.
        Handles point sensors, imaging sensors, and concentration path length sensors.
        """
        if debug:
            logging.debug(f"[initialize_site_monitor] Starting for monitor_type='{monitor_type}'")

        # Locate the matching JSON file
        expected_file = f"{monitor_type}.json"
        json_paths = [p for p in self.json_techs_file if os.path.basename(p) == expected_file]
        if not json_paths:
            raise FileNotFoundError(f"[initialize_site_monitor] Cannot find {expected_file} in: {self.json_techs_file}")

        json_path = json_paths[0]
        with open(json_path, 'r') as f:
            param_dict = json.load(f)

        if debug:
            logging.debug(f"[initialize_site_monitor] Loaded JSON from {json_path}: {json.dumps(param_dict, indent=2)}")

        # === Detect sensor type based on monitor_type and parameters ===
        if "path_sensor" in monitor_type:
            sensor_type = "path"
        elif "camera_orientations" in param_dict or "image_resolution" in param_dict:
            sensor_type = "imaging"
        else:
            sensor_type = "point"

        logging.info(
            f"[initialize_site_monitor] Detected sensor_type='{sensor_type}' for monitor_type='{monitor_type}'")

        # === PATH LENGTH SENSOR INITIALIZATION ===
        if sensor_type == "path":
            # Validate path sensor specific parameters
            required_path_params = [
                "spectrometer_count",
                "beam_count",
                "beam_directions_deg",
                "beam_length_strategy",
                "detection_threshold_ppb"
            ]

            for param in required_path_params:
                if param not in param_dict:
                    raise ValueError(f"[initialize_site_monitor] Path sensors require '{param}'")

            # Path sensors don't need sensor_positions or sensor_count validation
            # They use beam geometry instead

            # Update param_dict with path sensor specific fields
            param_dict.update({
                'sensor_type': sensor_type,
                'total_sites': gas_field.n_sites,
                'total_time_steps': total_time_steps,
                'gas_field': gas_field,
                'time': time_obj
            })

            logging.info(f"[initialize_site_monitor] ✅ Path sensor initialized with {param_dict['beam_count']} beams")
            return param_dict

        # === POINT SENSOR INITIALIZATION (Original Logic) ===
        else:
            # Validate required fields for point sensors
            if 'sensor_positions' not in param_dict or not param_dict['sensor_positions']:
                raise ValueError("[initialize_site_monitor] Point/Imaging sensors require 'sensor_positions'")

            if 'sensor_count' not in param_dict:
                raise ValueError("[initialize_site_monitor] Point/Imaging sensors require 'sensor_count'")

            if int(param_dict['sensor_count']) != num_sensors:
                raise ValueError(
                    f"[initialize_site_monitor] Mismatch between 'sensor_count' in JSON ({param_dict['sensor_count']}) "
                    f"and provided argument ({num_sensors})"
                )

            # Parse sensor positions
            sensor_positions = []
            for pos in param_dict['sensor_positions']:
                if isinstance(pos, (list, tuple)):
                    x, y = float(pos[0]), float(pos[1])
                    z = float(pos[2]) if len(pos) > 2 else 0.0
                else:
                    raise TypeError(f"[initialize_site_monitor] Unsupported sensor position format: {pos}")
                sensor_positions.append((x, y, z))

            # Get detection threshold based on sensor type
            if sensor_type == "point":
                if "sensor_detection_threshold_ppb" not in param_dict:
                    raise ValueError("[initialize_site_monitor] Point sensors require 'sensor_detection_threshold_ppb'")
                detection_threshold = param_dict["sensor_detection_threshold_ppb"]
            elif sensor_type == "imaging":
                if "sensor_detection_threshold_ppb_m" not in param_dict:
                    raise ValueError(
                        "[initialize_site_monitor] Imaging sensors require 'sensor_detection_threshold_ppb_m'")
                detection_threshold = param_dict["sensor_detection_threshold_ppb_m"]

            # Create Sensor objects for point/imaging sensors
            sensor_objects = [
                Sensor(
                    name=f"Sensor_{i + 1}",
                    x_coord=x,
                    y_coord=y,
                    z_coord=z,
                    sensor_type=sensor_type,
                    detection_threshold_ppb=detection_threshold
                )
                for i, (x, y, z) in enumerate(sensor_positions)
            ]

            # Update param_dict with point sensor fields
            param_dict.update({
                'sensor_count': num_sensors,
                'sensor_locations': sensor_objects,
                'total_sites': gas_field.n_sites,
                'total_time_steps': total_time_steps,
                'gas_field': gas_field,
                'time': time_obj,
                'sensor_type': sensor_type
            })

            return param_dict

    # Commented 08/05/2025 AT 7:27PM
    # def initialize_site_monitor(self, monitor_type, num_sensors, total_time_steps, gas_field, time_obj, debug=False):
    #     """
    #     Initialize a site monitor using JSON configuration only.
    #     Handles point sensors, imaging sensors, and concentration path length sensors.
    #     """
    #     if debug:
    #         logging.debug(f"[initialize_site_monitor] Starting for monitor_type='{monitor_type}'")
    #
    #     # Locate the matching JSON file
    #     expected_file = f"{monitor_type}.json"
    #     json_paths = [p for p in self.json_techs_file if os.path.basename(p) == expected_file]
    #     if not json_paths:
    #         raise FileNotFoundError(f"[initialize_site_monitor] Cannot find {expected_file} in: {self.json_techs_file}")
    #
    #     json_path = json_paths[0]
    #     with open(json_path, 'r') as f:
    #         param_dict = json.load(f)
    #
    #     if debug:
    #         logging.debug(f"[initialize_site_monitor] Loaded JSON from {json_path}: {json.dumps(param_dict, indent=2)}")
    #
    #     # === Detect sensor type based on unique parameters ===
    #     if "camera_orientations" in param_dict or "image_resolution" in param_dict:
    #         sensor_type = "imaging"
    #     elif "beam_length_m" in param_dict or "beam_directions_deg" in param_dict:
    #     # elif "path_length" in param_dict or "beam_height" in param_dict:
    #         sensor_type = "path"
    #     else:
    #         sensor_type = "point"
    #
    #     # === Validate required fields ===
    #     if 'sensor_positions' not in param_dict or not param_dict['sensor_positions']:
    #         raise ValueError("[initialize_site_monitor] 'sensor_positions' is required and cannot be empty")
    #
    #     if 'sensor_count' not in param_dict:
    #         raise ValueError("[initialize_site_monitor] 'sensor_count' must be specified in JSON")
    #
    #     if int(param_dict['sensor_count']) != num_sensors:
    #         raise ValueError(
    #             f"[initialize_site_monitor] Mismatch between 'sensor_count' in JSON ({param_dict['sensor_count']}) "
    #             f"and provided argument ({num_sensors})"
    #         )
    #
    #     # === Parse sensor positions ===
    #     sensor_positions = []
    #     for pos in param_dict['sensor_positions']:
    #         if isinstance(pos, (list, tuple)):
    #             x, y = float(pos[0]), float(pos[1])
    #             z = float(pos[2]) if len(pos) > 2 else 0.0
    #         else:
    #             raise TypeError(f"[initialize_site_monitor] Unsupported sensor position format: {pos}")
    #         sensor_positions.append((x, y, z))
    #
    #     # === Get detection threshold based on sensor type ===
    #     if sensor_type == "point":
    #         if "sensor_detection_threshold_ppb" not in param_dict:
    #             raise ValueError("[initialize_site_monitor] Point sensors require 'sensor_detection_threshold_ppb'")
    #         detection_threshold = param_dict["sensor_detection_threshold_ppb"]
    #     elif sensor_type == "imaging":
    #         if "sensor_detection_threshold_ppb_m" not in param_dict:
    #             raise ValueError("[initialize_site_monitor] Imaging sensors require 'sensor_detection_threshold_ppb_m'")
    #         detection_threshold = param_dict["sensor_detection_threshold_ppb_m"]
    #
    #     elif sensor_type == "path":
    #         if "detection_threshold_ppb_m" not in param_dict:
    #         # if "detection_threshold_ppb" not in param_dict:
    #             raise ValueError("[initialize_site_monitor] Path sensors require 'detection_threshold_ppb_m'")
    #         detection_threshold = param_dict["detection_threshold_ppb_m"]
    #
    #     # elif sensor_type == "path":
    #     #     if "path_detection_threshold_ppb_m" not in param_dict:
    #     #         raise ValueError("[initialize_site_monitor] Path sensors require 'path_detection_threshold_ppb_m'")
    #     #     detection_threshold = param_dict["path_detection_threshold_ppb_m"]
    #
    #     # === Create Sensor objects ===
    #     sensor_objects = [
    #         Sensor(
    #             name=f"Sensor_{i + 1}",
    #             x_coord=x,
    #             y_coord=y,
    #             z_coord=z,
    #             sensor_type=sensor_type,
    #             detection_threshold_ppb=detection_threshold
    #         )
    #         for i, (x, y, z) in enumerate(sensor_positions)
    #     ]
    #
    #     # === Update param_dict with required fields ===
    #     param_dict.update({
    #         'sensor_count': num_sensors,
    #         'sensor_locations': sensor_objects,
    #         'total_sites': gas_field.n_sites,
    #         'total_time_steps': total_time_steps,
    #         'gas_field': gas_field,
    #         'time': time_obj,
    #         'sensor_type': sensor_type
    #     })
    #
    #     return param_dict

    # # This works perfectly for point sensors. I had to comment it out because it wasn't working for
    # # imaging sensors. This was commented 7/17/2025 AT 9:22 AM
    # def initialize_site_monitor(self, monitor_type, num_sensors, total_time_steps, gas_field, time_obj, debug=False):
    #     """
    #     Initialize a site monitor using JSON configuration only. All parameters must be in the JSON.
    #     """
    #     if debug:
    #         logging.debug(f"[initialize_site_monitor] Starting for monitor_type='{monitor_type}'")
    #
    #     # Locate the matching JSON file
    #     expected_file = f"{monitor_type}.json"
    #     json_paths = [p for p in self.json_techs_file if os.path.basename(p) == expected_file]
    #     if not json_paths:
    #         raise FileNotFoundError(f"[initialize_site_monitor] Cannot find {expected_file} in: {self.json_techs_file}")
    #
    #     json_path = json_paths[0]
    #     with open(json_path, 'r') as f:
    #         param_dict = json.load(f)
    #
    #     if debug:
    #         logging.debug(f"[initialize_site_monitor] Loaded JSON from {json_path}: {json.dumps(param_dict, indent=2)}")
    #
    #     # === Validate required fields ===
    #     if 'sensor_positions' not in param_dict or not param_dict['sensor_positions']:
    #         raise ValueError("[initialize_site_monitor] 'sensor_positions' is required and cannot be empty")
    #
    #     if 'sensor_count' not in param_dict:
    #         raise ValueError("[initialize_site_monitor] 'sensor_count' must be specified in JSON")
    #
    #     if int(param_dict['sensor_count']) != num_sensors:
    #         raise ValueError(
    #             f"[initialize_site_monitor] Mismatch between 'sensor_count' in JSON ({param_dict['sensor_count']}) "
    #             f"and provided argument ({num_sensors})"
    #         )
    #
    #     # === Parse and validate sensor positions ===
    #     sensor_positions = []
    #     for pos in param_dict['sensor_positions']:
    #         if isinstance(pos, (list, tuple)):
    #             x, y = float(pos[0]), float(pos[1])
    #             z = float(pos[2]) if len(pos) > 2 else 0.0
    #         elif isinstance(pos, str) and pos.startswith("(") and pos.endswith(")"):
    #             parts = [float(p.strip()) for p in pos[1:-1].split(",")]
    #             if len(parts) < 2:
    #                 raise ValueError(f"[initialize_site_monitor] Invalid sensor position string: {pos}")
    #             x, y = parts[0], parts[1]
    #             z = parts[2] if len(parts) > 2 else 0.0
    #         else:
    #             raise TypeError(f"[initialize_site_monitor] Unsupported sensor position format: {pos}")
    #         sensor_positions.append((x, y, z))
    #
    #     if len(sensor_positions) != num_sensors:
    #         raise ValueError("[initialize_site_monitor] The number of sensor_positions must match sensor_count")
    #
    #     # === Create Sensor objects ===
    #     sensor_objects = [
    #         Sensor(
    #             name=f"Sensor_{i + 1}",
    #             x_coord=x,
    #             y_coord=y,
    #             z_coord=z,
    #             sensor_type="point",
    #             detection_threshold_ppb=param_dict["sensor_detection_threshold_ppb"]
    #         )
    #         for i, (x, y, z) in enumerate(sensor_positions)
    #     ]
    #
    #     if debug:
    #         for s in sensor_objects:
    #             logging.debug(
    #                 f"[initialize_site_monitor] Sensor created: {s.name} at ({s.x_coord}, {s.y_coord}, {s.z_coord})"
    #             )
    #
    #     # === Update param_dict with required fields ===
    #     param_dict.update({
    #         'sensor_count': num_sensors,
    #         'sensor_locations': sensor_objects,
    #         'total_sites': gas_field.n_sites,
    #         'total_time_steps': total_time_steps,
    #         'gas_field': gas_field,
    #         'time': time_obj,
    #     })
    #
    #     if debug:
    #         logging.debug(f"[initialize_site_monitor] ✅ Final keys in param_dict: {list(param_dict.keys())}")
    #
    #     return param_dict

    def _initialize_technologies(self):
        if not hasattr(self, 'ldar_tech_dict') or not self.ldar_tech_dict:
            self.ldar_tech_dict = {}

            logging.info("Initializing LDAR technologies from configuration files")

            try:
                self.ldar_tech_dict = self.ldar_techs()  # ✅ FIXED
            except Exception as e:
                logging.error(f"Failed to initialize LDAR technologies: {str(e)}")

    def _get_technology(self, tech_name):
        """
        Get a technology instance by name with error handling.

        Parameters:
        -----------
        tech_name : str
            Name of the technology to retrieve

        Returns:
        --------
        object
            The technology instance

        Raises:
        -------
        KeyError
            If the technology is not found
        """
        if tech_name not in self.ldar_tech_dict:
            available_techs = list(self.ldar_tech_dict.keys())
            raise KeyError(
                f"Technology '{tech_name}' not found in ldar_tech_dict. "
                f"Available technologies: {available_techs}"
            )
        return self.ldar_tech_dict[tech_name]

    def _is_site_monitor(self, tech):
        """
        Check if a technology is a site monitor (continuous monitoring).

        Parameters:
        -----------
        tech : object
            Technology instance to check

        Returns:
        --------
        bool
            True if the technology is a site monitor, False otherwise
        """
        return (hasattr(tech, '__module__') and
                ('site_monitor' in tech.__module__ or
                 'point_sensor' in tech.__module__ or
                 'concentration_path' in tech.__module__))

    def _is_site_survey(self, tech):
        """
        Check if a technology is a site survey.

        Parameters:
        -----------
        tech : object
            Technology instance to check

        Returns:
        --------
        bool
            True if the technology is a site survey, False otherwise
        """
        return hasattr(tech, '__module__') and 'site_survey' in tech.__module__

    def _create_site_monitor_program(self, program_name, tech_names, mc_num=None):
        """
        Create an LDAR program for site monitoring (continuous monitoring).

        Parameters:
        -----------
        program_name : str
            Name of the program to create

        tech_names : list
            List of technology names for this program
        """
        # We need at least two technologies for a site monitor program
        if len(tech_names) < 2:
            raise ValueError(
                f"Site monitor program '{program_name}' requires at least two technologies: "
                f"a monitoring technology and a follow-up technology."
            )

        # Get the main monitoring technology
        first_tech_name = tech_names[0]
        first_tech = self._get_technology(first_tech_name)

        # Get the follow-up technology
        follow_up_name = tech_names[1]
        follow_up_tech = self._get_technology(follow_up_name)

        # Set the dispatch object for the monitoring technology
        first_tech.dispatch_object = follow_up_tech

        # Build the technology dictionary
        tech_dict = {
            first_tech_name: first_tech,
            follow_up_name: follow_up_tech
        }

        # Add any additional technologies
        for tech_name in tech_names[2:]:
            tech = self._get_technology(tech_name)
            tech_dict[tech_name] = tech

        # Create the LDAR program
        from DetectionModules.ldar_program import LDARProgram
        program = LDARProgram(
            gas_field=copy.deepcopy(self.g_obj),
            tech_dict=tech_dict,
            mc_num=mc_num
        )

        # Store the program
        self.ldar_prog_dict[program_name] = program
        logging.info(f"Created site monitor LDAR program '{program_name}' with {len(tech_dict)} technologies")
        print(f"[DEBUG] Added program '{program_name}' to ldar_prog_dict")

    def _create_site_survey_program(self, program_name, tech_names):
        """
        Create an LDAR program for site surveys.

        Parameters:
        -----------
        program_name : str
            Name of the program to create

        tech_names : list
            List of technology names for this program
        """
        # We need at least two technologies for a site survey program
        if len(tech_names) < 2:
            raise ValueError(
                f"Site survey program '{program_name}' requires at least two technologies: "
                f"a survey technology and a follow-up technology."
            )

        # Get the main survey technology
        first_tech_name = tech_names[0]
        first_tech = self._get_technology(first_tech_name)

        # Get the follow-up technology
        follow_up_name = tech_names[1]
        follow_up_tech = self._get_technology(follow_up_name)

        # Set the dispatch object for the survey technology
        first_tech.dispatch_object = follow_up_tech

        # Build the technology dictionary
        tech_dict = {
            first_tech_name: first_tech,
            follow_up_name: follow_up_tech
        }

        # Add any additional technologies
        for tech_name in tech_names[2:]:
            tech = self._get_technology(tech_name)
            tech_dict[tech_name] = tech

        # Create the LDAR program
        from DetectionModules.ldar_program import LDARProgram
        program = LDARProgram(
            gas_field=copy.deepcopy(self.g_obj),
            tech_dict=tech_dict
        )

        # Store the program
        self.ldar_prog_dict[program_name] = program
        logging.info(f"Created site survey LDAR program '{program_name}' with {len(tech_dict)} technologies")

    def _create_standard_program(self, program_name, tech_names):
        """
        Create a standard LDAR program with specified technologies.

        Parameters:
        -----------
        program_name : str
            Name of the program to create

        tech_names : list
            List of technology names for this program
        """
        # Build the technology dictionary
        tech_dict = {}
        for tech_name in tech_names:
            tech = self._get_technology(tech_name)
            tech_dict[tech_name] = tech

        # Create the LDAR program
        from DetectionModules.ldar_program import LDARProgram
        program = LDARProgram(
            gas_field=copy.deepcopy(self.g_obj),
            tech_dict=tech_dict
        )

        # Store the program
        self.ldar_prog_dict[program_name] = program
        logging.info(f"Created standard LDAR program '{program_name}' with {len(tech_dict)} technologies")

    def ldar_techs(self):
        """
        Builds a dictionary of LDAR technologies, including component, site-wide, and site monitor technologies.
        Uses 'name' for dictionary keys (from LDAR_Programs sheet), and 'type' to locate JSON configuration.
        """
        logger.warning("[ldar_techs] --- ENTERED FUNCTION ---")

        unique_techs = self.tech_params.drop_duplicates(subset="name", keep="first")

        # Classify technologies by survey class
        component_lvl_types = unique_techs[unique_techs.survey_class == "component"]["name"].tolist()
        site_lvl_types = unique_techs[unique_techs.survey_class == "site_wide"]["name"].tolist()
        site_monitor_types = unique_techs[unique_techs.survey_class == "site_monitor"]["name"].tolist()

        logger.warning(f"[ldar_techs] Component-level techs: {component_lvl_types}")
        logger.warning(f"[ldar_techs] Site-wide techs: {site_lvl_types}")
        logger.warning(f"[ldar_techs] Site-monitor techs: {site_monitor_types}")

        self.tech_params = self.tech_params[~self.tech_params.name.isna()]

        self.tech_params["survey_class"] = self.tech_params["survey_class"].str.strip()
        self.tech_params["type"] = self.tech_params["type"].str.strip()
        self.tech_params["name"] = self.tech_params["name"].str.strip()

        defined_techs = self.tech_params.name.unique()

        # Initialize repair technologies first
        for name in defined_techs:
            tech_type = self.tech_params.loc[self.tech_params.name == name, 'type'].values[0]
            if tech_type == "repair":
                logger.debug(f"[ldar_techs] Initializing repair tech: {name}")
                self.ldar_tech_dict[name] = self.repair_type(
                    self.tech_params.loc[self.tech_params.name == name],
                    sitedict=self.sitedict
                )

        for name in defined_techs:
            if name in self.ldar_tech_dict:
                continue

            if "null" in name.lower():
                logger.warning(f"[ldar_techs] Skipping unrecognized tech '{name}' because it's part of a Null program.")
                continue

            tech_type = self.tech_params.loc[self.tech_params.name == name, 'type'].values[0]

            # # Added 11/12/2025
            # # 🔹 Add this directly below (for our check)
            # with open("json_load_trace.txt", "a", encoding="utf-8") as tr:
            #     tr.write(f"[DEBUG_TECH_TYPE] name={name} | tech_type='{tech_type}'\n")
            # # Added 11/12/2025

            logger.debug(f"[ldar_techs] 🔍 Checking tech: name={name}, type={tech_type}")

            if name in component_lvl_types:
                self.ldar_tech_dict[name] = self.component_type(name, tech_type)

            elif name in site_lvl_types:
                self.ldar_tech_dict[name] = self.site_type(name, tech_type)


            ##################################

            elif name in site_monitor_types:
                # matching_files = [f for f in self.json_techs_file if os.path.basename(f).startswith(tech_type)]

                matching_files = []
                for f in self.json_techs_file:
                    base = os.path.splitext(os.path.basename(f))[0]  # filename without .json
                    if base == tech_type or tech_type in base:
                        matching_files.append(f)

                if not matching_files:
                    raise FileNotFoundError(f"[ldar_techs] No JSON file found for type '{tech_type}'")

                # Load JSON config first to determine the appropriate parameters
                matching_file = matching_files[0]
                with open(matching_file, 'r') as f:
                    json_config = json.load(f)
                    logger.critical(
                        f"[ldar_techs] 🔍 JSON loaded from {matching_file} → sensor_count = {json_config.get('sensor_count')}")

                    # # Added 11/12/2025
                    # # 🔹 TEMP DEBUG TRACE (writes even when multiprocessing hides logs)
                    # import os as _os  # ensure it doesn’t override the global 'os'
                    # try:
                    #
                    #     with open("json_load_trace.txt", "a", encoding="utf-8") as trace:
                    #         trace.write(
                    #             f"Loaded JSON: {os.path.basename(matching_file)} | "
                    #             f"Program={name} | "
                    #             f"Type={tech_type} | "
                    #             f"sensor_count={json_config.get('sensor_count')} | "
                    #             f"positions={len(json_config.get('sensor_positions', []))}\n"
                    #         )
                    # except Exception as e:
                    #     logger.error(f"[ldar_techs] ⚠️ Failed to write json_load_trace.txt: {e}")
                    # # Added 11/12/2025


                # Handle different site monitor types
                if 'path_sensor' in tech_type:
                    # Path length sensors: extract spectrometer count, not individual sensors
                    parts = tech_type.split('_')
                    if len(parts) < 4:
                        raise ValueError(
                            f"[ldar_techs] Invalid path sensor tech_type format: '{tech_type}' — expected format: path_sensor_X_Ybeam_...")

                    # For path sensors, the number represents spectrometers, not individual sensors
                    num_spectrometers = int(parts[2])  # Extract "1" from "path_sensor_1_4beam_..."

                    logger.critical(
                        f"[ldar_techs] 🚨 Path sensor tech_type='{tech_type}' → extracted num_spectrometers={num_spectrometers}")

                    # Use the sensor_count from JSON config instead of parsing from name
                    num_sensors = json_config.get('sensor_count', num_spectrometers)

                else:
                    # Point sensors: use original parsing logic
                    parts = tech_type.split('_')
                    if len(parts) < 4:
                        raise ValueError(f"[ldar_techs] Invalid tech_type format: '{tech_type}' — expected 4 parts")

                    num_sensors = int(parts[2])
                    logger.critical(
                        f"[ldar_techs] 🚨 Point sensor tech_type='{tech_type}' → extracted num_sensors={num_sensors}")

                logger.warning(f"[ldar_techs] Adding site monitor: {name} with type: {tech_type}")
                self.ldar_tech_dict[name] = self.sitemonitor_type(name, tech_type, num_sensors, mc_num=self.mc_num)

                # Try to assign dispatch object if dispatch_name is defined
                dispatch_row = self.tech_params[self.tech_params["name"] == name]
                if not dispatch_row.empty and "dispatch_name" in dispatch_row.columns:
                    dispatch_name = dispatch_row["dispatch_name"].values[0]
                    if isinstance(dispatch_name, str) and dispatch_name in self.ldar_tech_dict:
                        self.ldar_tech_dict[name].dispatch_object = self.ldar_tech_dict[dispatch_name]
                        logger.critical(
                            f"[ldar_techs] ✅ Attached dispatch_object '{dispatch_name}' to site-monitor tech '{name}'")
                    else:
                        logger.warning(
                            f"[ldar_techs] ⚠️ Dispatch name '{dispatch_name}' not found in tech_dict for '{name}'")

        #     elif name in site_monitor_types:
        #         matching_files = [f for f in self.json_techs_file if os.path.basename(f).startswith(tech_type)]
        #         if not matching_files:
        #             raise FileNotFoundError(f"[ldar_techs] No JSON file found for type '{tech_type}'")
        #
        #         parts = tech_type.split('_')
        #         if len(parts) < 4:
        #             raise ValueError(f"[ldar_techs] Invalid tech_type format: '{tech_type}' — expected 4 parts")
        #
        #         num_sensors = int(parts[2])
        #
        #         # Added
        #         matching_file = matching_files[0]
        #         with open(matching_file, 'r') as f:
        #             json_config = json.load(f)
        #             logger.critical(
        #                 f"[ldar_techs] 🔍 JSON loaded from {matching_file} → sensor_count = {json_config.get('sensor_count')}")
        #
        #         # Also log what you’re actually passing to sitemonitor_type:
        #         logger.critical(f"[ldar_techs] 🚨 From tech_type='{tech_type}' → extracted num_sensors={num_sensors}")
        #         # Added
        #
        #         logger.warning(f"[ldar_techs] Adding site monitor: {name} with type: {tech_type}")
        #         self.ldar_tech_dict[name] = self.sitemonitor_type(name, tech_type, num_sensors, mc_num=self.mc_num)
        #         # Added
        #         # Try to assign dispatch object if dispatch_name is defined
        #         dispatch_row = self.tech_params[self.tech_params["name"] == name]
        #         if not dispatch_row.empty and "dispatch_name" in dispatch_row.columns:
        #             dispatch_name = dispatch_row["dispatch_name"].values[0]
        #             if isinstance(dispatch_name, str) and dispatch_name in self.ldar_tech_dict:
        #                 self.ldar_tech_dict[name].dispatch_object = self.ldar_tech_dict[dispatch_name]
        #                 logger.critical(
        #                     f"[ldar_techs] ✅ Attached dispatch_object '{dispatch_name}' to site-monitor tech '{name}'")
        #             else:
        #                 logger.warning(
        #                     f"[ldar_techs] ⚠️ Dispatch name '{dispatch_name}' not found in tech_dict for '{name}'")
        #
        #         # Added
        #     else:
        #         raise ValueError(f"[ldar_techs] '{name}' is not a recognized LDAR technology category")
        #
        #
        # logger.warning(f"[ldar_techs] Final ldar_tech_dict keys: {list(self.ldar_tech_dict.keys())}")

    def _create_point_sensor(self, tech_name):

        """
        Create a point sensor detection technology using JSON configuration only.
        All required parameters must be explicitly specified in the JSON file.

        Parameters:
        -----------
        tech_name : str
            Name of the technology
        tech_config : Series
            Configuration row from Excel (not used in this version)
        """
        from DetectionModules.point_sensor import PointSensor
        logger.debug(f"[_create_point_sensor] Starting creation for tech: {tech_name}")

        # Load JSON configuration ONLY
        parameters = self._get_tech_json(tech_name).copy()

        logger.info(f"[_create_point_sensor] Loaded JSON for '{tech_name}': {json.dumps(parameters, indent=2)}")

        # === Validate all required fields ===
        required_fields = [
            "sensor_count",
            "sensor_detection_threshold_ppb",
            "sensor_positions"
        ]

        for field in required_fields:
            if field not in parameters:
                logger.error(f"[_create_point_sensor] ❌ Missing required field: {field} in JSON for {tech_name}")
                raise ValueError(f"[_create_point_sensor] Missing required field '{field}' in JSON for {tech_name}")
            else:
                logger.debug(f"[_create_point_sensor] ✅ Found field '{field}' = {parameters[field]}")

        logger.info(f"[_create_point_sensor] ✅ All required fields present in JSON for {tech_name}")

        # Additional integrity checks
        if not isinstance(parameters["sensor_count"], int) or parameters["sensor_count"] <= 0:
            raise ValueError(f"[_create_point_sensor] 'sensor_count' must be a positive integer for {tech_name}")

        if not isinstance(parameters["sensor_detection_threshold_ppb"], (int, float)):
            raise ValueError(f"[_create_point_sensor] 'sensor_detection_threshold_ppb' must be numeric for {tech_name}")

        if not isinstance(parameters["sensor_positions"], list) or len(parameters["sensor_positions"]) != parameters[
            "sensor_count"]:
            raise ValueError(
                f"[_create_point_sensor] 'sensor_positions' must be a list of length {parameters['sensor_count']} for {tech_name}"
            )

        logger.info(
            f"[_create_point_sensor] All required JSON parameters validated for '{tech_name}' — proceeding to create Repair object")

        # === Create repair object ===
        repair_obj = self.repair_type(pd.DataFrame([parameters]), sitedict=self.sitedict)
        parameters["dispatch_object"] = repair_obj

        logger.info(f"[_create_point_sensor] Instantiating PointSensor class for '{tech_name}'...")

        # Normalize program name once
        normalized_name = tech_name.strip().lower().replace(" ", "_")

        # === Create the PointSensor ===
        point_sensor = PointSensor(
            time=self.t_obj,
            parameters=parameters,
            gas_field=self.g_obj,
            sitedict=self.sitedict,
            mc_num=self.mc_num,
            # program_name=tech_name,
            program_name=normalized_name,
            tech_params=self.tech_params
        )

        logger.warning(f"[DEBUG-VERIFY] ✅ PointSensor '{tech_name}' initialized")

        if hasattr(point_sensor, "sensors"):
            for site, sensors in point_sensor.sensors.items():
                logger.warning(f"[DEBUG-VERIFY] Site: {site}, Number of sensors: {len(sensors)}")
                for sensor in sensors:
                    logger.warning(
                        f"[DEBUG-VERIFY] Sensor '{sensor.name}' at ({sensor.x_coord:.2f}, {sensor.y_coord:.2f}, {sensor.z_coord:.2f}), "
                        f"Threshold={sensor.detection_threshold_ppb:.2f}"
                    )
        else:
            logger.error(f"[DEBUG-VERIFY] No sensors found for {tech_name}")

        self.ldar_tech_dict[tech_name] = point_sensor
        logger.info(
            f"[_create_point_sensor] ✅ Created PointSensor '{tech_name}' with {parameters['sensor_count']} sensors")

        # === DEBUG: Log configuration and sensor placements ===
        threshold = parameters["sensor_detection_threshold_ppb"]
        pos_id = parameters.get("position_identifier", "N/A")

        logger.warning(
            f"[INIT] Created PointSensor tech '{tech_name}' with {parameters['sensor_count']} sensors — "
            f"threshold={threshold}, pos_id={pos_id}"
        )

        if hasattr(point_sensor, "sensors"):
            for site, sensors in point_sensor.sensors.items():
                for sensor in sensors:
                    logger.warning(
                        f"[INIT] Sensor '{sensor.name}' for site '{site}': "
                        f"pos=({sensor.x_coord:.2f}, {sensor.y_coord:.2f}, {sensor.z_coord:.2f}), "
                        f"threshold={threshold:.2e}"
                    )

    def _create_concentration_sensor(self, tech_name, tech_config):
        """
        Create a concentration path length sensor detection technology.

        Parameters:
        -----------
        tech_name : str
            Name of the technology

        tech_config : Series
            Configuration parameters for the technology
        """
        # Find JSON configuration file for this technology
        tech_json = self._get_tech_json(tech_name)

        # Extract parameters from Excel and JSON configurations
        parameters = self._extract_parameters(tech_config, tech_json)

        # Create concentration path length sensor with emission repair capability
        try:
            # Import required modules
            from DetectionModules.concentration_path_length_sensor import ConcentrationPathLength


            # Create repair object if needed
            repair_obj = Repair(
                self.g_obj,
                repair_delay=parameters.get('repair_delay', 0),
                repair_cost_file=parameters.get('repair_cost_file')
            )

            # Create sensor
            concentration_sensor = ConcentrationPathLength(
                sitedict=self.sitedict,
                gas_field=self.g_obj,
                time_obj=self.t_obj,
                dispatch_object=repair_obj,
                path_count=parameters.get('num_paths', 4),
                path_height=parameters.get('path_height', 2.0),
                detection_threshold=parameters.get('detection_threshold', 2.0),
                placement_strategy=parameters.get('placement_strategy', 'perimeter'),
                scan_interval=parameters.get('scan_interval', 1.0),
                parameters=parameters
            )

            # Store the technology
            self.ldar_tech_dict[tech_name] = concentration_sensor
            logging.info(f"Created concentration path sensor '{tech_name}' with {parameters.get('num_paths', 4)} paths")

        except ImportError as e:
            logging.error(f"Failed to import required modules for concentration sensor: {e}")
        except Exception as e:
            logging.error(f"Failed to create concentration sensor '{tech_name}': {e}")

    def _create_imaging_sensor(self, tech_name, tech_config):
        """
        Create an imaging sensor detection technology.

        Parameters:
        -----------
        tech_name : str
            Name of the technology

        tech_config : Series
            Configuration parameters for the technology
        """
        # Find JSON configuration file for this technology
        tech_json = self._get_tech_json(tech_name)

        # Extract parameters from Excel and JSON configurations
        parameters = self._extract_parameters(tech_config, tech_json)

        # Create imaging sensor with emission repair capability
        try:
            # Import required modules
            from DetectionModules.imaging_sensor import Imaging


            # Create repair object if needed
            repair_obj = Repair(
                self.g_obj,
                repair_delay=parameters.get('repair_delay', 0),
                repair_cost_file=parameters.get('repair_cost_file')
            )

            # Create sensor
            imaging_sensor = Imaging(
                sitedict=self.sitedict,
                gas_field=self.g_obj,
                time_obj=self.t_obj,
                dispatch_object=repair_obj,
                camera_count=parameters.get('num_cameras', 1),
                camera_height=parameters.get('camera_height', 3.0),
                detection_threshold=parameters.get('detection_threshold', 0.5),
                placement_strategy=parameters.get('placement_strategy', 'central'),
                scan_interval=parameters.get('scan_interval', 1.0),
                parameters=parameters
            )

            # Store the technology
            self.ldar_tech_dict[tech_name] = imaging_sensor
            logging.info(f"Created imaging sensor '{tech_name}' with {parameters.get('num_cameras', 1)} cameras")

        except ImportError as e:
            logging.error(f"Failed to import required modules for imaging sensor: {e}")
        except Exception as e:
            logging.error(f"Failed to create imaging sensor '{tech_name}': {e}")

    def _create_site_survey(self, tech_name, tech_config):
        """
        Create a site survey detection technology.

        Parameters:
        -----------
        tech_name : str
            Name of the technology

        tech_config : Series
            Configuration parameters for the technology
        """
        # Find JSON configuration file for this technology
        tech_json = self._get_tech_json(tech_name)

        # Extract parameters from Excel and JSON configurations
        parameters = self._extract_parameters(tech_config, tech_json)

        # Create site survey technology
        # Note: Implementation depends on your specific site_survey module
        logging.info(f"Created site survey technology '{tech_name}'")
        self.ldar_tech_dict[tech_name] = None  # Replace with actual implementation

    def _create_component_survey(self, tech_name, tech_config):
        """
        Create a component survey detection technology.

        Parameters:
        -----------
        tech_name : str
            Name of the technology

        tech_config : Series
            Configuration parameters for the technology
        """
        # Find JSON configuration file for this technology
        tech_json = self._get_tech_json(tech_name)

        # Extract parameters from Excel and JSON configurations
        parameters = self._extract_parameters(tech_config, tech_json)

        # Create component survey technology
        # Note: Implementation depends on your specific comp_survey module
        logging.info(f"Created component survey technology '{tech_name}'")
        self.ldar_tech_dict[tech_name] = None  # Replace with actual implementation

    def _get_tech_json(self, tech_name):
        """
        Retrieve JSON configuration for a specific technology by name.
        Requires that all JSON files are explicitly specified in self.json_techs_file.

        Parameters:
        -----------
        tech_name : str
            Name of the technology (must match a key in one of the JSON files)

        Returns:
        --------
        dict
            The configuration dictionary for the technology

        Raises:
        -------
        RuntimeError
            If no JSON file is specified or the tech_name is not found
        """
        print(f"[🧪 DEBUG] Entered _get_tech_json for {tech_name}")
        logging.error(f"[_get_tech_json] Searching for tech {tech_name}")

        if not hasattr(self, 'json_techs_file') or not self.json_techs_file:
            raise RuntimeError("[_get_tech_json] No JSON tech files specified in 'json_techs_file'")

        for json_file in self.json_techs_file:
            try:
                with open(json_file, 'r') as f:
                    tech_data = json.load(f)

                if tech_name in tech_data:
                    logging.info(f"[_get_tech_json] Found configuration for '{tech_name}' in '{json_file}'")
                    return tech_data[tech_name]

            except Exception as e:
                raise RuntimeError(f"[_get_tech_json] Failed to read JSON file '{json_file}': {e}")

        raise RuntimeError(f"[_get_tech_json] Configuration for technology '{tech_name}' not found in any JSON file")


    def _create_sensor_locations(self, parameters):
        """
        Create sensor locations based on parameters.

        Parameters:
        -----------
        parameters : dict
            Technology parameters

        Returns:
        --------
        list or None
            List of sensor locations if specified, None otherwise
        """
        # Check if sensor positions are specified
        if 'sensor_positions' not in parameters:
            return None

        from DetectionModules.site_monitor_utils import Sensor

        sensor_positions = parameters['sensor_positions']
        sensor_locations = []

        # Create sensor objects for each position
        for i, pos in enumerate(sensor_positions):
            try:
                # Handle different position formats
                if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                    x, y = pos[:2]
                    z = pos[2] if len(pos) > 2 else 0
                elif isinstance(pos, dict) and 'x' in pos and 'y' in pos:
                    x, y = pos['x'], pos['y']
                    z = pos.get('z', 0)
                else:
                    logging.warning(f"Invalid sensor position format: {pos}. Skipping.")
                    continue

                sensor = Sensor(
                    name=f"Sensor_{i + 1}",
                    x_coord=x,
                    y_coord=y,
                    z_coord=z,
                    sensor_type="point",
                    detection_threshold_ppb=parameters["sensor_detection_threshold_ppb"]
                )

                sensor_locations.append(sensor)
                logging.debug(f"Created sensor at position ({x}, {y}, {z})")
            except Exception as e:
                logging.warning(f"Error creating sensor at position {pos}: {e}")

        return sensor_locations if sensor_locations else None

