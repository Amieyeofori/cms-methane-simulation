# Portions adapted from FEAST (https://github.com/FEAST-SEDLab/FEAST_PtE), Copyright (c) 2017 Chandler Kemp, MIT License.
"""
This module stores component, gasfield and site classes to represent infrastructure in a simulation
"""
import logging
import numpy as np
import pandas as pd
import os
import pickle
import copy

# Configure logging
logger = logging.getLogger(__name__)

# Import emission functions
from EmissionSimModules import emission_class_functions as ecf
from EmissionSimModules.simulation_classes import Time
from EmissionSimModules.emission_class_functions import Emission, validate_distribution



class Component:
    """
    A class to store parameters defining a component (for example, name, leak production rate, leak size
    distribution, etc)
    """

    def __init__(self, name, base_reparable, emission_per_comp, emission_distribution,
                 custom_emission_maker, comp_index, emission_data_path,
                 episodic_emission_duration, episodic_emission_interval,
                 vent_sizes, vent_period, vent_starts, vent_duration,
                 repair_cost_path, dist_type):

    # def __init__(self, name, base_reparable, emission_per_comp, emission_distribution,
    #              custom_emission_maker, comp_index, emission_data_path,
    #              episodic_emission_duration,
    #              vent_sizes, vent_period, vent_starts, vent_duration,
    #              repair_cost_path, dist_type):
        """
        Initialize a Component object with explicit emission distribution and no fallbacks.
        """
        print(f"[Component.__init__] Initializing component '{name}'")

        self.name = name
        self.type = name  # used to match leak_sizes keys if needed elsewhere

        self.base_reparable = base_reparable
        self.emission_per_comp = emission_per_comp
        self.emission_distribution = emission_distribution  # <- loaded explicitly
        self.custom_emission_maker = custom_emission_maker
        self.comp_index = comp_index
        self.emission_data_path = emission_data_path
        self.dist_type = dist_type

        # self.episodic_emission_duration = episodic_emission_duration
        # self.episodic_emission_interval = episodic_emission_interval
        self.episodic_duration = episodic_emission_duration
        self.episodic_interval = episodic_emission_interval
        self.vent_sizes = vent_sizes
        self.vent_period = vent_period
        self.vent_starts = vent_starts
        self.vent_duration = vent_duration

        self.repair_cost_path = repair_cost_path

        print(f"[Component.__init__] '{name}':")
        print(f"  emission_per_comp: {emission_per_comp}")
        print(f"  emission_distribution sample: {emission_distribution[:5]}")

        if len(self.emission_distribution) == 0:
            raise ValueError(f"[Component.__init__] Distribution for '{name}' is empty!")

        self.null_repair_rate = 0  # Explicitly set to 0 — calculation can be done externally

        # You can later assign the generator externally if needed
        self.emission_size_maker = None
        self.emission_params = None
        self.emission_per_well = None

        print(f"[Component.__init__] ✅ Component '{name}' initialized successfully.")


# Commented 09/21/2025 AT 5:32 AM
# class Component:
#     """
#     A class to store parameters defining a component (for example, name, leak production rate, leak size
#     distribution, etc)
#     """
#
#     def __init__(self, name, base_reparable, emission_per_comp, emission_distribution,
#                  rate_of_episodic_events_per_component_per_day,
#                  custom_emission_maker, comp_index, emission_data_path,
#                  episodic_emission_per_day, episodic_emission_duration,
#                  vent_sizes, vent_period, vent_starts, vent_duration,
#                  repair_cost_path, dist_type):
#         """
#         Initialize a Component object with explicit emission distribution and no fallbacks.
#         """
#         print(f"[Component.__init__] Initializing component '{name}'")
#
#         self.name = name
#         self.type = name  # used to match leak_sizes keys if needed elsewhere
#
#         self.base_reparable = base_reparable
#         self.emission_per_comp = emission_per_comp
#         self.emission_distribution = emission_distribution  # <- loaded explicitly
#         self.custom_emission_maker = custom_emission_maker
#         self.comp_index = comp_index
#         self.emission_data_path = emission_data_path
#         self.dist_type = dist_type
#
#         self.episodic_emission_per_day = episodic_emission_per_day
#         self.episodic_emission_duration = episodic_emission_duration
#         self.vent_sizes = vent_sizes
#         self.vent_period = vent_period
#         self.vent_starts = vent_starts
#         self.vent_duration = vent_duration
#
#         self.repair_cost_path = repair_cost_path
#         self.rate_of_episodic_events_per_component_per_day = rate_of_episodic_events_per_component_per_day
#
#         print(f"[Component.__init__] '{name}':")
#         print(f"  emission_per_comp: {emission_per_comp}")
#         print(f"  emission_distribution sample: {emission_distribution[:5]}")
#
#         if len(self.emission_distribution) == 0:
#             raise ValueError(f"[Component.__init__] Distribution for '{name}' is empty!")
#
#         self.null_repair_rate = 0  # Explicitly set to 0 — calculation can be done externally
#
#         # You can later assign the generator externally if needed
#         self.emission_size_maker = None
#         self.emission_params = None
#         self.emission_per_well = None
#
#         print(f"[Component.__init__] ✅ Component '{name}' initialized successfully.")


class Site:
    """
    A class to store the number, type of components, and equipment associated with a site.
    """

    def __init__(self, name, comp_dict=None, equip_dict=None, site_width=None, site_height=None,
                 prod_dat=None, coordinate_range=None, gas_field=None, wind_speed=None, wind_direction=None, temperature=None):
        """
        Initialize a Site object with components and equipment.
        Args:
            name (str): Name of the site.
            comp_dict (dict): Dictionary of components.
            equip_dict (dict): Dictionary of equipment.
            site_width (float): Width of the site.
            site_height (float): Height of the site.
            prod_dat (str): Production data.
            coordinate_range (tuple): Range for coordinates.
            gas_field (object): Gas field object.
            wind_speed (float): Wind speed at the site.
            wind_direction (float): Wind direction at the site.
            temperature (float): Temperature at the site.
        """
        self.name = name
        self.comp_dict = comp_dict if comp_dict else {}
        self.equip_dict = equip_dict if equip_dict else {}
        self.site_width = site_width
        self.site_height = site_height
        self.prod_dat = prod_dat
        self.coordinate_range = coordinate_range
        self.gas_field = gas_field
        self.wind_speed = wind_speed  # New parameter
        self.wind_direction = wind_direction  # New parameter
        self.temperature = temperature  # New parameter

        self.site_met_data = {
            "wind_speed": np.array(wind_speed),
            "wind_direction": np.array(wind_direction),
            "temperature": np.array(temperature)
        }

        self.site_index = None

        # Calculate bounds if dimensions are provided
        if self.site_width is not None and self.site_height is not None:
            self.x_bounds = (0, self.site_width)
            self.y_bounds = (0, self.site_height)

        # Initialize component indexes
        comp_ind = 0
        for comp_name in self.comp_dict:
            self.comp_dict[comp_name]['comp_indexes'] = [comp_ind,
                                                         self.comp_dict[comp_name].get('number', 1) + comp_ind]
            comp_ind += self.comp_dict[comp_name].get('number', 1)
        self.max_comp_ind = comp_ind

        # Assign 3D position (x, y, z) to each component
        for comp_name, comp_data in self.comp_dict.items():
            if 'position' not in comp_data:
                x = np.random.uniform(*self.x_bounds) if hasattr(self, 'x_bounds') else 0.0
                y = np.random.uniform(*self.y_bounds) if hasattr(self, 'y_bounds') else 0.0
                z = comp_data.get('height', 1.5)  # Use assigned height or fallback
                comp_data['position'] = (x, y, z)

        logger.info(f"[Site.__init__] Created Site '{self.name}' with {len(self.comp_dict)} components")

    def get_emissions_df(self):
        """
        Return site-specific emissions by filtering the global emissions dataframe.
        Requires that:
        - self._gas_field has been set
        - self._site_index is available
        """
        if not hasattr(self, '_gas_field'):
            raise AttributeError(f"[Site.get_emissions_df] Site '{self.name}' missing _gas_field reference")

        if not hasattr(self._gas_field, 'emissions') or not hasattr(self._gas_field.emissions, 'emissions'):
            raise AttributeError(f"[Site.get_emissions_df] Gas field missing emissions attribute")

        if not hasattr(self, '_site_index'):
            raise AttributeError(f"[Site.get_emissions_df] Site '{self.name}' missing _site_index attribute")

        df = self._gas_field.emissions.emissions
        return df[df["site_index"] == self._site_index]


class GasField:
    """
    GasField accommodates all data that defines a gas field at the beginning of a simulation.
    """

    def __init__(self, time=None, sites=None, emissions=None, gas_field_type=None,
                 met_data_path=None, n_large_emitter=None, sitedict=None, met=None):
        """
        Initialize a GasField object with sites and meteorological data.
        """
        # This avoids reinitialization during dill.load()
        if hasattr(self, 'emissions') and isinstance(self.emissions, ecf.Emission):
            logger.info("[GasField.__init__] Skipping reinitialization during unpickling")
            return

        logger.info("[GasField.__init__] Initializing gas field")

        self.time = time
        self.sites = sites if sites else {}
        self.sitedict = sitedict if sitedict is not None else self.sites
        self.gas_field_type = gas_field_type
        self.n_large_emitter = n_large_emitter

        # 🔁 Accept met directly
        self.met = met if met is not None else {}

        # Initialize tracking structures
        self.n_comps, self.n_sites = 0, 0
        self.comp_dict = {}
        self.site_met_data = {}
        self.site_index_map = {}

        # Site setup
        if self.sites and isinstance(self.sites, dict) and len(self.sites) > 0:
            logger.info(f"[GasField.__init__] Processing {len(self.sites)} sites")
            self.set_indexes()
        else:
            logger.warning("[GasField.__init__] No sites defined or sites is empty")

        # ⚠️ Skip met_data_maker fallback — we’re going full manual here
        if met_data_path and os.path.isfile(met_data_path):
            logger.warning("[GasField.__init__] met_data_path provided but ignored in favor of direct met dict")
        elif not self.met:
            logger.warning("[GasField.__init__] ❌ No meteorological data (met) provided")
        else:
            logger.info("[GasField.__init__] ✅ Using directly provided met dictionary")

        # Handle emissions
        if emissions is not None:
            logger.info("[GasField.__init__] Using provided emissions")
            self.emissions = emissions
        elif time is not None:
            logger.info("[GasField.__init__] Initializing new emissions")
            try:
                init_emissions = self.initialize_emissions(time)
                emerging_emissions = self.emerging_emissions(time)

                combined = []
                if not init_emissions.emissions.empty:
                    combined.append(init_emissions.emissions)
                if not emerging_emissions.emissions.empty:
                    combined.append(emerging_emissions.emissions)

                if combined:
                    self.emissions = ecf.Emission()
                    self.emissions.emissions = pd.concat(combined, ignore_index=True)
                    self.emissions.emissions.index.name = 'emission_id'
                    logger.info(f"[GasField.__init__] Created {len(self.emissions.emissions)} total emissions")
                else:
                    logger.warning("[GasField.__init__] No emissions were created")
                    self.emissions = None
            except Exception as e:
                logger.error(f"[GasField.__init__] Error initializing emissions: {str(e)}")
                self.emissions = None
        else:
            logger.info("[GasField.__init__] Initializing empty emissions (no time object provided)")
            self.emissions = None

        logger.info(f"[GasField.__init__] Initialized GasField with {len(self.sites)} sites")

    # class GasField:
#     """
#     GasField accommodates all data that defines a gas field at the beginning of a simulation.
#     """
#
#     def __init__(self, time=None, sites=None, emissions=None, gas_field_type=None,
#                  met_data_path=None, n_large_emitter=None, sitedict=None, met=None):
#         """
#         Initialize a GasField object with sites and meteorological data.
#         """
#         # This avoids reinitialization during dill.load()
#         if hasattr(self, 'emissions') and isinstance(self.emissions, ecf.Emission):
#             logger.info("[GasField.__init__] Skipping reinitialization during unpickling")
#             return
#
#         logger.info("[GasField.__init__] Initializing gas field")
#
#         # Core attribute initialization
#         self.sites = sites if sites else {}
#         # self.sitedict = sitedict if sitedict else self.sites
#         self.sitedict = sitedict if sitedict is not None else self.sites
#
#         # self.met_data_path = met_data_path
#         self.met = met  # ✅ this is the weather_dict
#         self.gas_field_type = gas_field_type
#         self.n_large_emitter = n_large_emitter
#
#         # Initialize data structures
#         self.n_comps, self.n_sites = 0, 0
#         self.comp_dict = {}
#         self.met = {}
#         self.site_met_data = {}
#         self.site_index_map = {}
#
#         # Validate sites structure before processing
#         if self.sites and isinstance(self.sites, dict) and len(self.sites) > 0:
#             logger.info(f"[GasField.__init__] Processing {len(self.sites)} sites")
#             self.set_indexes()
#         else:
#             logger.warning("[GasField.__init__] No sites defined or sites is empty")
#
#         # Process meteorological data if path provided
#         # if self.met_data_path:
#         #     logger.info(f"[GasField.__init__] Loading meteorological data from {self.met_data_path}")
#         #     self.met_data_maker()
#         #     self.assign_site_meteorological_data()
#
#         if self.met_data_path and os.path.isfile(self.met_data_path):
#             logger.info(f"[GasField.__init__] Loading meteorological data from {self.met_data_path}")
#             self.met_data_maker()
#             self.assign_site_meteorological_data()
#         else:
#             logger.warning(f"[GasField.__init__] Skipping met_data_maker: File not found at {self.met_data_path}")
#
#         # Initialize or use provided emissions
#         if emissions is not None:
#             logger.info("[GasField.__init__] Using provided emissions")
#             self.emissions = emissions
#         elif time is not None:
#             logger.info("[GasField.__init__] Initializing new emissions")
#             try:
#                 init_emissions = self.initialize_emissions(time)
#                 emerging_emissions = self.emerging_emissions(time)
#
#                 # Combine emissions if any were created
#                 combined = []
#                 if not init_emissions.emissions.empty:
#                     combined.append(init_emissions.emissions)
#                 if not emerging_emissions.emissions.empty:
#                     combined.append(emerging_emissions.emissions)
#
#                 if combined:
#                     self.emissions = ecf.Emission()
#                     self.emissions.emissions = pd.concat(combined, ignore_index=True)
#                     self.emissions.emissions.index.name = 'emission_id'
#                     logger.info(f"[GasField.__init__] Created {len(self.emissions.emissions)} total emissions")
#                 else:
#                     logger.warning("[GasField.__init__] No emissions were created")
#                     self.emissions = None
#             except Exception as e:
#                 logger.error(f"[GasField.__init__] Error initializing emissions: {str(e)}")
#                 self.emissions = None
#         else:
#             logger.info("[GasField.__init__] Initializing empty emissions (no time object provided)")
#             self.emissions = None
#
#         logger.info(f"[GasField.__init__] Initialized GasField with {len(self.sites)} sites")

    def set_indexes(self):
        """
        Counts components for each site and assigns appropriate indexes.
        Handles both dictionary-wrapped sites and direct Site objects.
        """
        site_ind = 0
        comp_ind = 0
        self.n_sites = 0
        self.n_comps = 0

        for site_key, site_data in self.sites.items():
            # Handle both direct Site objects and dictionary-wrapped sites
            if isinstance(site_data, Site):
                # Direct Site object
                site_obj = site_data
                site_number = 1  # Assume one instance of this site
            else:
                # Dictionary with 'parameters' key (as in the cue)
                site_obj = site_data.get('parameters', None)
                if site_obj is None:
                    logger.warning(f"[GasField.set_indexes] Site {site_key} missing parameters, skipping")
                    continue
                site_number = site_data.get('number', 1)

            # Update site count
            self.n_sites += site_number

            # Set site index
            site_obj.site_index = site_ind

            # Optional: Set site_inds range like in the cue
            if hasattr(site_obj, 'site_inds'):
                site_obj.site_inds = [site_ind, site_ind + site_number]

            # Process production data if available (similar to the cue)
            if hasattr(site_obj, 'prod_dat') and site_obj.prod_dat is not None:
                site_obj.production = np.random.choice(site_obj.prod_dat, site_number)

            # Process components
            if hasattr(site_obj, 'comp_dict'):
                for comp_name, comp_data in site_obj.comp_dict.items():
                    # Get component parameters - handle both formats
                    if isinstance(comp_data, dict) and 'parameters' in comp_data:
                        comp_params = comp_data['parameters']
                        comp_number = comp_data.get('number', 1)
                    else:
                        comp_params = comp_data
                        comp_number = 1

                    # Update component count
                    self.n_comps += comp_number * site_number

                    # Store component in the gas field's component dictionary with site-specific prefix
                    if hasattr(self, 'comp_dict'):
                        # Create a unique name by prefixing with site key
                        unique_comp_name = f"{site_key}_{comp_name}"

                        if unique_comp_name in self.comp_dict:
                            logger.warning(f"[GasField.set_indexes] Component {unique_comp_name} already exists")
                        else:
                            self.comp_dict[unique_comp_name] = comp_params

                    # Set component index
                    if isinstance(comp_data, dict):
                        if 'comp_index' not in comp_data:
                            comp_data['comp_index'] = comp_ind
                        if 'parameters' in comp_data and isinstance(comp_data['parameters'], dict):
                            comp_data['parameters']['comp_index'] = comp_ind

                    comp_ind += 1

            # Increment site index
            site_ind += site_number

        # Set total site count
        self.n_sites = site_ind

        logger.info(f"[GasField.set_indexes] Set indexes for {self.n_sites} sites and {self.n_comps} components")

    def met_data_maker(self, start_hr=0):
        """
        Creates a dict to store met data derived from a Typical Meteorological Year file.
        """
        logger.info("[GasField.met_data_maker] Loading meteorological data")
        if not 0 <= start_hr < 8760:
            raise ValueError("start_hr must satisfy 0 <= start_hr < 8760")

        try:
            # Read meteorological data
            met_dat = pd.read_csv(self.met_data_path, header=1)

            # Process meteorological data
            sort_order = np.linspace(0, 8759, 8760, dtype=int)
            sort_order = np.mod(sort_order + start_hr, 8760)

            # Store data in the met dictionary
            self.met['wind speed'] = np.array(met_dat['wind speed (m/s)'][sort_order])
            self.met['wind direction'] = np.array(met_dat['wind direction (degrees clockwise from North)'][sort_order])
            self.met['temperature'] = np.array(met_dat['temperature (Celsius)'][sort_order])
            self.met['relative humidity'] = np.array(met_dat['relative humidity (%)'][sort_order])

            logger.info(f"[GasField.met_data_maker] Temperature sample (deg C): {self.met['temperature'][:5]}")

            logger.info("[GasField.met_data_maker] Successfully loaded meteorological data")
        except Exception as e:
            logger.error(f"[GasField.met_data_maker] Error loading meteorological data: {e}")

    def initialize_emissions(self, time):
        """
        Create emissions that exist at the beginning of the simulation

        :param time: A Time object
        :return: An Emission object containing initial emissions
        """
        initial_emissions = ecf.Emission()

        # Check if sites dictionary exists and has content
        if not hasattr(self, 'sites') or self.sites is None or len(self.sites) == 0:
            logger.warning("[initialize_emissions] No sites defined in gas field, returning empty emissions")
            return initial_emissions

        logging.info("[initialize_emissions] Creating initial emissions")

        # Debug: Print site structure
        logging.debug(f"[initialize_emissions] Sites structure: {list(self.sites.keys())}")

        # Generate new leaks for each component type in each site type
        for site_key, sitedict in self.sites.items():
            logging.debug(f"[initialize_emissions] Processing site {site_key}")

            # Verify the site dictionary structure
            if 'parameters' not in sitedict:
                logging.warning(f"[initialize_emissions] Site {site_key} missing 'parameters' key")
                continue

            if 'number' not in sitedict:
                logging.warning(f"[initialize_emissions] Site {site_key} missing 'number' key")
                continue

            site = sitedict['parameters']

            if not hasattr(site, 'comp_dict') or not site.comp_dict:
                logging.warning(f"[initialize_emissions] Site {site_key} has no components defined")
                continue

            for comp_name in site.comp_dict:
                if 'parameters' not in site.comp_dict[comp_name]:
                    logging.warning(f"[initialize_emissions] Component {comp_name} missing 'parameters' key")
                    continue

                if 'number' not in site.comp_dict[comp_name]:
                    logging.warning(f"[initialize_emissions] Component {comp_name} missing 'number' key")
                    continue

                compobj = site.comp_dict[comp_name]['parameters']
                n_comp = sitedict['number'] * site.comp_dict[comp_name]['number']

                logging.debug(
                    f"[initialize_emissions] Component {comp_name}: site count={sitedict['number']}, "
                    f"comp count={site.comp_dict[comp_name]['number']}, total={n_comp}"
                )

                if hasattr(compobj, 'emission_production_rate') and compobj.emission_production_rate > 0:
                    if hasattr(compobj, 'emission_per_comp') and compobj.emission_per_comp > 0:
                        n_leaks = np.random.binomial(n_comp, compobj.emission_per_comp)
                        logging.debug(
                            f"[initialize_emissions] Generating {n_leaks} leaks for {comp_name}"
                        )

                        if n_leaks > 0:
                            try:
                                self.emission_maker(n_leaks, initial_emissions, comp_name, n_comp, time, site)
                            except Exception as e:
                                logging.error(
                                    f"[initialize_emissions] Error creating emissions for {comp_name}: {str(e)}"
                                )

        # Set start time for all initial emissions to zero
        if len(initial_emissions.emissions) > 0:
            initial_emissions.emissions.loc[:, 'start_time'] = np.zeros(len(initial_emissions.emissions.flux))
            logging.info(f"[initialize_emissions] Created {len(initial_emissions.emissions)} initial emissions")
        else:
            logging.info("[initialize_emissions] No initial emissions created")

        return initial_emissions


    def emerging_emissions(self, time):
        """
        Defines emissions that emerge during a simulation
        """
        logger.info(f"[GasField.emerging_emissions] Creating emerging emissions for simulation length {time.end_time}")
        new_emissions = ecf.Emission()
        total_emissions = 0

        # Process each site
        for site_dict in self.sites.values():
            site = site_dict['parameters']

            # Process each component
            for compname, comp in site.comp_dict.items():
                n_comp = site_dict.get('number', 1) * comp.get('number', 1)

                # Calculate emission rates
                emission_rate = getattr(comp['parameters'], 'emission_production_rate', 0)
                episodic_rate = getattr(comp['parameters'], 'episodic_emission_per_day', 0)

                # Calculate emission counts using Poisson distribution
                n_leaks = np.random.poisson(n_comp * emission_rate * time.end_time)
                n_episodic = np.random.poisson(n_comp * episodic_rate * time.end_time)

                print(
                    f"[emerging_emissions]Component {compname}: n_comp={n_comp}, emission_rate={emission_rate}, time.end_time={time.end_time}")
                print(f"[emerging_emissions]Calculated: n_leaks={n_leaks}, n_episodic={n_episodic}")

                total_emissions += n_leaks + n_episodic

                # Generate emissions
                self.emission_maker(n_leaks, new_emissions, compname, n_comp, time, site, n_episodic=n_episodic)

        logger.info(f"[GasField.emerging_emissions] Generated {total_emissions} emerging emissions")
        return new_emissions


    @staticmethod
    def emission_maker(n_leaks, new_leaks, comp_name, n_comp, time, site, n_episodic=None):
        """
        Updates an Emission object with new values returned by emission_size_maker and assigns unique indexes to them

        :param n_leaks: number of new leaks to create
        :param new_leaks: a leak object to extend
        :param comp_name: name of a component object included in site.comp_dict
        :param n_comp: the number of components to model
        :param time: a time object
        :param site: a site object
        :param n_episodic: number of episodic emissions to create
        :param start_time: time at which the new emissions begin emitting
        :return: None
        """
        comp = site.comp_dict[comp_name]['parameters']

        # Add this debug statement
        print(f"[GasField.emission_maker] Calling emission_size_maker function for component: {comp_name}")
        print(
            f"[GasField.emission_maker] Function being called: {comp.emission_size_maker.__name__ if hasattr(comp.emission_size_maker, '__name__') else 'unknown'}")

        max_ind = np.max(new_leaks.emissions.index) if len(new_leaks.emissions.index) > 0 else 0
        if np.isnan(max_ind):
            max_ind = 0
        n_existing = len(new_leaks.emissions.index)

        # Create continuous leaks
        if n_leaks > 0:
            logger.debug(f"[emission_maker] Creating {n_leaks} continuous leaks for {comp_name}")
            start_time = np.random.uniform(0, time.end_time, n_leaks)

            # Call emission_size_maker with correct parameters (no reparable parameter)
            emissions_list = comp.emission_size_maker(n_leaks, comp_name, site, time)
            if emissions_list:
                new_leaks.extend_from_list(emissions_list)

        # Create episodic emissions
        if n_episodic is None:
            n_episodic = np.random.poisson(n_comp * comp.episodic_emission_per_day * time.delta_t)

        if n_episodic > 0:
            logger.debug(f"[emission_maker] Creating {n_episodic} episodic emissions for {comp_name}")
            start_time = np.random.uniform(0, time.end_time, n_episodic)

            # Call intermittent_emission_maker with appropriate parameters
            new_leaks.extend(comp.intermittent_emission_maker(
                n_episodic,
                comp.episodic_emission_sizes,
                comp.episodic_emission_duration,
                time, site, comp_name, comp.base_reparable, start_time
            ))

        # Create vented emissions
        n_vent = 0
        if hasattr(comp, 'vent_starts') and comp.vent_starts.size > 0:
            n_vent = np.random.poisson(comp.vent_duration / comp.vent_period * n_comp *
                                       min(1, time.delta_t / comp.vent_period))

        if n_vent > 0:
            logger.debug(f"[emission_maker] Creating {n_vent} vented emissions for {comp_name}")
            start_time = np.random.uniform(0, time.end_time, n_vent)

            new_leaks.extend(comp.intermittent_emission_maker(
                n_vent, comp.vent_sizes, comp.vent_duration,
                time, site, comp_name, comp.base_reparable, start_time
            ))

        # Update emission indices
        n_em = n_vent + n_leaks + n_episodic
        if n_em > 0:
            update_index = np.array(new_leaks.emissions.index)
            update_index[n_existing:] = np.linspace(max_ind + 1, max_ind + n_em, n_em, dtype=int)
            new_leaks.emissions.index = update_index

        return None

    def assign_site_meteorological_data(self):
        """
        Assigns site-specific meteorological data including wind speed, direction and stability class.
        """
        logger.info("[GasField.assign_site_meteorological_data] Assigning meteorological data to sites")

        self.site_met_data = {}

        ###################
        if not self.met or 'wind speed' not in self.met or 'wind direction' not in self.met:
            raise RuntimeError(
                "[GasField.assign_site_meteorological_data] ❌ Missing required meteorological data: "
                "'wind speed' and/or 'wind direction' not found in self.met. Aborting assignment."
            )

        # if not self.met or 'wind speed' not in self.met or 'wind direction' not in self.met:
        #     logger.warning(
        #         "[GasField.assign_site_meteorological_data] No meteorological data available. Using default values.")
        #
        #     for site_name in self.sitedict:
        #         self.site_met_data[site_name] = {
        #             'wind_speed': [3.0],
        #             'wind_direction': [0.0],
        #             'stability_class': ['D']
        #         }
        #
        #     return

        # Assign full meteorological time series to each site
        for site_name in self.sitedict:
            self.site_met_data[site_name] = {
                'wind_speed': self.met['wind speed'].tolist(),
                'wind_direction': self.met['wind direction'].tolist(),
                'stability_class': ['D'] * len(self.met['wind speed'])
            }
        logger.critical(
            f"[assign_site_meteorological_data] ✅ Assigned site_met_data keys: {list(self.site_met_data.keys())}")

        # ✅ Inject temperature if available
        if 'temperature' in self.met:
            for site_name in self.site_met_data:
                self.site_met_data[site_name]['temperature'] = self.met['temperature'].tolist()
            logger.info("[GasField.assign_site_meteorological_data] Injected temperature (in deg Celsius) into site_met_data")
        else:
            logger.error("[GasField.assign_site_meteorological_data] Temperature data missing from self.met")

    def assign_dynamic_wind_data_per_site(self, time_index):
        """
        [assign_dynamic_wind_data_per_site] Returns wind data for each site at the given timestep.
        Repeats (wraps around) wind data if simulation exceeds meteorological data length.
        """
        logger = logging.getLogger(__name__)
        logger.debug(f"[assign_dynamic_wind_data_per_site] Called at timestep {time_index}")

        # Check required met keys
        required_keys = ['wind speed', 'wind direction']
        for key in required_keys:
            if key not in self.met:
                raise RuntimeError(f"[assign_dynamic_wind_data_per_site] ❌ Missing key in self.met: '{key}'")

        wind_speed_series = self.met['wind speed']
        wind_direction_series = self.met['wind direction']
        temperature_series = self.met.get('temperature', None)

        # Wrap index to repeat wind pattern cyclically
        wrapped_index = time_index % len(wind_speed_series)

        dynamic_data = {}

        for site_name in self.sitedict:
            site_entry = {
                "wind_speed": [float(wind_speed_series[wrapped_index])],  # Keep as list
                "wind_direction": [float(wind_direction_series[wrapped_index])]  # Keep as list
            }

            if temperature_series is not None:
                site_entry["temperature"] = [float(temperature_series[wrapped_index])]

            dynamic_data[site_name] = site_entry

        return dynamic_data

    # # # Commented 06/26/2025 AT 11:28 AM. This worked for short simulation duration such as 6hours
    # def assign_dynamic_wind_data_per_site(self, time_index):
    #     """
    #     [assign_dynamic_wind_data_per_site] Returns wind data for each site at the given timestep.
    #     This enables site-specific wind_speed and wind_direction per timestep.
    #     """
    #     print("🛠️ [ENTRY] assign_dynamic_wind_data_per_site called")
    #
    #     logger.debug(f"[assign_dynamic_wind_data_per_site] 🔍 self.met keys = {list(self.met.keys())}")
    #     print(f"[🛠️ ENTRY DEBUG] assign_dynamic_wind_data_per_site() called at timestep {time_index}")
    #     logger.debug(f"[assign_dynamic_wind_data_per_site] 🔍 self.met keys = {list(self.met.keys())}")
    #     # 💥 Ensure met data is complete
    #     required_keys = ['wind speed', 'wind direction']
    #     for key in required_keys:
    #         if key not in self.met:
    #             raise RuntimeError(f"[assign_dynamic_wind_data_per_site] ❌ Missing key in self.met: '{key}'")
    #
    #     dynamic_data = {}
    #     print(f"[CHECK] self.sitedict type: {type(self.sitedict)}, value: {self.sitedict}")
    #     for site_name in self.sitedict:
    #         print(f"[DEBUG] Site name loop — sitedict keys: {list(self.sitedict.keys())}")
    #         print(f"[DEBUG] self.sitedict is None? {self.sitedict is None}")
    #
    #         wind_speed_series = self.met['wind speed']
    #         wind_direction_series = self.met['wind direction']
    #         temperature_series = self.met.get('temperature', None)
    #
    #         if time_index >= len(wind_speed_series) or time_index >= len(wind_direction_series):
    #             raise IndexError(
    #                 f"[assign_dynamic_wind_data_per_site] ❌ time_index {time_index} exceeds available met data length"
    #             )
    #
    #         site_entry = {
    #             "wind_speed": [float(wind_speed_series[time_index])],
    #             "wind_direction": [float(wind_direction_series[time_index])]
    #         }
    #
    #         if temperature_series is not None:
    #             if time_index >= len(temperature_series):
    #                 raise IndexError(
    #                     f"[assign_dynamic_wind_data_per_site] ❌ time_index {time_index} exceeds temperature data length"
    #                 )
    #             site_entry["temperature"] = [float(temperature_series[time_index])]
    #
    #         dynamic_data[site_name] = site_entry
    #
    #     # logger.debug(f"[assign_dynamic_wind_data_per_site] ✅ Returning dynamic_data keys: {list(dynamic_data.keys())}")
    #
    #     print(f"[🖨️ FINAL DEBUG] Returning dynamic_data keys: {list(dynamic_data.keys())}")
    #
    #     return dynamic_data


