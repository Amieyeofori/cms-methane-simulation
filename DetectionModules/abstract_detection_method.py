# Portions adapted from FEAST (https://github.com/FEAST-SEDLab/FEAST_PtE), Copyright (c) 2017 Chandler Kemp, MIT License.
#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
abstract_detection_method.py

This module defines the abstract base class for all detection methods in the continuous
monitoring system. It provides a standard interface that all detection methods must implement.
"""

import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class DetectionMethod(ABC):
    """
    Abstract base class for all detection methods.

    This class defines the interface that all detection methods must implement.
    Detection methods are responsible for simulating different technologies and
    approaches for detecting methane emissions.
    """

    def __init__(self, **kwargs):
        """
        Initialize the detection method with common parameters.

        Args:
            **kwargs: Keyword arguments specific to the detection method
        """

        # # Add debug print to see what's being passed
        # print("\n--- DetectionMethod Initialization Debug ---")
        # print("Kwargs received:")
        # for key, value in kwargs.items():
        #     print(f"{key}: {value}")
        # print("--- End of DetectionMethod Debug ---\n")

        # # Debugging only!
        # # Comprehensive debug print
        # print("\n--- COMPREHENSIVE DetectionMethod Initialization Debug ---")
        # print("ALL Kwargs received:")
        # for key, value in kwargs.items():
        #     try:
        #         print(f"{key}: {type(value)} = {repr(value)}")
        #     except Exception as e:
        #         print(f"{key}: Could not repr due to {e}")
        # print("--- END COMPREHENSIVE DetectionMethod Debug ---\n")
        #
        # # Explicit and comprehensive detection threshold extraction
        # try:
        #     # Try multiple ways to extract detection threshold
        #     if 'detection_threshold_ppb' in kwargs:
        #         detection_threshold_ppb = float(kwargs['detection_threshold_ppb'])
        #     elif kwargs.get('parameters') and 'detection_threshold_ppb' in kwargs['parameters']:
        #         detection_threshold_ppb = float(kwargs['parameters']['detection_threshold_ppb'])
        #     else:
        #         # Last resort: look for similar keys
        #         possible_threshold_keys = [
        #             k for k in kwargs.keys()
        #             if 'threshold' in k.lower() and 'ppb' in k.lower()
        #         ]
        #
        #         if possible_threshold_keys:
        #             detection_threshold_ppb = float(kwargs[possible_threshold_keys[0]])
        #         else:
        #             # Comprehensive error message
        #             print("ERROR: KWARGS KEYS ARE:")
        #             print(list(kwargs.keys()))
        #             raise ValueError(
        #                 "CRITICAL: Missing detection_threshold_ppb. "
        #                 "Searched in kwargs, parameters, and similar keys. "
        #                 "Please check initialization arguments."
        #             )
        #
        #     # Set the detection threshold
        #     self.detection_threshold_ppb = detection_threshold_ppb
        #     print(f"✅ Successfully set detection_threshold_ppb to {self.detection_threshold_ppb}")
        #
        # except Exception as e:
        #     print(f"❌ FAILED to set detection threshold: {e}")
        #     raise
        # # Debugging only!

        # Common attributes for all detection methods
        self.name = kwargs.get('name', self.__class__.__name__)
        self.parameters = kwargs.get('parameters', {})
        self.gas_field = kwargs.get('gas_field', None)
        self.time_obj = kwargs.get('time_obj', None)
        self.sitedict = kwargs.get('sitedict', {})

        # Set up tracking of detections for analysis
        self.detection_history = {}

        logger.debug(f"[DetectionMethod.__init__] Initialized {self.name} detection method")

    @abstractmethod
    def detect_emissions(self, time_step, site_dict=None):
        """
        Main method to detect emissions at the current time step.

        Args:
            time_step (int): Current time step in the simulation
            site_dict (dict, optional): Dictionary of sites. Defaults to None.

        Returns:
            dict: Dictionary of detection results by site
        """
        pass

    @abstractmethod
    def _get_active_emissions(self, time_step):
        """
        Get emissions that are active at the current time step.

        Args:
            time_step (int): Current time step in the simulation

        Returns:
            pd.DataFrame: DataFrame of active emissions
        """
        pass

    def detect(self, time, gas_field=None, emissions=None, site_met_data=None, current_time_step=None):
        """
        Framework compatibility method for detection.

        Args:
            time: Time object or current time step value
            gas_field: Gas field object
            emissions: Emissions data
            site_met_data: Site meteorological data
            current_time_step: Current time step in the simulation

        Returns:
            dict: Dictionary of detection results
        """
        # Default implementation that can be overridden by subclasses
        if current_time_step is None:
            if hasattr(time, 'current_time'):
                current_time_step = time.current_time
            else:
                current_time_step = time

        if gas_field is not None:
            self.gas_field = gas_field

        return self.detect_emissions(current_time_step)

    def action(self, results=None, time=None, current_time_step=None, emit_inds=None):
        """
        Take action based on detection results.

        Args:
            results (dict): Detection results
            time: Time object
            current_time_step (int): Current time step
            emit_inds (list): Emission indices to act on

        Returns:
            dict: Action results
        """
        # Default implementation that can be overridden by subclasses
        logger.debug(f"[DetectionMethod.action] Default action method called for {self.name}")
        return {}

    def get_detection_results(self, time_step=None):
        """
        Get detection results for analysis.

        Args:
            time_step (int, optional): Specific time step to retrieve results for.
                                     If None, returns all results.

        Returns:
            dict: Detection results
        """
        if time_step is not None:
            return self.detection_history.get(time_step, {})
        return self.detection_history

    def clear_detection_history(self):
        """Clear the detection history."""
        self.detection_history = {}
        logger.debug(f"[DetectionMethod.clear_detection_history] Detection history cleared for {self.name}")