#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
site_monitor_utils.py

This module provides utility classes and functions for site monitoring simulations.
It defines sensor objects and helper functions for positioning and managing sensors.

Classes:
    Sensor: Represents a physical sensor with position and metadata.
    SensorGrid: Helper class for generating arrays of sensors in different patterns.
    SensorReadings: Container for sensor measurement results.
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class Sensor:
    """
    Class representing a physical sensor device with position and metadata.

    Attributes:
        name (str): Identifier for the sensor
        x_coord (float): X-coordinate of the sensor position (in meters)
        y_coord (float): Y-coordinate of the sensor position (in meters)
        z_coord (float): Z-coordinate (height) of the sensor position (in meters)
        sensor_type (str): Type of sensor (e.g., 'point', 'path', 'imaging')
        detection_threshold (float): Minimum concentration detectable by this sensor (ppm)
        readings (list): Historical sensor readings
    """

    def __init__(self, name, x_coord, y_coord, z_coord,
                 sensor_type, detection_threshold_ppb):

    # def __init__(self, name, x_coord, y_coord, z_coord=0,
    #              sensor_type="point", detection_threshold=2.0):
        """
        Initialize a sensor with position and properties.

        Args:
            name (str): Identifier for the sensor
            x_coord (float): X-coordinate of the sensor position (in meters)
            y_coord (float): Y-coordinate of the sensor position (in meters)
            z_coord (float, optional): Z-coordinate (height) of the sensor position (in meters). Defaults to 0.
            sensor_type (str, optional): Type of sensor (e.g., 'point', 'path', 'imaging'). Defaults to "point".
            detection_threshold (float, optional): Minimum concentration detectable by this sensor (ppm). Defaults to 2.0.
        """
        self.name = name
        self.x_coord = float(x_coord)
        self.y_coord = float(y_coord)
        self.z_coord = float(z_coord)
        self.sensor_type = sensor_type
        # self.detection_threshold = detection_threshold
        self.detection_threshold_ppb = detection_threshold_ppb
        self.readings = []  # Store historical readings

        # Log sensor creation
        logger.debug(f"Created {sensor_type} sensor '{name}' at position "
                     f"({self.x_coord:.2f}, {self.y_coord:.2f}, {self.z_coord:.2f})")

    def distance_to(self, x, y, z=0):
        """
        Calculate the Euclidean distance from this sensor to a specified point.

        Args:
            x (float): X-coordinate of the target point
            y (float): Y-coordinate of the target point
            z (float, optional): Z-coordinate of the target point. Defaults to 0.

        Returns:
            float: Euclidean distance to the specified point in meters
        """
        return np.sqrt((self.x_coord - x) ** 2 +
                       (self.y_coord - y) ** 2 +
                       (self.z_coord - z) ** 2)

    def record_reading(self, value, timestamp, metadata=None):
        """
        Record a sensor reading with timestamp and optional metadata.

        Args:
            value (float): The recorded sensor reading value
            timestamp (float): Timestamp of the reading
            metadata (dict, optional): Additional metadata about the reading. Defaults to None.
        """
        reading = {
            'value': value,
            'timestamp': timestamp,
            'metadata': metadata or {}
        }
        self.readings.append(reading)

        # Optionally log high readings for debugging
        if value > self.detection_threshold:
            logger.debug(f"Sensor '{self.name}' detected concentration {value:.2f} at time {timestamp}")

    def get_latest_reading(self):
        """
        Return the most recent sensor reading.

        Returns:
            dict: The most recent reading or None if no readings available
        """
        if not self.readings:
            return None
        return self.readings[-1]

    def clear_readings(self):
        """Clear all historical readings."""
        self.readings = []

    def to_dict(self):
        """
        Convert sensor object to dictionary for serialization.

        Returns:
            dict: Dictionary representation of the sensor
        """
        data = {
            'name': self.name,
            'position': [self.x_coord, self.y_coord, self.z_coord],
            'sensor_type': self.sensor_type,
            'detection_threshold_ppb': self.detection_threshold_ppb
        }

        # Only add beam_id if it exists on this sensor
        if hasattr(self, "beam_id") and self.beam_id is not None:
            data['beam_id'] = self.beam_id

        # 🔹 DEBUG: log whenever we serialize a sensor to dictionary
        logger.critical(f"[SENSOR_TO_DICT] {self.name} -> {data}")

        return data

    # def to_dict(self):
    #     """
    #     Convert sensor object to dictionary for serialization.
    #
    #     Returns:
    #         dict: Dictionary representation of the sensor
    #     """
    #     return {
    #         'name': self.name,
    #         'position': [self.x_coord, self.y_coord, self.z_coord],
    #         'sensor_type': self.sensor_type,
    #         # 'detection_threshold': self.detection_threshold
    #         'detection_threshold_ppb': self.detection_threshold_ppb
    #
    #     }

    def __str__(self):
        return f"Sensor(name='{self.name}', pos=({self.x_coord:.1f}, {self.y_coord:.1f}, {self.z_coord:.1f}))"

    def __repr__(self):
        return self.__str__()


class SensorGrid:
    """
    Utility class for generating grids of sensors in different patterns.
    """

    @staticmethod
    def uniform_grid(x_min, x_max, y_min, y_max, z_height,
                     rows, cols, sensor_type="point", name_prefix="Grid_Sensor"):
        """
        Generate a uniform grid of sensors.

        Args:
            x_min (float): Minimum x-coordinate (meters)
            x_max (float): Maximum x-coordinate (meters)
            y_min (float): Minimum y-coordinate (meters)
            y_max (float): Maximum y-coordinate (meters)
            z_height (float): Height of all sensors (meters)
            rows (int): Number of rows in the grid
            cols (int): Number of columns in the grid
            sensor_type (str, optional): Type of sensors to create. Defaults to "point".
            name_prefix (str, optional): Prefix for sensor names. Defaults to "Grid_Sensor".

        Returns:
            list: List of Sensor objects arranged in a uniform grid
        """
        sensors = []
        x_spacing = (x_max - x_min) / (cols - 1) if cols > 1 else 0
        y_spacing = (y_max - y_min) / (rows - 1) if rows > 1 else 0

        for i in range(rows):
            for j in range(cols):
                name = f"{name_prefix}_{i + 1}_{j + 1}"
                x = x_min + j * x_spacing
                y = y_min + i * y_spacing
                sensors.append(Sensor(name, x, y, z_height, sensor_type))

        return sensors

    @staticmethod
    def perimeter_sensors(x_min, x_max, y_min, y_max, z_height,
                          num_sensors, sensor_type="point", name_prefix="Perimeter_Sensor"):
        """
        Generate sensors positioned along the perimeter of a rectangular site.

        Args:
            x_min (float): Minimum x-coordinate (meters)
            x_max (float): Maximum x-coordinate (meters)
            y_min (float): Minimum y-coordinate (meters)
            y_max (float): Maximum y-coordinate (meters)
            z_height (float): Height of all sensors (meters)
            num_sensors (int): Number of sensors to place along perimeter
            sensor_type (str, optional): Type of sensors to create. Defaults to "point".
            name_prefix (str, optional): Prefix for sensor names. Defaults to "Perimeter_Sensor".

        Returns:
            list: List of Sensor objects positioned along the perimeter
        """
        sensors = []

        # Calculate perimeter and segment length
        width = x_max - x_min
        height = y_max - y_min
        perimeter = 2 * (width + height)
        segment_length = perimeter / num_sensors

        # Place sensors evenly along the perimeter
        for i in range(num_sensors):
            # Calculate position along the perimeter
            pos = i * segment_length

            # Determine which side of the perimeter and the position along that side
            if pos < width:  # Bottom side
                x, y = x_min + pos, y_min
            elif pos < width + height:  # Right side
                x, y = x_max, y_min + (pos - width)
            elif pos < 2 * width + height:  # Top side
                x, y = x_max - (pos - width - height), y_max
            else:  # Left side
                x, y = x_min, y_max - (pos - 2 * width - height)

            name = f"{name_prefix}_{i + 1}"
            sensors.append(Sensor(name, x, y, z_height, sensor_type))

        return sensors

    @staticmethod
    def golden_angle_perimeter(x_min, x_max, y_min, y_max, z_height,
                               num_sensors, sensor_type="point", name_prefix="GA_Sensor"):
        """
        Generate sensors positioned along the perimeter using the golden angle for optimal spacing.
        This approach avoids clustering sensors and provides better coverage than uniform spacing.

        Args:
            x_min (float): Minimum x-coordinate (meters)
            x_max (float): Maximum x-coordinate (meters)
            y_min (float): Minimum y-coordinate (meters)
            y_max (float): Maximum y-coordinate (meters)
            z_height (float): Height of all sensors (meters)
            num_sensors (int): Number of sensors to place along perimeter
            sensor_type (str, optional): Type of sensors to create. Defaults to "point".
            name_prefix (str, optional): Prefix for sensor names. Defaults to "GA_Sensor".

        Returns:
            list: List of Sensor objects positioned along the perimeter
        """
        sensors = []

        # Calculate dimensions
        width = x_max - x_min
        height = y_max - y_min
        perimeter = 2 * (width + height)

        # Golden angle in radians (approximately 137.5 degrees)
        golden_angle = 2.39996

        for i in range(num_sensors):
            # Calculate angle using golden angle distribution
            angle = i * golden_angle

            # Convert angle to position along perimeter (normalized between 0 and 1)
            perimeter_fraction = (angle % (2 * np.pi)) / (2 * np.pi)
            perimeter_position = perimeter_fraction * perimeter

            # Determine which side of the perimeter we're on
            if perimeter_position < width:  # Bottom edge
                x = x_min + perimeter_position
                y = y_min
            elif perimeter_position < width + height:  # Right edge
                x = x_max
                y = y_min + (perimeter_position - width)
            elif perimeter_position < 2 * width + height:  # Top edge
                x = x_max - (perimeter_position - width - height)
                y = y_max
            else:  # Left edge
                x = x_min
                y = y_max - (perimeter_position - 2 * width - height)

            # Add small jitter to prevent exact alignment
            # This helps avoid potential sensor stacking at corners while keeping it reproducible
            x += 0.1 * np.sin(i)
            y += 0.1 * np.cos(i)

            # Keep sensors within bounds
            x = max(x_min, min(x, x_max))
            y = max(y_min, min(y, y_max))

            name = f"{name_prefix}_{i + 1}"
            sensors.append(Sensor(name, x, y, z_height, sensor_type))

        return sensors


class SensorReadings:
    """
    Container class for storing and analyzing sensor readings over time.

    Attributes:
        readings_df (pd.DataFrame): DataFrame of all sensor readings
    """

    def __init__(self):
        """Initialize an empty sensor readings container."""
        self.readings_df = pd.DataFrame(columns=[
            'sensor_name', 'sensor_type', 'x_coord', 'y_coord', 'z_coord',
            'timestamp', 'value', 'detected', 'source_id'
        ])

    def add_reading(self, sensor, value, timestamp, detected=False, source_id=None):
        """
        Add a sensor reading to the container.

        Args:
            sensor (Sensor): The sensor object that produced the reading
            value (float): The measured value
            timestamp (float): The time when the reading was taken
            detected (bool, optional): Whether the reading indicates a detection. Defaults to False.
            source_id (str, optional): ID of the emission source if known. Defaults to None.
        """
        new_reading = {
            'sensor_name': sensor.name,
            'sensor_type': sensor.sensor_type,
            'x_coord': sensor.x_coord,
            'y_coord': sensor.y_coord,
            'z_coord': sensor.z_coord,
            'timestamp': timestamp,
            'value': value,
            'detected': detected,
            'source_id': source_id
        }

        self.readings_df = pd.concat([
            self.readings_df,
            pd.DataFrame([new_reading])
        ], ignore_index=True)

    def get_sensor_readings(self, sensor_name):
        """
        Get all readings from a specific sensor.

        Args:
            sensor_name (str): Name of the sensor

        Returns:
            pd.DataFrame: DataFrame with all readings from the specified sensor
        """
        return self.readings_df[self.readings_df['sensor_name'] == sensor_name]

    def get_detections(self):
        """
        Get all readings that resulted in detections.

        Returns:
            pd.DataFrame: DataFrame with all detections
        """
        return self.readings_df[self.readings_df['detected'] == True]

    def get_readings_by_time(self, start_time, end_time):
        """
        Get readings within a specific time window.

        Args:
            start_time (float): Start of the time window
            end_time (float): End of the time window

        Returns:
            pd.DataFrame: DataFrame with readings in the specified time window
        """
        mask = (self.readings_df['timestamp'] >= start_time) & (self.readings_df['timestamp'] <= end_time)
        return self.readings_df[mask]

    def summarize_by_sensor(self):
        """
        Summarize readings by sensor.

        Returns:
            pd.DataFrame: Summary statistics for each sensor
        """
        return self.readings_df.groupby('sensor_name').agg({
            'value': ['count', 'mean', 'min', 'max'],
            'detected': 'sum'
        }).reset_index()

    def clear(self):
        """Clear all readings."""
        self.readings_df = self.readings_df.iloc[0:0]  # Efficient way to clear DataFrame


def calculate_detection_probability(concentration, threshold, steepness=5.0):
    """
    Calculate detection probability using a logistic function based on concentration and threshold.

    Args:
        concentration (float): Measured or calculated concentration
        threshold (float): Detection threshold
        steepness (float, optional): Steepness of the logistic curve. Defaults to 5.0.

    Returns:
        float: Detection probability between 0 and 1
    """
    if concentration <= 0:
        return 0.0

    # Calculate ratio of concentration to threshold
    ratio = concentration / threshold

    # Logistic function parameters
    x0 = 1.0  # 50% detection at exactly the threshold

    # Logistic function: p = 1 / (1 + exp(-k * (x - x0)))
    return 1.0 / (1.0 + np.exp(-steepness * (ratio - x0)))


def compute_sensor_positions(site_width, site_height, num_sensors,
                             placement_strategy="perimeter", sensor_height=2.0):
    """
    Generate sensor positions based on site dimensions and placement strategy.

    Args:
        site_width (float): Width of the site in meters
        site_height (float): Height of the site in meters
        num_sensors (int): Number of sensors to place
        placement_strategy (str, optional): Strategy for placing sensors
                                           ("perimeter", "grid", "corners", "golden_angle").
                                           Defaults to "perimeter".
        sensor_height (float, optional): Height of the sensors in meters. Defaults to 2.0.

    Returns:
        list: List of Sensor objects with computed positions
    """
    if placement_strategy == "perimeter":
        return SensorGrid.perimeter_sensors(
            0, site_width, 0, site_height, sensor_height,
            num_sensors, name_prefix="Perimeter_Sensor"
        )

    elif placement_strategy == "grid":
        # Calculate grid dimensions to place sensors evenly
        grid_size = int(np.ceil(np.sqrt(num_sensors)))
        return SensorGrid.uniform_grid(
            0, site_width, 0, site_height, sensor_height,
            grid_size, grid_size, name_prefix="Grid_Sensor"
        )[:num_sensors]  # Trim to exact number requested

    elif placement_strategy == "corners":
        # Place sensors at the corners and middle of sides for larger numbers
        sensors = []
        # Add corners
        corners = [
            (0, 0),  # bottom-left
            (site_width, 0),  # bottom-right
            (site_width, site_height),  # top-right
            (0, site_height)  # top-left
        ]

        # Add middle points if more than 4 sensors
        if num_sensors > 4:
            midpoints = [
                (site_width / 2, 0),  # bottom middle
                (site_width, site_height / 2),  # right middle
                (site_width / 2, site_height),  # top middle
                (0, site_height / 2)  # left middle
            ]
            corners.extend(midpoints)

        # Add more points along the perimeter if needed
        if num_sensors > 8:
            return SensorGrid.perimeter_sensors(
                0, site_width, 0, site_height, sensor_height,
                num_sensors, name_prefix="Corner_Sensor"
            )

        # Create sensors from the points
        for i, (x, y) in enumerate(corners[:num_sensors]):
            sensors.append(Sensor(f"Corner_Sensor_{i + 1}", x, y, sensor_height))

        return sensors

    elif placement_strategy == "golden_angle":
        return SensorGrid.golden_angle_perimeter(
            0, site_width, 0, site_height, sensor_height,
            num_sensors, name_prefix="GA_Sensor"
        )

    else:
        # Default to perimeter placement if strategy not recognized
        logger.warning(f"Unrecognized placement strategy: {placement_strategy}. Using perimeter placement.")
        return SensorGrid.perimeter_sensors(
            0, site_width, 0, site_height, sensor_height,
            num_sensors, name_prefix="Perimeter_Sensor"
        )


def sensor_positions_from_json(json_positions, site_width, site_height, sensor_height=2.0):
    """
    Parse sensor positions from JSON configuration.

    Args:
        json_positions (list): List of position specifications from JSON
        site_width (float): Width of the site in meters (for validation)
        site_height (float): Height of the site in meters (for validation)
        sensor_height (float, optional): Default height for sensors if z not specified. Defaults to 2.0.

    Returns:
        list: List of validated Sensor objects
    """
    sensors = []

    for i, pos in enumerate(json_positions):
        try:
            # Parse position based on format
            if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                x, y = pos[:2]
                z = pos[2] if len(pos) > 2 else sensor_height
            elif isinstance(pos, str) and ',' in pos:
                parts = [float(p.strip()) for p in pos.split(',')]
                x, y = parts[:2]
                z = parts[2] if len(parts) > 2 else sensor_height
            elif isinstance(pos, dict) and 'x' in pos and 'y' in pos:
                x, y = pos['x'], pos['y']
                z = pos.get('z', sensor_height)
            else:
                logger.warning(f"Invalid position format: {pos}. Skipping.")
                continue

            # Validate coordinates are within site bounds
            if 0 <= x <= site_width and 0 <= y <= site_height:
                sensor = Sensor(f"Sensor_{i + 1}", x, y, z)
                sensors.append(sensor)
                logger.debug(f"Created sensor from JSON: {sensor}")
            else:
                logger.warning(f"Position ({x}, {y}) is outside site bounds ({site_width}x{site_height}). Skipping.")

        except Exception as e:
            logger.error(f"Error parsing sensor position {pos}: {e}")

    return sensors


if __name__ == "__main__":
    # Simple test code for the Sensor class
    logging.basicConfig(level=logging.DEBUG)

    test_sensor = Sensor("Test1", 10.0, 15.0, 2.0)
    print(f"Created test sensor: {test_sensor}")

    # Test distance calculation
    distance = test_sensor.distance_to(20.0, 25.0, 3.0)
    print(f"Distance to point (20, 25, 3): {distance:.2f} meters")

    # Test recording a reading
    test_sensor.record_reading(5.0, 1.0, {"source": "test"})
    print(f"Latest reading: {test_sensor.get_latest_reading()}")

    # Test the SensorGrid class
    perimeter_sensors = SensorGrid.perimeter_sensors(0, 100, 0, 100, 2.0, 8)
    print(f"Created {len(perimeter_sensors)} perimeter sensors")
    for sensor in perimeter_sensors:
        print(f"  {sensor}")