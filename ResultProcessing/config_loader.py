"""
config_loader.py

This module handles the processing, validation, and storage of simulation results
from Continuous Monitoring System (CMS) simulations. It provides functions to:
1. Validate emissions data
2. Process time series results
3. Generate statistical summaries
4. Create visualizations
5. Save results in standardized formats

The module ensures that simulation results are complete, accurate, and properly
labeled for meaningful interpretation.
"""

import logging
import pandas as pd


# Configure logging
logger = logging.getLogger(__name__)


def load_program_configs(params_file):
    """
    Load LDAR program configurations from Excel file.

    Args:
        params_file (str): Path to parameters Excel file

    Returns:
        dict: Dictionary of program configurations by program name
    """
    programs_df = pd.read_excel(params_file, sheet_name='LDAR_Programs')
    techs_df = pd.read_excel(params_file, sheet_name='LDAR_Techs')

    tech_to_method = {
        row['tech_name']: row['detection_method']
        for _, row in techs_df.iterrows()
        if pd.notna(row.get('tech_name')) and pd.notna(row.get('detection_method'))
    }

    program_configs = {}
    for _, row in programs_df.iterrows():
        program_name = str(row.get('program_name'))
        tech_name = row.get('tech_name')

        if pd.isna(program_name) or pd.isna(tech_name):
            continue

        detection_method = tech_to_method.get(tech_name, 'Unknown')

        config = {
            'name': program_name,
            'tech_name': tech_name,
            'detection_method': detection_method
        }

        config.update({
            col: row[col] for col in programs_df.columns
            if col not in ['program_name', 'tech_name'] and pd.notna(row[col])
        })

        if detection_method == 'point_sensor':
            config['sensor_count'] = row.get('sensor_count', 0)

        program_configs[program_name] = config

    return program_configs


def load_simulation_params(params_file):
    """
    Load simulation-wide settings from Excel file.

    Args:
        params_file (str): Path to parameters Excel file

    Returns:
        dict: Simulation parameter dictionary
    """
    sim_df = pd.read_excel(params_file, sheet_name='Simulation', index_col='Param')

    params = {
        param: row['Value']
        for param, row in sim_df.iterrows()
        if 'Value' in row and pd.notna(row['Value'])
    }

    if 'Simulation End Time' in params:
        sim_days = int(params['Simulation End Time'])
        resolution = str(params.get('Time Resolution', 'hourly')).lower()
        params['duration_hours'] = sim_days * 24 if resolution == 'hourly' else sim_days

    if 'Site Count' in params:
        params['site_count'] = int(params['Site Count'])

    params['time_resolution'] = 'hourly'  # Fixed resolution for CMS

    return params



