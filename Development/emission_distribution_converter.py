
"""
------------------------------------------------------------------------------
emission_distribution_converter.py

This script is specifically designed to convert the emission distribution data
from the Xia et al. (2023) study into a binary `.pkl` (pickle) format compatible
with the Continuous Monitoring System (CMS) simulation framework.

📌 Key Purpose:
- To translate Excel-based emission distributions into a structured,
  serialized Python object for faster loading and easier integration.

📊 Data Source:
- The Excel file should contain columns representing different emission source types,
  such as 'General', 'Tank', and 'Large', with each column listing emission rates.

⚙️ Flexibility:
- While this converter is tailored for the Xia et al. (2023) emission dataset,
  it can be adapted to other datasets with similar structures.

🔁 Output:
- A `.pkl` file containing a dictionary-like object with emission types as keys
  and arrays of leak sizes (in g/s or kg/hr) as values, ready for use in FEAST-style
  or CMS-based simulations.

Usage:
    Run from the command line or modify paths directly in the script:
    python emission_distribution_converter.py <input_excel_path> <output_pkl_path>

Example:
    python emission_distribution_converter.py "ExampleData/Xia et al. 2023.xlsx" "ExampleData/Xia_emission_params.pkl"
------------------------------------------------------------------------------
"""

"""
emission_distribution_converter.py

This script converts emission distribution data from an Excel file into a Python pickle (.pkl) file
for use in simulation models. The data used here originates from Xia et al. (2023), which provides
representative emission distributions for oil and gas infrastructure. However, this script is flexible
and can accommodate any Excel-based emission distribution format, provided the file contains columns
labeled 'General', 'Tank', and 'Large'.

Usage:
- Set the path to your Excel file in the `excel_path` variable.
- Run the script. It will save the converted .pkl file in the same directory as the Excel file.

"""

"""
emission_distribution_converter.py

This script converts the emission distribution data from the Xia et al. (2023) study 
stored in an Excel file into a serialized pickle file for use in continuous monitoring system simulations.

It generates an `EmissionParams` object and saves it to disk. The structure supports general, tank, 
and large emitter emission categories. This script is flexible and can be adapted to other emission distributions.

Author: Oladamola Amieyeofori
Date: March 2025
"""

import pandas as pd
import pickle
import os

from EmissionSimModules.emission_distribution_class import EmissionParams

# === CONFIG ===
EXCEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "EmissionsData", "Xia_et_al_2023.xlsx")
OUTPUT_PICKLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "emission_distribution.pkl")
SHEET_NAME = 0  # assumes first sheet

# === LOAD ===
df = pd.read_excel(EXCEL_PATH, sheet_name=SHEET_NAME)

# Extract columns if they exist
leak_sizes = {
    'general_fugitive': df['General'].dropna().tolist() if 'General' in df.columns else [],
    'tank_fugitive': df['Tank'].dropna().tolist() if 'Tank' in df.columns else [],
    'large_emitter_se': df['Large'].dropna().tolist() if 'Large' in df.columns else [],
}

# Dummy metadata — can be updated later
well_counts = {
    'general_fugitive': 1,
    'tank_fugitive': 1,
    'large_emitter_se': 1,
}
comp_counts = {
    'general_fugitive': 1,
    'tank_fugitive': 1,
    'large_emitter_se': 1,
}

# === CONVERT ===
params = EmissionParams(
    leak_sizes=leak_sizes,
    well_counts=well_counts,
    comp_counts=comp_counts
)

# === SAVE ===
with open(OUTPUT_PICKLE_PATH, 'wb') as f:
    pickle.dump(params, f)

print(f"✅ Emission pickle saved to: {OUTPUT_PICKLE_PATH}")
