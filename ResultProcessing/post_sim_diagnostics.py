# post_sim_diagnostics.py

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def save_detection_diagnostics(detection_log, output_path, run_id=None):
    """
    Save sensor-level detection diagnostics to a CSV file.

    Args:
        detection_log (dict): detection_log[site_name] = list of detection entries (per sensor per timestep)
        output_path (str): Full path to save the CSV (should end with .csv)
        run_id (int, optional): Monte Carlo run index to tag in the CSV
    """
    rows = []

    for site_name, entries in detection_log.items():
        for entry in entries:
            row = {
                "site": site_name,
                "time_hours": entry.get("time_hours"),
                "time_step_minutes": entry.get("time_step_minutes"),
                "sensor_id": entry.get("sensor_id"),
                "equipment_name": entry.get("equipment_name"),
                "methane_concentration_ppb": entry.get("methane_concentration_ppb"),
                "total_sensor_concentration_ppb": entry.get("total_sensor_concentration_ppb"),
                "baseline_ppb": entry.get("baseline_ppb"),
                "net_signal_ppb": entry.get("net_signal_ppb"),
                "detected_flag": entry.get("detected_flag")
            }
            if run_id is not None:
                row["run_id"] = run_id
            rows.append(row)

    if not rows:
        logger.warning("[save_detection_diagnostics] ⚠️ No rows to save — empty detection log")
        return

    df = pd.DataFrame(rows)

    required_columns = [
        "site", "time_hours", "time_step_minutes", "sensor_id", "equipment_name",
        "methane_concentration_ppb", "total_sensor_concentration_ppb",
        "baseline_ppb", "net_signal_ppb", "detected_flag"
    ]
    if run_id is not None:
        required_columns.append("run_id")

    df = df[required_columns]
    df.sort_values(["site", "time_hours", "sensor_id"], inplace=True)

    logger.info(f"[save_detection_diagnostics] ✅ Final DataFrame shape: {df.shape}")
    logger.info(f"[save_detection_diagnostics] ✅ Columns: {df.columns.tolist()}")

    df.to_csv(output_path, index=False)
    print(f"[save_detection_diagnostics] ✅ Saved detection diagnostics to: {output_path}")


def compute_total_emissions_per_component(emissions_df, sim_end_time, emissions_timeseries=None):
    """
    Compute total emissions per component using flux × duration, with diagnostics.

    Args:
        emissions_df (pd.DataFrame): Emissions metadata DataFrame
        sim_end_time (float): Simulation end time in hours
        emissions_timeseries (list, optional): Timeseries of total emissions to compare against

    Returns:
        pd.Series: Total emissions (kg) per component
    """
    emissions_df = emissions_df.copy()

    # Replace ∞ end times only if component was not repaired
    adjusted_end = emissions_df['end_time'].copy()
    mask_inf = (adjusted_end == np.inf) & (emissions_df['repaired'] == False)
    adjusted_end[mask_inf] = sim_end_time

    emissions_df['adjusted_end'] = adjusted_end
    emissions_df['duration_hr'] = (emissions_df['adjusted_end'] - emissions_df['start_time']).clip(lower=0, upper=sim_end_time)
    emissions_df['total_kg'] = emissions_df['flux'] * emissions_df['duration_hr'] * 3.6  # g/s × hr × 3600 / 1000

    print("\n[🧮 TOTAL_KG CALCULATION LOGIC]")
    print("total_kg = flux (g/s) × duration_hr × 3.6  → converts g/s × hr into kg")

    for idx, row in emissions_df.iterrows():
        print(f"  {row['comp_key']:<45} {row['flux']:.3f} × {row['duration_hr']:.2f} × 3.6 = {row['total_kg']:.3f} kg")

    print("\n[📊 COMPONENT EMISSIONS DIAGNOSTICS]")
    print(f"Simulation end time: {sim_end_time:.2f} hours")

    if emissions_timeseries is not None:
        timeseries_total_kg = sum(emissions_timeseries) / 1000
        standard_total_kg = emissions_df['total_kg'].sum()
        print(f"Time series total: {timeseries_total_kg:.2f} kg")
        print(f"Standard component calculation total: {standard_total_kg:.2f} kg")
        print(f"Difference: {standard_total_kg - timeseries_total_kg:.2f} kg")

    comp_totals = emissions_df.groupby('comp_key')['total_kg'].sum().sort_values(ascending=False)
    return comp_totals


def create_emission_reduction_analysis(all_results, sorted_programs, program_info, output_dir=None):
    """
    Compute and report average emission rate (kg/hr) for each LDAR program.

    Args:
        all_results (dict): Loaded JSON results keyed by program name
        sorted_programs (list): List of program names sorted for display
        program_info (dict): Program metadata including sensor count
        output_dir (str, optional): Directory to save CSV summary
    """
    import numpy as np
    import pandas as pd
    import os

    emission_summary = []

    for name in sorted_programs:
        emissions = np.array(all_results[name]['emissions_timeseries'])
        duration_min = len(emissions)
        total_g = np.sum(emissions)
        avg_g_min = total_g / duration_min
        avg_kg_hr = avg_g_min * 60 / 1000

        print(f"\n[📊 AVERAGE EMISSION RATE CALCULATION — {name}]")
        print(f"→ {duration_min} min, {total_g:.2f} g total → {avg_g_min:.2f} g/min → {avg_kg_hr:.2f} kg/hr")

        emission_summary.append({
            "Program": name,
            "Average Emission Rate (kg/hr)": avg_kg_hr
        })

    print("\n📊 Summary of Average Emission Rate (kg/hr)")
    print("-" * 50)
    for entry in emission_summary:
        print(f"{entry['Program']:<40} {entry['Average Emission Rate (kg/hr)']:>7.2f}")

    if output_dir and emission_summary:
        output_path = os.path.join(output_dir, "emission_summary_kg_hr.csv")
        pd.DataFrame(emission_summary).to_csv(output_path, index=False)
        print(f"[create_emission_reduction_analysis] ✅ CSV saved to: {output_path}")
