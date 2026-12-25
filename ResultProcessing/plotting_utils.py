
# plotting_utils.py

import os
import logging
import pandas as pd
import numpy as np


# Configure module logger
logger = logging.getLogger(__name__)


def plot_sensor_detection_over_time(df):
    """
    Plot detection events over time for each MC + site + sensor combo on separate horizontal lines.
    """
    import matplotlib.pyplot as plt

    # Create the 'mc_site_sensor' label first
    df["mc_site_sensor"] = df.apply(
        lambda row: f"MC{row['mc_num']}_{row['site_name']}_{row['sensor_id']}", axis=1
    )

    # Filter detected events only
    detected_df = df[df["detected"] == 1].copy()

    print("[plot_sensor_detection_over_time] Unique sensors:", detected_df["sensor_id"].unique())
    print("[plot_sensor_detection_over_time] Unique MC+Site+Sensor combinations:", detected_df["mc_site_sensor"].unique())

    if detected_df.empty:
        print("[plot_sensor_detection_over_time] ⚠️ No detections found to plot.")
        return

    # Assign each MC-site-sensor label to a Y-axis line position
    unique_labels = sorted(detected_df["mc_site_sensor"].unique())
    label_to_y = {label: idx for idx, label in enumerate(unique_labels)}
    detected_df["line_pos"] = detected_df["mc_site_sensor"].map(label_to_y)

    # Plotting
    fig, ax = plt.subplots(figsize=(16, 10))

    for label, group in detected_df.groupby("mc_site_sensor"):
        ax.scatter(
            group["timestep_min"],
            group["line_pos"],
            label=label,
            s=30,
            alpha=0.8
        )

    ax.set_xlabel("Timestep (minutes)")
    ax.set_ylabel("MC + Site + Sensor")
    ax.set_yticks(list(label_to_y.values()))
    ax.set_yticklabels(list(label_to_y.keys()))
    ax.set_title("Sensor Detection Events Over Time (By MC, Site, and Sensor)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Sensor Location", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.show()


def create_emission_reduction_analysis(all_results, sorted_programs, output_dir=None):
    """
        Report average emission rate (kg/hr) for each LDAR program, and % reduction relative to the Null program.

        Parameters:
        -----------
        all_results : dict
            Dictionary of loaded JSON simulation results keyed by program name.
        sorted_programs : list
            List of program names in sorted order for display (Null should be first).
        output_dir : str, optional
            Directory to save the CSV output summary.
        """

    emission_summary = []

    # Step 1: Calculate average kg/hr for each program
    for name in sorted_programs:
        emissions = np.array(all_results[name]['emissions_timeseries'])
        total_g = emissions.sum()
        duration_min = len(emissions)
        avg_g_min = total_g / duration_min
        avg_kg_hr = avg_g_min * 60 / 1000

        emission_summary.append({
            "Program": name,
            "Average Emission Rate (kg/hr)": avg_kg_hr
        })

        print(f"\n[📊 AVERAGE EMISSION RATE CALCULATION — {name}]")
        print(f"→ Total emissions: {total_g:.2f} g over {duration_min} min")
        print(f"→ Average = {avg_kg_hr:.2f} kg/hr")

    # Step 2: Compute % reduction compared to Null
    null_avg = emission_summary[0]["Average Emission Rate (kg/hr)"]
    for entry in emission_summary:
        if entry["Program"] == sorted_programs[0]:
            entry["% Reduction vs Null"] = 0.0
        else:
            reduction = (null_avg - entry["Average Emission Rate (kg/hr)"]) / null_avg * 100
            entry["% Reduction vs Null"] = round(reduction, 2)

    # Step 3: Print table
    print("\n📊 Emission Reduction Summary")
    print("-" * 60)
    for entry in emission_summary:
        print(f"{entry['Program']:<30} {entry['Average Emission Rate (kg/hr)']:>7.2f} kg/hr   "
              f"{entry['% Reduction vs Null']:>6.2f}%")

    # Step 4: Save to CSV if requested
    if output_dir and len(emission_summary) > 0:
        output_path = os.path.join(output_dir, "emission_summary_with_reduction.csv")
        pd.DataFrame(emission_summary).to_csv(output_path, index=False)
        print(f"\n📁 Saved summary CSV to: {output_path}")






#Next.....

def analyze_results_from_directory(results_dir, monte_carlo_range="1-1", output_dir=None):
    """
    Analyze all simulation results in a directory for a specified Monte Carlo range.

    Parameters:
    -----------
    results_dir : str
        Directory containing result JSON files.
    monte_carlo_range : str, optional
        Monte Carlo run range (e.g., '1-1', '1-5').
    output_dir : str, optional
        Directory to save output plots and summaries.

    Returns:
    --------
    dict or None: All loaded and analyzed results, or None if no files found.
    """
    json_paths = find_result_files(results_dir, monte_carlo_range)

    if not json_paths:
        print(f"[⚠️] No result files found in {results_dir} for Monte Carlo range '{monte_carlo_range}'")
        return None

    print(f"Found {len(json_paths)} result file(s):")
    for path in json_paths:
        print(f"  - {os.path.basename(path)}")

    return analyze_results(json_paths, output_dir)


def analyze_temporal_coverage_log(coverage_log, output_path):
    """
    Analyze and export the detailed temporal coverage log.

    Args:
        coverage_log (dict): Nested dictionary from PointSensor.temporal_coverage_log
        output_path (str): Path to save the CSV or JSON summary
    """
    import pandas as pd
    import os
    import json

    flat_entries = []

    for site, tstep_dict in coverage_log.items():
        for t, entry in tstep_dict.items():
            if isinstance(entry, list):
                # From end-of-timestep bulk logging
                for row in entry:
                    row["site"] = site
                    row["time"] = t
                    flat_entries.append(row)
            elif isinstance(entry, dict):
                # From detection phase
                for comp_key, row in entry.items():
                    row["site"] = site
                    row["time"] = t
                    row["comp_key"] = comp_key
                    flat_entries.append(row)

    if not flat_entries:
        print("[analyze_temporal_coverage_log] ❌ No entries found in log.")
        return

    df = pd.DataFrame(flat_entries)

    # Save both CSV and JSON for flexibility
    csv_path = os.path.splitext(output_path)[0] + ".csv"
    json_path = os.path.splitext(output_path)[0] + ".json"

    df.to_csv(csv_path, index=False)
    with open(json_path, "w") as f:
        json.dump(flat_entries, f, indent=2)

    print(f"[analyze_temporal_coverage_log] ✅ Saved temporal coverage data to:\n- {csv_path}\n- {json_path}")


# # ---------------------------------------------------------------
# # 🔬 DEBUG UTILITY: Component-level emissions plot (for testing only)
# # The method plot_component_emissions_over_time is used in the test_component_emisson_plot.py script
# # ---------------------------------------------------------------
# # NExt .........
#
#
# if __name__ == "__main__":
#     import argparse
#
#     parser = argparse.ArgumentParser(description="Analyze LDAR simulation results")
#     parser.add_argument("--results_dir", default="C:/Users/Oladamola/Documents/continuous_monitoring_system_03202025/Development/untracked_results/sim_results",
#                         help="Directory containing result files")
#     parser.add_argument("--mc_range", default="1-1",
#                         help="Monte Carlo range (e.g., '1-1', '1-5')")
#     parser.add_argument("--output_dir", default="analysis_results",
#                         help="Directory to save output plots and analysis")
#
#     args = parser.parse_args()
#
#     analyze_results_from_directory(args.results_dir, args.mc_range, args.output_dir)
#
#     # 🍼 Step 1: Extract program name automatically
#     from pathlib import Path
#
#     result_files = find_result_files(args.results_dir, monte_carlo_range=args.mc_range)
#     if not result_files:
#         raise ValueError(f"No result files found in {args.results_dir} for Monte Carlo range '{args.mc_range}'")
#
#     # 🍼 Pick the first non-Null result file
#     program_name = None
#     for result_file in result_files:
#         info = extract_program_info(result_file)
#         if info["name"].lower() != "null":
#             program_name = info["name"]
#             break
#
#     if program_name is None:
#         raise ValueError("[❌] No non-Null programs found to plot site detection.")
#
#     print(f"[🧠] Detected non-Null program name: {program_name}")
#
#     # 🍼 Step 2: Build equipment diagnostics path dynamically
#     equipment_diag_path = os.path.join(
#         args.results_dir,
#         f"equipment_diagnostics_{program_name}_MC{args.mc_range.split('-')[0]}.csv"
#     )
#
#     print(f"[🛠️] Built equipment diagnostics path: {equipment_diag_path}")
#
#     try:
#         import pandas as pd
#
#         equipment_df = pd.read_csv(equipment_diag_path)
#         print(f"[✅] Loaded equipment diagnostics from: {equipment_diag_path}")
#
#         equipment_df["site_id"] = equipment_df["sensor_id"].apply(lambda x: x.split("_S")[0])
#         equipment_df["sensor_num"] = equipment_df["sensor_id"].apply(lambda x: x.split("_S")[1])
#
#         print("[🧪] After splitting sensor_id into site_id and sensor_num:")
#         print(equipment_df[["sensor_id", "site_id", "sensor_num"]].head(10))
#
#         # 🧪 Quick sensor check after loading equipment diagnostics
#         # print("[🧪] Unique sensors detected in equipment_df:", list(equipment_df["sensor_id"].unique()))
#
#         print("[🧪] Unique sensors detected in equipment_df:", sorted(equipment_df["sensor_id"].unique()))
#
#         print("\n[🧪] Sample total detections by sensor ID:")
#         print(equipment_df.groupby("sensor_id")["detected"].sum())
#
#         # 🧪 Insert this debug peek here
#         print("[🧪] Equipment diagnostics columns:", equipment_df.columns.tolist())
#         print(equipment_df.head(10))
#
#         # 🍼 Filter: only keep rows where the sensor was actually triggered
#         # equipment_df = equipment_df[equipment_df["sensor_triggered"] == True].copy()
#         equipment_df = equipment_df[equipment_df["detected"] == True].copy()
#
#         print("[🧪] After filtering, rows remaining:", len(equipment_df))
#
#         # 🍼 Drop duplicate detections for same sensor at same time step
#         equipment_df = equipment_df.drop_duplicates(subset=["time_step_minutes", "sensor_id"])
#         print("[🧪] After dropping duplicates per (time_step_minutes, sensor_id):", len(equipment_df))
#
#         detection_matrix = build_detection_matrix(equipment_df)
#
#         print("[🧪] Detection matrix shape:", detection_matrix.shape)
#         print("[🧪] Detection matrix nonzero detections:", (detection_matrix > 0).sum().sum())
#
#         # 🍼 Plot clean scatter timeline
#         plot_detection_scatter(detection_matrix)
#
#     except Exception as e:
#         print(f"[⚠️] Could not plot site detection: {e}")

