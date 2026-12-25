# analyze_results.py

import os
import json
import numpy as np
import dill as pickle

from ResultProcessing.plotting_utils import create_emission_reduction_analysis


def main():
    results_dir = r"Development\untracked_results\sim_results"
    output_dir = r"PostSimulationDebugAndAnalysis"

    files = os.listdir(results_dir)
    program_groups = {}

    for f in files:
        if f.endswith(".json"):
            base = f.replace("_MC1.json", "").replace("_MC2.json", "")
            program_groups.setdefault(base, []).append(f)

    all_results = {}
    for program, file_list in program_groups.items():
        emissions_matrix = []

        for fname in file_list:
            with open(os.path.join(results_dir, fname), 'r') as fp:
                data = json.load(fp)
                emissions_matrix.append(data["emissions_timeseries"])

        emissions_matrix = np.array(emissions_matrix)
        avg_emissions = np.mean(emissions_matrix, axis=0)

        all_results[program] = {"emissions_timeseries": avg_emissions.tolist()}

    sorted_programs = sorted(all_results.keys(), key=lambda x: (x != "Null_results", x))

    # Added

    # === OPTIONAL: Load gas_field for manual inspection ===


    gas_field_path = r"Development\gasfield_objects\gasfield_1\gasfield_object_1.p"

    if os.path.exists(gas_field_path):
        with open(gas_field_path, "rb") as f:
            gas_field = pickle.load(f)

        site_name = "site_1"
        target_comp_key = "Separators_1_general_fugitive_0"

        if site_name in gas_field.sitedict:
            site_obj = gas_field.sitedict[site_name]["parameters"]
            df = site_obj.emissions_df

            row = df[df["comp_key"] == target_comp_key]

            # === NEW DEBUG BLOCK: Check all repaired components at site_1 ===
            repaired_df = df[df["repaired"] == True]
            print(f"\n[🔍 REPAIRED EMISSIONS] Total repaired at {site_name}: {len(repaired_df)}")

            if not repaired_df.empty:
                print(repaired_df[["comp_key", "equipment_name", "start_time", "end_time", "flux"]].head(10))

            if not row.empty:
                print("\n[🔍 DEBUG CHECK] Repaired emission row found:")
                print(row[["comp_key", "start_time", "end_time", "repaired", "flux"]])

                # === Compare Repaired Emissions Across Programs ===
                sensor_programs = [
                    "site_monitor_point_sensor_1_site_fu_none_MC1",
                    "site_monitor_point_sensor_3_site_fu_none_MC1"
                ]

                for prog in sensor_programs:
                    gf_path = os.path.join(
                        r"Development\Simulations\SimResults",
                        prog,
                        "gas_field.pkl"
                    )

                    if not os.path.exists(gf_path):
                        print(f"[❌ SKIP] Gas field file not found for {prog}")
                        continue

                    print(f"\n[📦 LOADING] {prog}")
                    with open(gf_path, "rb") as f:
                        gas_field = pickle.load(f)

                    for site_name, entry in gas_field.sitedict.items():
                        site_obj = entry["parameters"]
                        df = site_obj.emissions_df

                        repaired_df = df[df["repaired"] == True]
                        print(f"[📍 Site: {site_name}] Repaired={len(repaired_df)} / Total={len(df)}")

                        if not repaired_df.empty:
                            print("[🛠 Components repaired]:")
                            print(repaired_df["comp_key"].tolist())

            else:
                print(f"\n[❌ DEBUG CHECK] No emission found with comp_key '{target_comp_key}' at site {site_name}")
        else:
            print(f"\n[❌ DEBUG CHECK] Site '{site_name}' not found in gas_field.sitedict")
    else:
        print(f"\n[❌ DEBUG CHECK] gas_field file not found at: {gas_field_path}")

    # Added

    create_emission_reduction_analysis(
        all_results=all_results,
        sorted_programs=sorted_programs,
        output_dir=output_dir
    )

    print("\n[🛠 POST-SIM CHECK] Comparing repaired emissions across gasfield_1 and gasfield_2")

    gasfield_paths = {
        "PointSensor1": r"Development\untracked_results\SimResults\site_monitor_point_sensor_1_site_fu_none_MC1\gas_field.pkl",
        "PointSensor3": r"Development\untracked_results\SimResults\site_monitor_point_sensor_3_site_fu_none_MC1\gas_field.pkl"
    }

    # gasfield_paths = {
    # }

    for label, path in gasfield_paths.items():
        if os.path.exists(path):
            with open(path, "rb") as f:
                gas_field = pickle.load(f)

            print(f"\n[📂 {label}] Loaded gas field with {len(gas_field.sitedict)} sites")

            for site_key, site_entry in gas_field.sitedict.items():
                site_obj = site_entry["parameters"]
                df = site_obj.emissions_df

                repaired = df[df["repaired"] == True]
                print(f"[📍 Site: {site_key}] → Repaired: {len(repaired)} of {len(df)} emissions")

                if not repaired.empty:
                    print("[🛠 Top repaired component keys:]")
                    print(repaired["comp_key"].head(5).tolist())
        else:
            print(f"[❌ MISSING] File not found for {label}: {path}")


if __name__ == "__main__":
    main()
