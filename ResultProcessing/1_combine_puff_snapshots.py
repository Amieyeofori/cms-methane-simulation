import os
import pandas as pd
import re


def combine_debug_puffs(debug_puffs_dir):
    """
    Combine all debug puff CSVs across all MC_* folders into one DataFrame.

    Parameters:
    -----------
    debug_puffs_dir : str
        Path to the 'debug_puffs' directory containing MC_* subfolders

    Returns:
    --------
    pandas.DataFrame
        Combined DataFrame of all puffs with metadata from filename
    """
    combined_df = []

    for mc_folder in os.listdir(debug_puffs_dir):
        mc_path = os.path.join(debug_puffs_dir, mc_folder)
        if not os.path.isdir(mc_path) or not mc_folder.startswith("MC_"):
            continue

        mc_num = int(mc_folder.split("_")[1])

        for fname in os.listdir(mc_path):
            if not fname.endswith(".csv") or not fname.startswith("debug_puffs"):
                continue

            # Match filenames like debug_puffs_t207_site_3.csv
            match = re.match(r"debug_puffs_t(\d+)_site_(\d+)\.csv", fname)
            if not match:
                print(f"[SKIP] Filename does not match expected pattern: {fname}")
                continue

            timestep = int(match.group(1))
            site_name = f"site_{match.group(2)}"

            file_path = os.path.join(mc_path, fname)

            df = pd.read_csv(file_path)
            df["mc"] = mc_num
            df["snapshot"] = timestep
            df["site"] = site_name

            combined_df.append(df)

    if not combined_df:
        print("❌ No valid puff debug files found.")
        return pd.DataFrame()

    final_df = pd.concat(combined_df, ignore_index=True)
    print(f"✅ Combined {len(combined_df)} files into DataFrame with shape: {final_df.shape}")
    return final_df


# === Example usage ===
if __name__ == "__main__":
    debug_dir = r"debug_puffs"
    df_all = combine_debug_puffs(debug_dir)

    if not df_all.empty:
        output_path = os.path.join(debug_dir, "combined_debug_puffs.csv")
        df_all.to_csv(output_path, index=False)
        print(f"📁 Saved combined data to: {output_path}")
