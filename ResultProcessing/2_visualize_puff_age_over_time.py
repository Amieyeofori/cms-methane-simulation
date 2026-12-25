
# This does not work correctly!!!
# import os
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
#
# # === CONFIG ===
# output_plot = os.path.join(os.path.dirname(input_csv), "puff_age_trends.png")
#
# # === LOAD DATA ===
# df = pd.read_csv(input_csv)
#
# # === VALIDATE REQUIRED COLUMNS ===
# required_cols = {"snapshot", "site", "mc", "puff_age_min"}
# missing_cols = required_cols - set(df.columns)
# if missing_cols:
#     raise ValueError(f"Missing required columns: {missing_cols}")
#
# # === PLOT: Puff Age vs. Time Step ===
# plt.figure(figsize=(14, 7))
# sns.scatterplot(data=df, x="snapshot", y="puff_age_min", hue="site", alpha=0.6, edgecolor=None)
#
# plt.title("Puff Age Over Time by Site")
# plt.xlabel("Time Step (Minutes)")
# plt.ylabel("Puff Age (Minutes)")
# plt.grid(True)
# plt.legend(title="Site", bbox_to_anchor=(1.05, 1), loc='upper left')
#
# plt.tight_layout()
# plt.savefig(output_plot, dpi=300)
# plt.show()
#
# print(f"✅ Puff age trend plot saved to: {output_plot}")
