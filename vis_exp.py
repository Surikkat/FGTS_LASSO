import pickle
import numpy as np
import pandas as pd
from pathlib import Path

pickle_path = Path("results/exp_500_5/full_results.pkl")

with open(pickle_path, "rb") as f:
    results = pickle.load(f)

print("\n=== META INFO ===")
for k, v in results["meta"].items():
    print(f"{k}: {v}")

rows = []

for algo_name, metrics in results["algorithms"].items():

    cum_regret = metrics["cum_regret"]

    row = {
        "algorithm": algo_name,
        "final_regret": float(cum_regret[-1]),
        "mean_regret": float(np.mean(cum_regret)),
        "total_time_sec": float(metrics["total_time"]),
        "avg_time_per_round_ms": float(metrics["avg_time_per_round"] * 1000),
        "identification_time": float(metrics["identification_time"])
            if not np.isnan(metrics["identification_time"]) else np.nan
    }

    rows.append(row)

df = pd.DataFrame(rows)
df = df.sort_values("final_regret")

print("\n=== RESULTS TABLE ===")
print(df.to_string(index=False))






