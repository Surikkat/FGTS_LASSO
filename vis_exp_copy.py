import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

pkl_path = Path("results/exp_10_2/full_results.pkl")

with open(pkl_path, "rb") as f:
    results = pickle.load(f)

T = results["meta"]["rounds"]

plt.figure(figsize=(9, 7))

for algo_name, metrics in results["algorithms"].items():

    cum_regret = np.array(metrics["cum_regret"])
    rounds = np.arange(1, len(cum_regret) + 1)

    mean_regret = cum_regret / rounds

    plt.plot(mean_regret, label=algo_name)

plt.yscale("log")
plt.xlabel("Round t")
plt.ylabel("Mean Regret")
plt.title(f'{results["meta"]["dataset"]}: Mean Regret per Round')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("mean_regret.png", dpi=200)




