import time
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

from fgts import run_fgts
from gp_ts import run_gp_ts
from linUCB import run_linucb
from kernelUCB import run_kernel_ucb
from fgts_lasso import run_fgts_lasso


exp_dir = Path("data/exp_10_2")
results_root = Path("results")
results_root.mkdir(parents=True, exist_ok=True)

algorithms = {
    "FGTS_LASSO": lambda X, Y: run_fgts_lasso(X, Y),
    "FGTS": lambda X, Y: run_fgts(X, Y),
    "KernelUCB": lambda X, Y: run_kernel_ucb(X, Y, gamma=1.0, lam=1e-3, beta=1.0),
    "GP_TS": lambda X, Y: run_gp_ts(X, Y, gamma=1.0, sigma_noise=0.1),
    "LinUCB": lambda X, Y: run_linucb(X, Y, alpha=1.0, lam=1.0)
}

exp_name = exp_dir.name
print(f"\n=== Running {exp_name} ===")

X = pd.read_csv(exp_dir / "X.csv").values
Y = pd.read_csv(exp_dir / "Y.csv").values

if (exp_dir / "S.csv").exists():
    S_list = pd.read_csv(exp_dir / "S.csv")["active_features"].apply(
        lambda s: list(map(int, s.split(',')))
    ).to_list()
else:
    S_list = None

exp_results_dir = results_root / exp_name
exp_results_dir.mkdir(parents=True, exist_ok=True)

results = {
    "meta": {
        "dataset": exp_name,
        "rounds": len(X),
        "n_features": X.shape[1]
    },
    "algorithms": {}
}

for name, algo in algorithms.items():

    print(f"\n--- {name} ---")

    start_time = time.time()
    output = algo(X, Y)
    end_time = time.time()

    if isinstance(output, tuple):
        cum_regret, agent = output
    else:
        cum_regret = output
        agent = None

    cum_regret = np.array(cum_regret)
    print(f"CUM REGRET: {max(cum_regret)}")

    total_time = end_time - start_time
    avg_time = total_time / len(X)
    cum_regret_vs_time = cum_regret / max(1e-9, total_time)

    if agent is not None and S_list is not None and hasattr(agent, "active_sets_history"):

        identification_rounds = []

        for a, true_S in enumerate(S_list):

            found_round = np.nan

            for t, active in enumerate(agent.active_sets_history[a]):
                if set(active) == set(true_S):
                    found_round = t
                    break

            identification_rounds.append(found_round)

        identification_time = np.nanmean(identification_rounds)

    else:
        identification_time = np.nan

    results["algorithms"][name] = {
        "cum_regret": cum_regret,
        "cum_regret_vs_time": cum_regret_vs_time,
        "total_time": total_time,
        "avg_time_per_round": avg_time,
        "identification_time": identification_time
    }

pickle_path = exp_results_dir / "full_results.pkl"

with open(pickle_path, "wb") as f:
    pickle.dump(results, f)

print(f"\n✅ Results saved → {pickle_path}")

plt.figure(figsize=(9, 7))

for algo_name, metrics in results["algorithms"].items():
    plt.plot(np.maximum(metrics["cum_regret"], 1e-9), label=algo_name)

plt.yscale("log")
plt.xlabel("Round t")
plt.ylabel("Cumulative Regret (log)")
plt.title(f"{exp_name}: Regret Comparison")
plt.legend()
plt.grid(True)
plt.savefig(exp_results_dir / "regret_comparison.png")
plt.close()


plt.figure(figsize=(9, 7))

for algo_name, metrics in results["algorithms"].items():
    plt.plot(np.maximum(metrics["cum_regret_vs_time"], 1e-9), label=algo_name)

plt.yscale("log")
plt.xlabel("Round t")
plt.ylabel("Regret / Second (log)")
plt.title(f"{exp_name}: Regret vs Time")
plt.legend()
plt.grid(True)
plt.savefig(exp_results_dir / "regret_vs_time_comparison.png")
plt.close()

print("Plots saved.")





