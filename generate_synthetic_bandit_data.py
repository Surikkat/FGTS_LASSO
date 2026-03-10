import numpy as np
import pandas as pd
from pathlib import Path


def generate_bandit_data(
    T=5000,
    d=50,
    s=5,
    K=5,
    sigma=0.1,
    seed=None
):
    if seed is not None:
        np.random.seed(seed)

    X = np.random.randn(T, d)

    S_list = [np.random.choice(d, size=s, replace=False) for _ in range(K)]

    W_list = [np.random.choice([-3.0, 3.0], size=s) for _ in range(K)]

    Y = np.zeros((T, K))

    for a in range(K):
        S, W = S_list[a], W_list[a]

        signal = X[:, S] @ W
        noise = sigma * np.random.randn(T)

        Y[:, a] = signal + noise

    return X, Y, S_list, W_list


def save_dataset(d=100, s=5, T=5000, K=5, out_dir="data"):

    exp_dir = Path(out_dir) / f"exp_{d}_{s}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    X, Y, S_list, W_list = generate_bandit_data(
        T=T,
        d=d,
        s=s,
        K=K,
        sigma=0.1,
        seed=42
    )

    pd.DataFrame(X, columns=[f"x{i}" for i in range(d)]).to_csv(exp_dir / "X.csv", index=False)
    pd.DataFrame(Y, columns=[f"a{a}" for a in range(K)]).to_csv(exp_dir / "Y.csv", index=False)

    pd.DataFrame(
        [",".join(map(str, s_list)) for s_list in S_list],
        columns=["active_features"]
    ).to_csv(exp_dir / "S.csv", index=False)

    pd.DataFrame(
        [",".join(map(str, w_list)) for w_list in W_list],
        columns=["weights"]
    ).to_csv(exp_dir / "W.csv", index=False)

    print(f"Dataset saved: d={d}, s={s}, T={T}, K={K}")


if __name__ == "__main__":

    configs = [
        (10, 2)
        (50, 3),
        (100, 5),
        (200, 5),
        (500, 5),

        (100, 2),
        (200, 2),
        (500, 3),

        (50, 5),
    ]

    for d, s in configs:
        save_dataset(d=d, s=s, T=5000, K=5, out_dir="data")




