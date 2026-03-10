import numpy as np
from tqdm import tqdm 


class LinUCB:
    def __init__(self, d, K, alpha=1.0, lam=1.0):
        self.d = d
        self.K = K
        self.alpha = alpha
        self.lam = lam

        self.A = [np.eye(d) * lam for _ in range(K)]
        self.b = [np.zeros(d) for _ in range(K)]
    
    def select_action(self, x):
        ucb_values = []
        for a in range(self.K):
            A_inv = np.linalg.inv(self.A[a])
            theta_hat = A_inv @ self.b[a]
            p = x @ theta_hat + self.alpha * np.sqrt(x @ A_inv @ x)
            ucb_values.append(p)
        return np.argmax(ucb_values)
    
    def update(self, x, a, y):
        self.A[a] += np.outer(x, x)
        self.b[a] += y * x

def run_linucb(X, Y, alpha=1.0, lam=1.0):
    T, d = X.shape
    K = Y.shape[1]
    linucb = LinUCB(d, K, alpha=alpha, lam=lam)

    regret = np.zeros(T)
    cum_regret = np.zeros(T)

    for t in tqdm(range(T), desc="LinUCB", unit="step"):
        x_t = X[t]
        a_t = linucb.select_action(x_t)
        a_star = np.argmax(Y[t])
        regret[t] = Y[t, a_star] - Y[t, a_t]
        cum_regret[t] = regret[:t + 1].sum()
        linucb.update(x_t, a_t, Y[t, a_t])

    return cum_regret
