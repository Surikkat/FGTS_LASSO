import numpy as np
import pandas as pd
from tqdm import tqdm 


class FGTS:
    def __init__(self, d, K, sigma_prior=1.0, sigma_noise=0.1, max_active=20):
        self.d = d
        self.K = K
        self.sigma_prior = sigma_prior
        self.sigma_noise = sigma_noise
        
        self.mu = [np.zeros(d) for _ in range(K)]
        self.Sigma = [np.eye(d) * sigma_prior**2 for _ in range(K)]
        self.active_sets = [set(range(d)) for _ in range(K)]
        self.active_sets_history = [[] for _ in range(K)]

        self.max_active = max_active
    
    def select_action(self, x):
        sampled_rewards = []
        for a in range(self.K):
            w_sample = np.random.multivariate_normal(self.mu[a], self.Sigma[a])
            sampled_rewards.append(x @ w_sample)
        return np.argmax(sampled_rewards)
    
    def update(self, x, a, y):
        Sigma_inv = np.linalg.inv(self.Sigma[a])
        Sigma_new = np.linalg.inv(Sigma_inv + (1/self.sigma_noise**2) * np.outer(x, x))
        mu_new = Sigma_new @ (Sigma_inv @ self.mu[a] + (1/self.sigma_noise**2) * y * x)
        self.mu[a] = mu_new
        self.Sigma[a] = Sigma_new

        variances = np.diag(Sigma_new)
        score_blr = np.abs(mu_new) / (np.sqrt(variances) + 1e-12)
        top_idx = np.argsort(score_blr)[::-1][:self.max_active]
        self.active_sets[a] = set(top_idx)

        self.active_sets_history[a].append(set(self.active_sets[a]))

def run_fgts(X, Y):
    T, d = X.shape
    K = Y.shape[1]
    fgts = FGTS(d, K)

    regret = np.zeros(T)
    cum_regret = np.zeros(T)

    for t in tqdm(range(T), desc="FGTS", unit="step"):
        x_t = X[t]
        a_t = fgts.select_action(x_t)
        a_star = np.argmax(Y[t])
        regret[t] = Y[t, a_star] - Y[t, a_t]
        cum_regret[t] = regret[:t + 1].sum()
        fgts.update(x_t, a_t, Y[t, a_t])

    return cum_regret
