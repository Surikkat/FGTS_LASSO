import numpy as np
from tqdm import tqdm
from sklearn.linear_model import Lasso

class FGTS_LASSO:
    def __init__(self, d, K, lasso_alpha=None, lasso_start=100, lasso_period=100,
                 window=500, sigma_noise=0.1, sigma_prior=1.0, seed=None):
        self.d = d
        self.K = K
        self.lasso_alpha = lasso_alpha
        self.lasso_start = lasso_start
        self.lasso_period = lasso_period
        self.window = window
        self.sigma_noise = sigma_noise
        self.sigma_prior = sigma_prior
        self.X_hist = [[] for _ in range(K)]
        self.Y_hist = [[] for _ in range(K)]
        self.t = 0
        self.active_sets = [set(range(d)) for _ in range(K)]
        self.mu = [np.zeros(d) for _ in range(K)]
        self.Sigma = [np.eye(d) * sigma_prior**2 for _ in range(K)]
        self.active_sets_history = [[] for _ in range(K)]

        if seed is not None:
            np.random.seed(seed)

    def select_action(self, x):
        sampled_rewards = []
        for a in range(self.K):
            idx = list(self.active_sets[a])
            if idx:
                Sigma_sub = self.Sigma[a][np.ix_(idx, idx)]
                mu_sub = self.mu[a][idx]
                theta_sample = np.random.multivariate_normal(mu_sub, Sigma_sub)
                sampled_rewards.append(x[idx] @ theta_sample)
            else:
                sampled_rewards.append(0.0)
        return int(np.argmax(sampled_rewards))

    def update(self, x, a, y):
        self.t += 1
        self.X_hist[a].append(x)
        self.Y_hist[a].append(y)

        if len(self.X_hist[a]) > self.window:
            self.X_hist[a] = self.X_hist[a][-self.window:]
            self.Y_hist[a] = self.Y_hist[a][-self.window:]

        if self.t >= self.lasso_start and self.t % self.lasso_period == 0:
            X_a = np.vstack(self.X_hist[a])
            y_a = np.array(self.Y_hist[a])
            alpha = self.lasso_alpha or np.sqrt(np.log(self.d)/max(1, X_a.shape[0]))
            lasso = Lasso(alpha=alpha, fit_intercept=False, max_iter=1000)
            lasso.fit(X_a, y_a)
            self.active_sets[a] = set(np.where(np.abs(lasso.coef_) > 1e-8)[0])

        idx = list(self.active_sets[a])
        if idx:
            X_sub = np.vstack(self.X_hist[a])[:, idx]
            y_vec = np.array(self.Y_hist[a])
            Sigma_inv = np.linalg.inv(self.Sigma[a][np.ix_(idx, idx)])
            Sigma_new = np.linalg.inv(Sigma_inv + (1/self.sigma_noise**2) * X_sub.T @ X_sub)
            mu_new = Sigma_new @ (Sigma_inv @ self.mu[a][idx] + (1/self.sigma_noise**2) * X_sub.T @ y_vec)
            self.mu[a][idx] = mu_new
            self.Sigma[a][np.ix_(idx, idx)] = Sigma_new

        self.active_sets_history[a].append(set(self.active_sets[a]))


def run_fgts_lasso(X, Y, sigma_prior=1.0, sigma_noise=0.1, seed=None):
    T, d = X.shape
    K = Y.shape[1]

    agent = FGTS_LASSO(d=d, K=K, sigma_prior=sigma_prior, sigma_noise=sigma_noise, seed=seed)

    regret = np.zeros(T)
    cum_regret = np.zeros(T)

    for t in tqdm(range(T), desc="FGTS_LASSO", unit="step"):
        x_t = X[t]
        a_t = agent.select_action(x_t)
        a_star = int(np.argmax(Y[t]))
        regret[t] = Y[t, a_star] - Y[t, a_t]
        cum_regret[t] = regret[:t + 1].sum()
        agent.update(x_t, a_t, Y[t, a_t])

    for a in range(K):
        print(f"Action {a}:")
        print(f"  Selected features by FGTS_LASSO: {sorted(agent.active_sets[a])}")

    print(f"Final cumulative regret: {cum_regret[-1]:.4f}")
    return cum_regret, agent