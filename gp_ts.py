import numpy as np
from tqdm import tqdm 


class GP_TS:
    def __init__(self, K, gamma=1.0, sigma_noise=0.1):
        self.K = K
        self.gamma = gamma
        self.sigma_noise = sigma_noise

        self.X_hist = [[] for _ in range(K)]
        self.Y_hist = [[] for _ in range(K)]
    
    def _rbf_kernel(self, X1, X2):
        sq_dist = np.sum(X1**2, axis=1).reshape(-1,1) + np.sum(X2**2, axis=1) - 2 * (X1 @ X2.T)
        return np.exp(-self.gamma * sq_dist)
    
    def select_action(self, x):
        x_row = x.reshape(1, -1)
        samples = []
        for a in range(self.K):
            if len(self.X_hist[a]) == 0:
                samples.append(np.inf)
                continue
            X_a = np.vstack(self.X_hist[a])
            Y_a = np.array(self.Y_hist[a])
            
            K_mat = self._rbf_kernel(X_a, X_a) + self.sigma_noise**2 * np.eye(len(X_a))
            k_star = self._rbf_kernel(X_a, x_row).flatten()

            K_inv = np.linalg.inv(K_mat)
            mu = k_star @ K_inv @ Y_a
            cov = 1 - k_star @ K_inv @ k_star

            f_sample = np.random.normal(mu, np.sqrt(cov))
            samples.append(f_sample)
        
        return np.argmax(samples)
    
    def update(self, x, a, y):
        self.X_hist[a].append(x)
        self.Y_hist[a].append(y)

def run_gp_ts(X, Y, gamma=1.0, sigma_noise=0.1):
    T, d = X.shape
    K = Y.shape[1]
    gp_ts = GP_TS(K, gamma=gamma, sigma_noise=sigma_noise)

    regret = np.zeros(T)
    cum_regret = np.zeros(T)

    for t in tqdm(range(T), desc="GP-TS", unit="step"):
        x_t = X[t]
        a_t = gp_ts.select_action(x_t)
        a_star = np.argmax(Y[t])
        regret[t] = Y[t, a_star] - Y[t, a_t]
        cum_regret[t] = regret[:t + 1].sum()
        gp_ts.update(x_t, a_t, Y[t, a_t])

    return cum_regret
