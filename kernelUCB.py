import numpy as np
from tqdm import tqdm 


class KernelUCB:
    def __init__(self, K, kernel='rbf', gamma=1.0, lam=1e-3, beta=1.0):
        self.K = K
        self.kernel = kernel
        self.gamma = gamma
        self.lam = lam
        self.beta = beta

        self.X_hist = [[] for _ in range(K)]
        self.Y_hist = [[] for _ in range(K)]
    
    def _rbf_kernel(self, X1, X2):
        sq_dist = np.sum(X1**2, axis=1).reshape(-1,1) + np.sum(X2**2, axis=1) - 2 * (X1 @ X2.T)
        return np.exp(-self.gamma * sq_dist)
    
    def select_action(self, x):
        ucb_values = []
        x_row = x.reshape(1, -1)
        for a in range(self.K):
            if len(self.X_hist[a]) == 0:
                ucb_values.append(np.inf)
                continue
            X_a = np.vstack(self.X_hist[a])
            Y_a = np.array(self.Y_hist[a])
            
            K_mat = self._rbf_kernel(X_a, X_a) + self.lam * np.eye(len(X_a))
            k_vec = self._rbf_kernel(X_a, x_row).flatten()
            
            alpha = np.linalg.solve(K_mat, Y_a)
            mu = k_vec @ alpha

            sigma = np.sqrt(self.beta * (1 - k_vec @ np.linalg.solve(K_mat, k_vec)))
            
            ucb_values.append(mu + sigma)
        
        return np.argmax(ucb_values)
    
    def update(self, x, a, y):
        self.X_hist[a].append(x)
        self.Y_hist[a].append(y)

def run_kernel_ucb(X, Y, gamma=1.0, lam=1e-3, beta=1.0):
    T, d = X.shape
    K = Y.shape[1]
    ku = KernelUCB(K, gamma=gamma, lam=lam, beta=beta)

    regret = np.zeros(T)
    cum_regret = np.zeros(T)

    for t in tqdm(range(T), desc="KernelUCB", unit="step"):
        x_t = X[t]
        a_t = ku.select_action(x_t)
        a_star = np.argmax(Y[t])
        regret[t] = Y[t, a_star] - Y[t, a_t]
        cum_regret[t] = regret[:t + 1].sum()
        ku.update(x_t, a_t, Y[t, a_t])

    return cum_regret
