import numpy as np
import pandas as pd

def pull_success_prob(avg_rate, slots):
    """Return the 1 - ErlangB for Pull success probability

    :param float avg_rate: Average rate pull incoming [queries/frame]
    :param int slots: Number of slots available for pull
    """
    # k = np.arange(0, slots + 1)
    # return 1 - ((avg_rate / factorial(slots)) / np.sum(np.power.outer(avg_rate, k)
    #                                                   / factorial(k), axis=1))
    blocking = np.ones_like(avg_rate)
    for n in range(1, slots + 1):
        blocking = (avg_rate * blocking) / (n + avg_rate * blocking)
    return 1 - blocking

def push_success_prob(avg_rate, slots):
    """Return the Framed Aloha for Push success probability

    :param float avg_rate: Average rate push incoming [packet/frame]
    :param int slots: Number of slots available for push
    """
    if slots == 1:
        return (1 + avg_rate) * np.exp(-avg_rate)
    else:
        return np.exp(-avg_rate) * (1 + slots / (slots - 1) * (np.exp((slots-1) / slots * avg_rate) - 1))

# Geometric formulation
K = np.array([2, 3, 5, 8, 10])
epsilon = 0.99
p_target = 1 - (1-epsilon) ** (1 / K)

# Frame design
F = 101
T = 10 * 1e-3   # frame duration [s]
tau = T / F

# Pull part
Q = np.arange(1, 20)
kw = 4  # number of SUs for WuS
kt = 1  # number of SU for data TX in Mw

# Push part
kc = 1    # Number of SUs involved in the control part for push-based
P = F - Q * (kw + kt) - kc

# Load variables
lambda_vec = np.arange(0, 10000, 1)      # packets/s
avg_rate_push = lambda_vec * T  # Average number of packets generated per frame from the Npush nodes
avg_rate_pull = lambda_vec * T    # Average number of queries generated in a frame

# Simulation variables (just numerical)

# Loop looking for best lambda pull

rate_matrix = np.full((len(lambda_vec), len(lambda_vec)), np.nan)
lambda_pareto = np.full((len(p_target), len(Q), 2), np.nan)

for target, prob in enumerate(p_target):
    print(f'target: {prob:.3f}')
    for j, q in enumerate(Q):
        p = F - q * (kw + kt) - kc

        # Compute feasible rate pull and push
        pull_success = pull_success_prob(avg_rate_push, q)
        push_success = push_success_prob(avg_rate_pull, p)

        pull_idx = (pull_success >= prob).nonzero()[0][-1]
        push_idx = (push_success >= prob).nonzero()[0][-1]

        print(f'\tQ = {q:02d}, x = {lambda_vec[pull_idx]:.2f}, y =  {lambda_vec[push_idx]:.2f}')

        lambda_pareto[target, j, :] = np.array([lambda_vec[pull_idx], lambda_vec[push_idx]])


for target, _ in enumerate(p_target):
    df = pd.DataFrame(lambda_pareto[target])
    df.columns = ['pull', 'push']
    df.insert(0, 'Q', Q * 5)
    df.to_csv(f'lambda_pareto_delay_{K[target]:02d}.csv', index=False)
