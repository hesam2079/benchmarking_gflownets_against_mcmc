import torch
import numpy as np
from collections import Counter
from typing import List, Tuple, Dict


def get_empirical_dist(
    samples: torch.Tensor, env_size: int, ndim: int
) -> Dict[Tuple[int], float]:
    """
    Converts a batch of samples into an empirical probability distribution.

    Args:
        samples: (Batch_Size, N_dim) Tensor of sampled states.

    Returns:
        prob_dist: Dictionary mapping state tuple -> probability (frequency).
    """
    # Convert tensor to list of tuples for hashing
    samples_list = [tuple(x.cpu().numpy().tolist()) for x in samples]
    total_samples = len(samples_list)

    counts = Counter(samples_list)

    prob_dist = {s: count / total_samples for s, count in counts.items()}
    return prob_dist


def compute_l1_error(agent, env, n_samples=100000):
    """
    Computes L1 Distance (Total Variation Distance) between learned and true distribution.

    L1 = Sum | P_learned(x) - P_true(x) |

    WARNING: Only feasible for LOW dimensions (e.g., ndim <= 5) where we can
    enumerate all states to calculate P_true.
    """
    if env.ndim > 5:
        print(
            f"⚠️ Warning: L1 Error calculation skipped for High Dim ({env.ndim}). Too expensive."
        )
        return -1.0

    # 1. Get True Distribution (Ground Truth)
    # We need to iterate over ALL states to get Z
    all_states_tensor = torch.tensor(
        env.all_states, device=env.device
    )  # Assume env has this cached
    true_rewards = env.get_reward(all_states_tensor)
    Z_true = true_rewards.sum()
    p_true = (true_rewards / Z_true).cpu().numpy()

    # 2. Get Empirical Distribution from Agent
    # Generate a massive batch of samples
    if hasattr(agent, "sample"):  # If GFN
        samples = agent.sample(n_samples)
    else:  # If MCMC
        # MCMC sampling logic needs to be handled externally or added here
        return -1.0

    # Convert samples to counts over all_states indices
    # This requires mapping state -> index.
    # For speed in paper, we often stick to 'Modes Found' for high dim.
    # Implementing Exact L1 efficiently requires some indexing tricks:

    # Flatten states to 1D index: x_0 + x_1*size + x_2*size^2 ...
    powers = torch.tensor([env.size**i for i in range(env.ndim)], device=env.device)

    sample_indices = (samples * powers).sum(dim=1)

    # Count frequencies
    hist = torch.bincount(sample_indices, minlength=len(p_true)).float()
    p_empirical = (hist / hist.sum()).cpu().numpy()

    # 3. Calculate L1
    l1 = np.sum(np.abs(p_true - p_empirical))
    return l1


def count_visited_modes(samples: torch.Tensor, env) -> Tuple[int, int]:
    """
    Checks how many unique 'Modes' (Corners) were visited in the batch of samples.

    Args:
        samples: (Batch, N_dim)
        env: The environment (contains 'corners' tensor)

    Returns:
        n_found: Number of unique modes found.
        total_modes: Total number of modes in the environment (2^ndim).
    """
    # samples: (B, D), corners: (K, D)
    # We want to check if any sample matches any corner.

    # Brute-force approach (Vectorized):
    # Expand dims to compare all against all?
    # Memory expensive if batch is large.
    # Better: Convert samples to set, convert corners to set, find intersection.

    samples_set = set([tuple(x.cpu().numpy().tolist()) for x in samples])
    corners_set = set([tuple(x.cpu().numpy().tolist()) for x in env.corners])

    found_modes = samples_set.intersection(corners_set)

    return len(found_modes), len(corners_set)
