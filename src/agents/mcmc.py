import torch
import numpy as np


class MCMCAgent:
    """
    Vectorized Metropolis-Hastings MCMC Agent (GPU Enabled).

    This agent runs 'batch_size' parallel Markov Chains on the GPU.
    This ensures a fair comparison with GFlowNet which also generates
    samples in batches.
    """

    def __init__(self, env, batch_size=1024):
        self.env = env
        self.batch_size = batch_size
        self.device = env.device

        # Initialize all chains at the origin (or random valid states)
        self.current_states = self.env.reset(batch_size)
        self.current_rewards = self.env.get_reward(self.current_states)

        # Statistics
        self.accepted_count = torch.zeros(batch_size, device=self.device)
        self.total_steps = 0

    def step(self):
        """
        Performs one parallel step for all chains.
        Returns: The current states of all chains (Batch, Dim).
        """
        self.total_steps += 1

        # --- 1. Propose New States (Parallel Random Walk) ---
        # Select a random dimension for each chain to modify
        # shape: (Batch,) with values 0 to ndim-1
        dims_to_change = torch.randint(
            0, self.env.ndim, (self.batch_size,), device=self.device
        )

        # Select direction: -1 or +1
        # generate 0 or 1, then map: 0->-1, 1->+1
        dirs = torch.randint(0, 2, (self.batch_size,), device=self.device) * 2 - 1

        # Create candidate states
        proposals = self.current_states.clone()

        # Apply changes using scatter or indexing
        # rows: 0..batch, cols: dims_to_change
        rows = torch.arange(self.batch_size, device=self.device)
        proposals[rows, dims_to_change] += dirs

        # --- 2. Check Validity (Walls) ---
        # If any component < 0 or >= size, the proposal is invalid.
        # In MCMC, invalid proposal means rejection (stay in old state).
        invalid_mask = (proposals < 0).any(dim=1) | (proposals >= self.env.size).any(
            dim=1
        )

        # --- 3. Calculate Acceptance Ratio ---
        # Get rewards for proposals (only calculate for valid ones to save compute,
        # but simpler to calc all and mask)
        proposal_rewards = self.env.get_reward(proposals)

        # Ratio A = R(x') / R(x)
        # Avoid division by zero issues (rewards are usually > 0 due to R0)
        ratios = proposal_rewards / self.current_rewards

        # Acceptance probability: min(1, ratio)
        accept_probs = torch.clamp(ratios, max=1.0)

        # Zero out probs for invalid moves
        accept_probs[invalid_mask] = 0.0

        # --- 4. Accept / Reject Step ---
        random_u = torch.rand(self.batch_size, device=self.device)
        accepted = random_u < accept_probs

        # Update states where accepted
        self.current_states[accepted] = proposals[accepted]
        self.current_rewards[accepted] = proposal_rewards[accepted]

        self.accepted_count[accepted] += 1

        return self.current_states.clone()
