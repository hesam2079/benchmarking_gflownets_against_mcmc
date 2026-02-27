import torch
import itertools
import numpy as np

class HyperGridEnv:
    """
    Fully Vectorized GPU-based HyperGrid Environment.
    
    Performance Note:
        Unlike the CPU version, this class processes 'batch_size' states simultaneously 
        using PyTorch tensors on the CUDA device. No CPU-GPU data transfer overhead.
    """
    
    def __init__(self, ndim=2, size=8, R0=0.001, R_peak=5.0, peak_sigma=1.0, device="cuda"):
        self.ndim = ndim
        self.size = size
        self.n_actions = ndim + 1
        self.device = device
        
        self.R0 = R0
        self.R_peak = R_peak
        self.peak_sigma = peak_sigma
        
        # --- Corners on GPU ---
        # Generate corners on CPU once, then move to GPU memory
        corners = list(itertools.product([0, size-1], repeat=ndim))
        # Shape: (Num_Corners, N_Dim)
        self.corners = torch.tensor(corners, device=device, dtype=torch.float32)

    def reset(self, batch_size):
        """
        Returns a batch of starting states on the GPU.
        Shape: (Batch_Size, N_Dim)
        """
        return torch.zeros((batch_size, self.ndim), device=self.device, dtype=torch.long)

    def step(self, states, actions):
        """
        Vectorized Step Function.
        
        Args:
            states: (Batch_Size, N_Dim) LongTensor
            actions: (Batch_Size,) LongTensor
            
        Returns:
            next_states: (Batch_Size, N_Dim) Updated states
            done: (Batch_Size,) BoolTensor (True if terminated)
            valid: (Batch_Size,) BoolTensor (False if hit wall)
        """
        batch_size = states.shape[0]
        
        # 1. Identify Terminal Actions
        # Action == ndim means "Terminate"
        done = (actions == self.ndim)
        
        # 2. Identify Move Actions
        # We need to update states where action < ndim
        move_mask = ~done
        
        next_states = states.clone()
        
        # Only process moves for active agents
        if move_mask.any():
            # Get dimensions to move: actions[move_mask] gives the dimension index (0..ndim-1)
            active_actions = actions[move_mask]
            
            # Create a one-hot like update or scatter add
            # But simpler: we iterate dims since ndim is small (e.g., 4 or 8)
            # This is faster than generic scatter for small dims
            for d in range(self.ndim):
                # Find indices where the action is exactly dimension 'd'
                # AND it was a move action
                is_dim_d = (actions == d)
                
                if is_dim_d.any():
                    # Increment that dimension
                    next_states[is_dim_d, d] += 1
        
        # 3. Check Walls (Boundary Condition)
        # Any state component >= size is invalid
        # We revert invalid moves to previous state (Self-loop)
        invalid_mask = (next_states >= self.size).any(dim=1)
        
        # Revert invalid moves
        # If invalid, next_state becomes old state
        next_states[invalid_mask] = states[invalid_mask]
        
        # 'valid' implies the move was physically possible (didn't hit wall)
        # Hitting a wall is not 'done', but it's a wasted step.
        valid = ~invalid_mask
        
        return next_states, done, valid

    def get_reward(self, states):
        """
        Fully Vectorized Reward Calculation.
        Input: (Batch_Size, N_Dim)
        Output: (Batch_Size,) Rewards
        """
        # Broadcasting logic:
        # States:  (Batch, 1, Dim)
        # Corners: (1, Corners, Dim)
        # Result:  (Batch, Corners, Dim)
        
        s = states.float().unsqueeze(1)
        c = self.corners.unsqueeze(0)
        
        # Squared Euclidean Distance: Sum over Dim axis
        dists_sq = torch.sum((s - c)**2, dim=2) # Shape: (Batch, Corners)
        
        # Gaussian Kernel
        rewards_per_mode = self.R_peak * torch.exp(-dists_sq / self.peak_sigma)
        
        # Sum over all modes + Base Reward
        total_rewards = self.R0 + torch.sum(rewards_per_mode, dim=1)
        
        return total_rewards

    def get_log_pb(self, states, prev_states):
        """
        Vectorized Backward Probability.
        P_B(s|s') = 1 / Num_Parents(s')
        """
        # Num parents = Number of dimensions where coordinate > 0
        # Shape: (Batch, Dim)
        parents_counts = (states > 0).sum(dim=1).float()
        
        # Avoid log(0) for origin (though origin shouldn't be reached backwards usually)
        parents_counts = torch.clamp(parents_counts, min=1.0)
        
        return torch.log(1.0 / parents_counts)
