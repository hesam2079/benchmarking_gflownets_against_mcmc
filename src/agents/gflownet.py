import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import copy
import numpy as np


# ============================================================================
# 1. Neural Network Architecture
# ============================================================================
class GFNArchitecture(nn.Module):
    """
    Unified Neural Architecture for GFlowNet.

    To ensure a fair comparison between TB, DB, and FM, we use a 'Shared Backbone'
    architecture. This ensures that differences in performance are due to the
    Objective Function, not the model capacity.

    Structure:
    - Backbone: Extract features from state coordinates.
    - Actor Head: Predicts policy logits P_F(a|s).
    - Flow Head: Predicts scalar log-flow log F(s) (Used for DB/FM).
    """

    def __init__(self, state_dim, n_actions, hidden_dim=512, loss_type="TB"):
        super().__init__()

        # 1. Feature Extractor (Shared)
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
        )

        # 2. Policy Head (P_F) - Required for all methods
        self.actor_head = nn.Linear(hidden_dim, n_actions)

        # 3. Flow Head (log F) - Required for DB and FM
        # Not used in TB (TB uses a global scalar Z)
        if loss_type in ["DB", "FM"]:
            self.flow_head = nn.Linear(hidden_dim, 1)
        else:
            self.flow_head = None

        # 4. Global Z - Only for TB
        if loss_type == "TB":
            self.logZ = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_parameter("logZ", None)

    def forward_policy(self, x):
        """Returns logits for P_F(a|s). Input x should be normalized."""
        features = self.backbone(x)
        return self.actor_head(features)

    def forward_flow(self, x):
        """Returns scalar log F(s). Input x should be normalized."""
        if self.flow_head is None:
            raise RuntimeError(
                "Flow head called but not initialized (Check loss_type)."
            )
        features = self.backbone(x)
        return self.flow_head(features).squeeze(-1)


# ============================================================================
# 2. Universal GFlowNet Agent
# ============================================================================
class GFlowNetAgent:
    """
    Agent capable of training with Trajectory Balance (TB), Detailed Balance (DB),
    or Flow Matching (FM).
    """

    def __init__(
        self,
        env,
        hidden_dim=512,
        lr=1e-3,
        loss_type="TB",
        total_steps=5000,
        device="cuda",
    ):
        self.env = env
        self.device = device
        self.loss_type = loss_type.upper()
        self.n_actions = env.n_actions
        self.state_dim = env.ndim

        # Initialize Main Model
        self.model = GFNArchitecture(
            self.state_dim, self.n_actions, hidden_dim, self.loss_type
        ).to(device)

        # Initialize Target Model (Crucial for DB & FM stability)
        # We use this to bootstrap targets, preventing feedback loops.
        if self.loss_type in ["DB", "FM"]:
            self.target_model = copy.deepcopy(self.model)
            self.target_model.eval()  # Target net is never trained directly
        else:
            self.target_model = None

        # Optimizer
        self.opt = optim.Adam(self.model.parameters(), lr=lr)

        # Learning Rate Scheduler (Cosine Decay)
        # Helps convergence in the final stages
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=total_steps, eta_min=1e-5
        )

    def update_target(self, tau=0.005):
        """
        Polyak Averaging (Soft Update) for Target Network.
        theta' = tau * theta + (1 - tau) * theta'
        """
        if self.target_model is None:
            return
        with torch.no_grad():
            for param, target_param in zip(
                self.model.parameters(), self.target_model.parameters()
            ):
                target_param.data.mul_(1 - tau)
                target_param.data.add_(tau * param.data)

    def train_step(self, batch_size=1024):
        """
        Executes one training iteration.
        1. Sample trajectories (Interaction).
        2. Compute Loss (TB/DB/FM).
        3. Backpropagation.
        """
        self.model.train()
        self.opt.zero_grad()

        # --- 1. Data Collection Phase ---
        # We collect trajectories batch-wise.
        states = self.env.reset(batch_size)
        active_mask = torch.ones(batch_size, dtype=torch.bool, device=self.device)

        # Storage for loss calculation
        trajectory_data = []  # List of transition dictionaries

        # Accumulators for TB (Computed Online for efficiency)
        if self.loss_type == "TB":
            tb_log_pf = torch.zeros(batch_size, device=self.device)
            tb_log_pb = torch.zeros(batch_size, device=self.device)

        final_states = torch.zeros_like(states)
        max_steps = self.env.size * self.env.ndim * 3  # Safety margin

        for _ in range(max_steps):
            if not active_mask.any():
                break

            # Normalize states for Neural Net [0, size] -> [0, 1]
            norm_states = states.float() / self.env.size

            # Get Policy and Sample Action
            logits = self.model.forward_policy(norm_states)
            dist = Categorical(logits=logits)
            actions = dist.sample()
            step_log_pf = dist.log_prob(actions)

            # Environment Step
            next_states, done_step, valid_step = self.env.step(states, actions)

            # --- Store Data for DB/FM ---
            if self.loss_type in ["DB", "FM"]:
                trajectory_data.append(
                    {
                        "norm_states": norm_states[active_mask],  # s (normalized)
                        "raw_states": states[active_mask],  # s (raw integer)
                        "actions": actions[active_mask],  # a
                        # s' (normalized) - we compute it here to save memory later
                        "norm_next": next_states.float()[active_mask] / self.env.size,
                        "raw_next": next_states[active_mask],  # s' (raw integer)
                        "log_pf": step_log_pf[active_mask],  # log P_F(a|s)
                        "done": done_step[active_mask],  # Is s' terminal?
                    }
                )

            # --- Accumulate Data for TB ---
            if self.loss_type == "TB":
                # Add Log P_F
                tb_log_pf[active_mask] += step_log_pf[active_mask]

                # If continuing, Add Log P_B
                still_active = active_mask & (~done_step)
                if still_active.any():
                    step_log_pb = self.env.get_log_pb(next_states, states)
                    tb_log_pb[still_active] += step_log_pb[still_active]

            # Update Loop State
            just_finished = active_mask & done_step
            if just_finished.any():
                final_states[just_finished] = states[just_finished]

            states = torch.where(active_mask.unsqueeze(1), next_states, states)
            active_mask = active_mask & (~done_step)

        # --- 2. Loss Computation Phase ---
        rewards = self.env.get_reward(final_states)
        log_rewards = torch.log(rewards).clamp(min=-20.0)
        mean_r = rewards.mean().item()

        if self.loss_type == "TB":
            # TB Loss: (logZ + Sum logPf - logR - Sum logPb)^2
            tb_diff = self.model.logZ + tb_log_pf - log_rewards - tb_log_pb
            loss = (tb_diff**2).mean()

        elif self.loss_type == "DB":
            loss = self._compute_loss_db(trajectory_data)
            self.update_target()  # Soft update target net

        elif self.loss_type == "FM":
            loss = self._compute_loss_fm(trajectory_data)
            self.update_target()

        else:
            raise ValueError(f"Unknown Loss Type: {self.loss_type}")

        # --- 3. Optimization Phase ---
        loss.backward()

        # Gradient Clipping (Essential for stability in GFNs)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)

        self.opt.step()
        self.scheduler.step()

        return loss.item(), mean_r

    # ========================================================================
    #  Detailed Balance (DB) Implementation
    #  Eq: F(s) * P_F(s'|s) = F(s') * P_B(s|s')
    #  Log: log F(s) + log P_F - log F(s') - log P_B = 0
    # ========================================================================
    def _compute_loss_db(self, trajectory_data):
        total_loss = 0
        count = 0

        for batch in trajectory_data:
            # Inputs
            s_norm = batch["norm_states"]
            s_raw = batch["raw_states"]
            s_next_norm = batch["norm_next"]
            s_next_raw = batch["raw_next"]
            log_pf = batch["log_pf"]
            done = batch["done"]

            # 1. LHS: log F(s) (From Main Model)
            log_F_s = self.model.forward_flow(s_norm)

            # 2. RHS: log F(s') (From Target Model)
            with torch.no_grad():
                log_F_next = torch.zeros_like(log_F_s)

                # Case A: s' is Terminal -> F(s') = R(s')
                if done.any():
                    # Note: s_next_raw is the state *at* termination action
                    # In HyperGrid, the state doesn't change on terminate action,
                    # but logically s' is the sink. R is calculated at s.
                    r_done = self.env.get_reward(s_raw[done])
                    log_F_next[done] = torch.log(r_done).clamp(min=-20.0)

                # Case B: s' is non-terminal -> F(s') = TargetNet(s')
                not_done = ~done
                if not_done.any():
                    log_F_next[not_done] = self.target_model.forward_flow(
                        s_next_norm[not_done]
                    )

            # 3. P_B(s|s')
            # Using Environment Logic (Vital for DAGs like Grid)
            log_pb = self.env.get_log_pb(s_next_raw, s_raw)

            # 4. Error
            diff = log_F_s + log_pf - log_F_next - log_pb
            loss = (diff**2).mean()

            total_loss += loss
            count += 1

        return total_loss / (count + 1e-8)

    # ========================================================================
    #  Flow Matching (FM) Implementation
    #  Eq: F(s) = Sum_{s' in children} F(s->s')
    #  Approx: log F(s) - log( Sum_{a} exp(log F(s+a)) )
    # ========================================================================
    def _compute_loss_fm(self, trajectory_data):
        total_loss = 0
        count = 0

        for batch in trajectory_data:
            s_norm = batch["norm_states"]
            s_raw = batch["raw_states"]

            # 1. LHS: log F(s) (Main Model)
            log_F_s = self.model.forward_flow(s_norm)

            # 2. RHS: Log Sum of Outgoing Flows
            # We must iterate over ALL possible actions to compute children flows.

            # List to store log flows of all children
            child_log_flows = []

            # A. Flow to Sink (Terminate Action)
            # F(s -> Terminate) = R(s)
            r = self.env.get_reward(s_raw)
            log_term_flow = torch.log(r).clamp(min=-20.0)
            child_log_flows.append(log_term_flow)

            # B. Flow to Neighbors (Move Actions)
            for dim in range(self.state_dim):
                # Construct candidate next states (s + e_dim)
                next_raw = s_raw.clone()
                next_raw[:, dim] += 1

                # Mask valid moves (within grid boundaries)
                valid_mask = next_raw[:, dim] < self.env.size

                # We need a tensor of size (Batch,) for this child's flow.
                # Initialize with -inf (log(0)) so invalid moves don't contribute to sum.
                current_child_log_f = torch.full(
                    (s_raw.shape[0],), -float("inf"), device=self.device
                )

                if valid_mask.any():
                    valid_next_raw = next_raw[valid_mask]
                    valid_next_norm = valid_next_raw.float() / self.env.size

                    with torch.no_grad():
                        # Flow Matching uses Target Network for RHS to stabilize
                        pred_log_f = self.target_model.forward_flow(valid_next_norm)
                        current_child_log_f[valid_mask] = pred_log_f

                child_log_flows.append(current_child_log_f)

            # 3. LogSumExp
            # stack shape: (Batch, N_Actions)
            stacked_flows = torch.stack(child_log_flows, dim=1)
            log_sum_out = torch.logsumexp(stacked_flows, dim=1)

            # 4. Error
            loss = ((log_F_s - log_sum_out) ** 2).mean()

            total_loss += loss
            count += 1

        return total_loss / (count + 1e-8)

    # ========================================================================
    #  Sampling (Evaluation)
    # ========================================================================
    @torch.no_grad()
    def sample(self, n_samples):
        """Generates samples for evaluation (No gradients)."""
        self.model.eval()
        states = self.env.reset(n_samples)
        active_mask = torch.ones(n_samples, dtype=torch.bool, device=self.device)
        final_states = torch.zeros_like(states)
        max_steps = self.env.size * self.env.ndim * 3

        for _ in range(max_steps):
            if not active_mask.any():
                break

            norm_states = states.float() / self.env.size
            logits = self.model.forward_policy(norm_states)
            dist = Categorical(logits=logits)
            actions = dist.sample()

            next_states, done_step, _ = self.env.step(states, actions)

            just_finished = active_mask & done_step
            if just_finished.any():
                final_states[just_finished] = states[just_finished]

            states = torch.where(active_mask.unsqueeze(1), next_states, states)
            active_mask = active_mask & (~done_step)

        self.model.train()
        return final_states
