import hydra
from omegaconf import DictConfig
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import sys
import os
import csv

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.envs.hypergrid import HyperGridEnv
from src.agents.gflownet import GFlowNetAgent
from src.agents.mcmc import MCMCAgent
from src.utils.metrics import count_visited_modes


def save_log(log_file, data):
    """Appends a dictionary of metrics to a CSV file."""
    file_exists = os.path.isfile(log_file)
    with open(log_file, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(data)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    print(f"🚀 Experiment: {cfg.agent.name} | Dim: {cfg.env.ndim} | R0: {cfg.env.R0}")

    # 1. Setup Environment
    env = HyperGridEnv(
        ndim=cfg.env.ndim,
        size=cfg.env.size,
        R0=cfg.env.R0,
        R_peak=cfg.env.R_peak,
        device=cfg.device,
    )

    # Log file Setup
    loss_tag = cfg.agent.loss_type if cfg.agent.name == "gflownet" else "std"
    log_filename = (
        f"results/{cfg.agent.name}_{loss_tag}_dim{cfg.env.ndim}_R0{cfg.env.R0}.csv"
    )
    os.makedirs("results", exist_ok=True)
    if os.path.exists(log_filename):
        os.remove(log_filename)  # Clean start

    # 2. Setup Agent
    if cfg.agent.name == "gflownet":
        agent = GFlowNetAgent(
            env, hidden_dim=cfg.agent.hidden_dim, lr=cfg.agent.lr, device=cfg.device
        )

        pbar = tqdm(range(cfg.experiment.n_iterations))
        for step in pbar:
            # --- Training ---
            loss, avg_r = agent.train_step(batch_size=cfg.experiment.batch_size)

            # --- Evaluation (Periodic) ---
            if step % cfg.experiment.check_interval == 0:
                # Generate pure samples for evaluation
                eval_samples = agent.sample(n_samples=2048)
                n_found, n_total = count_visited_modes(eval_samples, env)

                # Log metrics
                metrics = {
                    "step": step,
                    "loss": loss,
                    "avg_reward": avg_r,
                    "modes_found": n_found,
                    "total_modes": n_total,
                    "modes_ratio": n_found / n_total,
                }
                save_log(log_filename, metrics)

                # Update Progress Bar
                pbar.set_description(f"Loss: {loss:.2f} | Modes: {n_found}/{n_total}")

    elif cfg.agent.name == "mcmc":
        # Check Interval for MCMC means "How often we verify coverage"
        agent = MCMCAgent(env, batch_size=cfg.experiment.batch_size)

        pbar = tqdm(range(cfg.experiment.n_iterations))

        # We collect samples over time to see cumulative coverage
        # Or we can just look at the current batch state (Instantaneous coverage)
        # For MCMC, looking at "Current Batch" is similar to "Parallel Chains coverage"

        for step in pbar:
            # Step the chains
            current_states = agent.step()

            if step % cfg.experiment.check_interval == 0:
                # Evaluation: Check how many modes are covered by the CURRENT states of the chains
                n_found, n_total = count_visited_modes(current_states, env)

                metrics = {
                    "step": step,
                    "loss": 0.0,  # MCMC has no loss
                    "avg_reward": agent.current_rewards.mean().item(),
                    "modes_found": n_found,
                    "total_modes": n_total,
                    "modes_ratio": n_found / n_total,
                }
                save_log(log_filename, metrics)

                pbar.set_description(f"MCMC | Modes: {n_found}/{n_total}")

    print(f"✅ Experiment Finished. Results saved to {log_filename}")


if __name__ == "__main__":
    main()
