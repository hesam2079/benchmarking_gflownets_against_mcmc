import sys
import os
import torch
import pandas as pd
from tqdm import tqdm
import time
import uuid

# Add source path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.envs.hypergrid import HyperGridEnv
from src.agents.gflownet import GFlowNetAgent
from src.agents.mcmc import MCMCAgent
from src.utils.metrics import count_visited_modes

def run_sigma_sweep():
    # ==========================================
    # 1. Configuration
    # ==========================================
    # We fix Dimension and R0 to isolate the effect of Sigma (Peak Sharpness)
    NDIM = 8
    FIXED_R0 = 0.01  # A medium separation
    
    # The variable under test: Peak Variance (Sigma)
    # 2.0 = Very Wide (Easy for MCMC)
    # 1.0 = Wide
    # 0.5 = Moderate
    # 0.1 = Sharp (Standard Benchmark)
    # 0.05 = Needle-like (Very Hard for MCMC)
    SIGMA_VALUES = [2.0, 1.0, 0.5, 0.1, 0.05]
    
    METHODS = [
        {"name": "gflownet", "loss": "TB"},
        {"name": "gflownet", "loss": "DB"},
        {"name": "gflownet", "loss": "FM"},
        {"name": "mcmc", "loss": "N/A"}
    ]
    
    BATCH_SIZE = 2048
    N_ITER = 5000      # Training steps
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    summary_results = []
    
    total_experiments = len(SIGMA_VALUES) * len(METHODS)
    
    print(f"🚀 Starting Sigma Sweep Analysis (Peak Sharpness)")
    print(f"   Sigmas: {SIGMA_VALUES}")
    print(f"   Fixed Dim: {NDIM} | Fixed R0: {FIXED_R0}")
    print("="*70)

    # ==========================================
    # 2. Main Loop
    # ==========================================
    pbar_main = tqdm(total=total_experiments, desc="Total Progress", position=0)
    
    for sigma in SIGMA_VALUES:
        for method in METHODS:
            
            exp_id = str(uuid.uuid4())[:8]
            agent_name = method["name"]
            loss_type = method["loss"]
            label = f"{agent_name}_{loss_type}"
            
            # --- Initialize Environment with Variable Sigma ---
            # NOTE: Ensure HyperGridEnv accepts 'peak_sigma' in __init__
            env = HyperGridEnv(
                ndim=NDIM, 
                size=8, 
                R0=FIXED_R0, 
                peak_sigma=sigma,  # <--- Critical Parameter
                device=DEVICE
            )
            total_modes_count = len(env.corners)
            
            # --- Initialize Agent ---
            if agent_name == "gflownet":
                agent = GFlowNetAgent(
                    env, hidden_dim=512, lr=0.001, 
                    loss_type=loss_type, total_steps=N_ITER, device=DEVICE
                )
            else:
                agent = MCMCAgent(env, batch_size=BATCH_SIZE)
            
            start_time = time.time()
            current_loss = 0.0
            current_reward = 0.0
            current_modes = 0
            
            # --- Inner Training Loop ---
            desc_str = f"Sig={sigma} [{label}]"
            pbar_step = tqdm(range(N_ITER), desc=desc_str, position=1, leave=False)
            
            for step in pbar_step:
                # 1. Step
                if agent_name == "gflownet":
                    loss_val, reward_val = agent.train_step(batch_size=BATCH_SIZE)
                    current_loss = loss_val
                    current_reward = reward_val
                else:
                    agent.step()
                    current_reward = agent.current_rewards.mean().item()
                    current_loss = 0.0
                
                # 2. Monitoring (Every 50 steps)
                if step % 50 == 0 or step == N_ITER - 1:
                    if agent_name == "gflownet":
                        with torch.no_grad():
                            # Quick sample for monitoring
                            samples = agent.sample(n_samples=1024)
                            modes_found, _ = count_visited_modes(samples, env)
                    else:
                        modes_found, _ = count_visited_modes(agent.current_states, env)
                    
                    current_modes = modes_found
                    
                    # Update Inner Bar
                    pbar_step.set_postfix({
                        "L": f"{current_loss:.2f}", 
                        "R": f"{current_reward:.2f}",
                        "Modes": f"{current_modes}/{total_modes_count}"
                    })

            # --- Final Evaluation ---
            if agent_name == "gflownet":
                final_samples = agent.sample(n_samples=4096)
            else:
                final_samples = agent.current_states
            
            final_found, _ = count_visited_modes(final_samples, env)
            
            # Save Results
            summary_results.append({
                "ExpID": exp_id,
                "Sigma": sigma,     # X-Axis for Plot
                "Method": label,    # Hue for Plot
                "FinalModesFound": final_found,
                "TotalModes": total_modes_count,
                "FinalRatio": final_found / total_modes_count,
                "TotalTime": time.time() - start_time
            })
            
            pbar_main.update(1)
            
            # Intermediate Save
            if len(summary_results) % 4 == 0:
                 pd.DataFrame(summary_results).to_csv("results/sigma_sweep_partial.csv", index=False)

    pbar_main.close()
    
    # Final Save
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(summary_results).to_csv("results/final_sigma_sweep.csv", index=False)
    
    print("\n✅ Sigma Sweep Completed!")
    print(f"   📂 Data saved to: results/final_sigma_sweep.csv")

if __name__ == "__main__":
    run_sigma_sweep()
