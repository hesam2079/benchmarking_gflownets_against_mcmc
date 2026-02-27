import sys
import os
import torch
import pandas as pd
from tqdm import tqdm
import time
import uuid

# افزودن مسیر سورس کد
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.envs.hypergrid import HyperGridEnv
from src.agents.gflownet import GFlowNetAgent
from src.agents.mcmc import MCMCAgent
from src.utils.metrics import count_visited_modes


def run_benchmarks():
    # ==========================================
    # 1. تنظیمات آزمایش (Configuration)
    # ==========================================
    DIMS = [2, 4, 8]
    R0_VALUES = [0.1, 0.01, 0.001]
    METHODS = [
        {"name": "gflownet", "loss": "TB"},
        {"name": "gflownet", "loss": "DB"},
        {"name": "gflownet", "loss": "FM"},
        {"name": "mcmc", "loss": "N/A"},
    ]

    BATCH_SIZE = 2048
    N_ITER = 3000
    LOG_INTERVAL = 50
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    summary_results = []
    dynamics_results = []

    total_experiments = len(DIMS) * len(R0_VALUES) * len(METHODS)

    print(f"🚀 Starting Benchmark Suite: {total_experiments} Total Experiments")
    print(f"   Device: {DEVICE}")
    print("=" * 70)

    # ==========================================
    # 2. حلقه اصلی (Outer Loop: Experiments)
    # ==========================================
    # نوار پیشرفت کلی (موقعیت: خط بالا)
    pbar_main = tqdm(total=total_experiments, desc="Total Progress", position=0)

    for ndim in DIMS:
        for r0 in R0_VALUES:
            for method in METHODS:
                exp_id = str(uuid.uuid4())[:8]
                agent_name = method["name"]
                loss_type = method["loss"]
                label = f"{agent_name}_{loss_type}"  # e.g., gflownet_TB

                # تنظیمات محیط و ایجنت
                env = HyperGridEnv(ndim=ndim, size=8, R0=r0, device=DEVICE)
                total_modes_count = len(env.corners)

                if agent_name == "gflownet":
                    agent = GFlowNetAgent(
                        env,
                        hidden_dim=512,
                        lr=0.001,
                        loss_type=loss_type,
                        total_steps=N_ITER,
                        device=DEVICE,
                    )
                else:
                    agent = MCMCAgent(env, batch_size=BATCH_SIZE)

                start_time = time.time()

                # متغیرهای نمایشی برای نوار وضعیت
                current_loss = 0.0
                current_reward = 0.0
                current_modes = 0

                # ==========================================
                # 3. حلقه داخلی (Inner Loop: Training Steps)
                # ==========================================
                # نوار پیشرفت یادگیری (موقعیت: خط پایین، بعد از تمام شدن پاک میشه leave=False)
                desc_str = f"Current: Dim={ndim} R0={r0} [{label}]"
                pbar_step = tqdm(range(N_ITER), desc=desc_str, position=1, leave=False)

                for step in pbar_step:
                    # --- گام اجرا ---
                    if agent_name == "gflownet":
                        loss_val, reward_val = agent.train_step(batch_size=BATCH_SIZE)
                        current_loss = loss_val
                        current_reward = reward_val
                    else:
                        agent.step()
                        current_reward = agent.current_rewards.mean().item()
                        current_loss = 0.0

                    # --- گام لاگ کردن و آپدیت نمایش ---
                    if step % LOG_INTERVAL == 0 or step == N_ITER - 1:
                        # نمونه‌گیری برای شمارش مدها
                        if agent_name == "gflownet":
                            with torch.no_grad():
                                # سمپل کمتر برای سرعت مانیتورینگ
                                samples = agent.sample(n_samples=1024)
                                modes_found, _ = count_visited_modes(samples, env)
                        else:
                            modes_found, _ = count_visited_modes(
                                agent.current_states, env
                            )

                        current_modes = modes_found

                        # ذخیره در لیست دینامیک
                        elapsed = time.time() - start_time
                        dynamics_results.append(
                            {
                                "ExpID": exp_id,
                                "Dim": ndim,
                                "R0": r0,
                                "Method": label,
                                "Step": step,
                                "Time": elapsed,
                                "Loss": current_loss,
                                "AvgReward": current_reward,
                                "ModesFound": modes_found,
                                "ModesRatio": modes_found / total_modes_count,
                            }
                        )

                        # *** آپدیت نوار ابزار با اطلاعات زنده ***
                        pbar_step.set_postfix(
                            {
                                "L": f"{current_loss:.2f}",
                                "R": f"{current_reward:.2f}",
                                "Modes": f"{current_modes}/{total_modes_count}",
                            }
                        )

                # ==========================================
                # 4. ذخیره نهایی آزمایش
                # ==========================================
                if agent_name == "gflownet":
                    final_samples = agent.sample(n_samples=4096)
                else:
                    final_samples = agent.current_states

                final_found, _ = count_visited_modes(final_samples, env)

                summary_results.append(
                    {
                        "ExpID": exp_id,
                        "Dim": ndim,
                        "R0": r0,
                        "Method": label,
                        "FinalModesFound": final_found,
                        "TotalModes": total_modes_count,
                        "FinalRatio": final_found / total_modes_count,
                        "TotalTime": time.time() - start_time,
                    }
                )

                # آپدیت نوار کلی
                pbar_main.update(1)

                # ذخیره موقت
                if len(summary_results) % 5 == 0:
                    pd.DataFrame(summary_results).to_csv(
                        "results/benchmark_summary_partial.csv", index=False
                    )

    pbar_main.close()

    # ذخیره نهایی
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(summary_results).to_csv(
        "results/final_benchmark_summary.csv", index=False
    )
    pd.DataFrame(dynamics_results).to_csv(
        "results/final_benchmark_dynamics.csv", index=False
    )

    print("\n✅ All Benchmarks Completed Successfully!")


if __name__ == "__main__":
    run_benchmarks()
