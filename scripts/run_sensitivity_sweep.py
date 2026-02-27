import sys
import os
import torch
import pandas as pd
from tqdm import tqdm
import time

# افزودن مسیر سورس کد
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.envs.hypergrid import HyperGridEnv
from src.agents.gflownet import GFlowNetAgent
from src.agents.mcmc import MCMCAgent
from src.utils.metrics import count_visited_modes


def run_single_experiment(ndim, r0, agent_name, loss_type, batch_size, n_iter, device):
    """یک آزمایش کامل را اجرا می‌کند و نتیجه نهایی را برمی‌گرداند."""

    # 1. ساخت محیط
    env = HyperGridEnv(ndim=ndim, size=8, R0=r0, device=device)
    total_modes = len(env.corners)  # تعداد کل مدهای مورد انتظار (مثلا 16)

    # 2. ساخت ایجنت
    if agent_name == "gflownet":
        agent = GFlowNetAgent(
            env,
            hidden_dim=512,
            lr=0.001,
            loss_type=loss_type,
            total_steps=n_iter,
            device=device,
        )
    elif agent_name == "mcmc":
        agent = MCMCAgent(env, batch_size=batch_size)

    # متغیرها برای نمایش در نوار
    current_modes = 0
    current_loss = 0.0
    current_reward = 0.0

    # 3. حلقه آموزش با نوار پیشرفت هوشمند
    pbar = tqdm(
        range(n_iter), desc=f"   🚀 {agent_name} ({loss_type}) R0={r0}", leave=False
    )

    for i in pbar:
        # --- گام آموزش/حرکت ---
        if agent_name == "gflownet":
            loss, avg_r = agent.train_step(batch_size=batch_size)
            current_loss = loss
            current_reward = avg_r
        else:
            agent.step()
            current_reward = agent.current_rewards.mean().item()
            current_loss = 0.0  # MCMC لاس ندارد

        # --- گام ارزیابی (هر 50 قدم یک‌بار) ---
        # این کار باعث میشه نوار آپدیت بشه ولی سرعت خیلی کم نشه
        if i % 50 == 0:
            if agent_name == "gflownet":
                # یک نمونه‌گیری سریع برای تست پوشش مدها
                with torch.no_grad():
                    # تعداد سمپل کمتر برای سرعت بیشتر در مانیتورینگ
                    monitor_samples = agent.sample(n_samples=1024)
                    current_modes, _ = count_visited_modes(monitor_samples, env)
            else:
                # برای MCMC از وضعیت فعلی زنجیره‌ها استفاده می‌کنیم
                current_modes, _ = count_visited_modes(agent.current_states, env)

            # بروزرسانی اطلاعات نوار
            pbar.set_postfix(
                {
                    "L": f"{current_loss:.2f}",  # Loss
                    "R": f"{current_reward:.2f}",  # Reward
                    "Modes": f"{current_modes}/{total_modes}",  # Modes Found
                }
            )

    # 4. ارزیابی نهایی دقیق (با تعداد نمونه بالا)
    if agent_name == "gflownet":
        final_samples = agent.sample(n_samples=2048)
    else:
        final_samples = agent.current_states

    n_found, n_total = count_visited_modes(final_samples, env)

    return n_found, n_total


def main():
    # --- تنظیمات تست ---
    DIM = 4

    # لیست سختی‌ها (دره‌ها)
    R0_VALUES = [0.1, 0.05, 0.01, 0.005, 0.001, 0.0001]

    METHODS = [
        {"name": "gflownet", "loss": "TB"},
        {"name": "gflownet", "loss": "DB"},
        {"name": "mcmc", "loss": "N/A"},
    ]

    summary_file = "results/sensitivity_summary.csv"
    os.makedirs("results", exist_ok=True)
    results = []

    print(f"🧪 Starting Sensitivity Sweep on {len(R0_VALUES)} valley depths...")
    print(f"📊 Live metrics: L=Loss, R=AvgReward, Modes=Found/Total\n")

    for r0 in R0_VALUES:
        print(f"🌊 Testing Valley Depth R0 = {r0}")
        print("-" * 60)

        for method in METHODS:
            try:
                found, total = run_single_experiment(
                    ndim=DIM,
                    r0=r0,
                    agent_name=method["name"],
                    loss_type=method["loss"],
                    batch_size=2048,
                    n_iter=3000,
                    device="cuda",
                )

                # چاپ نتیجه نهایی هر آزمایش با تیک سبز
                print(
                    f"   ✅ Finished: {method['name']}-{method['loss']} -> Modes: {found}/{total}"
                )

                results.append(
                    {
                        "R0": r0,
                        "Agent": method["name"],
                        "LossType": method["loss"],
                        "ModesFound": found,
                        "TotalModes": total,
                        "Ratio": found / total,
                    }
                )

            except Exception as e:
                print(f"   ❌ Error: {e}")
                # import traceback
                # traceback.print_exc()

        print("-" * 60 + "\n")

    # ذخیره فایل نهایی
    df = pd.DataFrame(results)
    df.to_csv(summary_file, index=False)
    print(f"\n📋 Full Summary saved to {summary_file}")
    print(df)


if __name__ == "__main__":
    main()
