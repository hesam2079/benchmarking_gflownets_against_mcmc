import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os
import sys

# ==========================================
# 1. تنظیمات استایل (Publication Quality)
# ==========================================
sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['lines.linewidth'] = 2.5
plt.rcParams['lines.markersize'] = 9
plt.rcParams['savefig.bbox'] = 'tight'
plt.rcParams['savefig.dpi'] = 300

# رنگ‌بندی ثابت برای متدها
METHOD_PALETTE = {
    'gflownet_DB': '#E63946',  # قرمز
    'gflownet_TB': '#457B9D',  # آبی
    'gflownet_FM': '#1D3557',  # سرمه‌ای
    'mcmc_N/A':    '#2A9D8F',  # سبز
}

HUE_ORDER = ['gflownet_DB', 'gflownet_TB', 'gflownet_FM', 'mcmc_N/A']

# پوشه خروجی برای ذخیره پلات‌ها
OUTPUT_DIR = "plots"

def find_results_dir():
    """
    تلاش برای پیدا کردن پوشه results در:
    1. ../results (یک پوشه بالاتر - حالت استاندارد پروژه)
    2. ./results (پوشه جاری)
    3. . (همین‌جا)
    """
    # مسیر اجرای اسکریپت
    current_dir = os.getcwd()
    # مسیر اسکریپت (اگر فایل اجرا شود)
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # کاندیداها برای مسیر results
    candidates = [
        os.path.join(script_dir, "..", "results"), # ../results
        os.path.join(current_dir, "results"),      # ./results
        current_dir                                # .
    ]

    for path in candidates:
        if os.path.exists(path) and os.path.isdir(path):
            # چک کنیم آیا فایل‌ها داخلش هستند؟
            if os.path.exists(os.path.join(path, "final_benchmark_summary.csv")):
                print(f"📂 Found results in: {path}")
                return path

    print("❌ Could not find 'results' directory with CSV files!")
    sys.exit(1)

def load_data():
    results_dir = find_results_dir()

    files = {
        "sigma": "final_sigma_sweep.csv",
        "bench": "final_benchmark_summary.csv",
        "dyn": "final_benchmark_dynamics.csv"
    }

    dfs = {}
    for key, filename in files.items():
        path = os.path.join(results_dir, filename)
        if os.path.exists(path):
            dfs[key] = pd.read_csv(path)
        else:
            print(f"⚠️ Warning: {filename} not found in {results_dir}")
            dfs[key] = None

    return dfs["sigma"], dfs["bench"], dfs["dyn"]

# ==========================================
# 2. توابع رسم نمودار
# ==========================================

def plot_sigma_sweep(df):
    if df is None: return
    plt.figure(figsize=(8, 6))

    ax = sns.lineplot(
        data=df,
        x="Sigma",
        y="FinalModesFound",
        hue="Method",
        style="Method",
        palette=METHOD_PALETTE,
        hue_order=HUE_ORDER,
        markers=True, dashes=False
    )

    plt.xscale("log")
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    plt.xlim(max(df["Sigma"])*1.1, min(df["Sigma"])*0.9)

    plt.title("Effect of Reward Peak Sharpness ($\sigma$)", weight='bold', pad=15)
    plt.xlabel(r"Peak Width ($\sigma$) $\leftarrow$ Sharper | Wider $\rightarrow$")
    plt.ylabel("Modes Found (Count)")

    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
    plt.savefig(f"{OUTPUT_DIR}/1_sigma_sensitivity.png")
    print("✅ Plot 1 Saved.")
    plt.close()

def plot_scalability(df):
    if df is None: return
    plt.figure(figsize=(8, 6))

    sns.barplot(
        data=df,
        x="Dim",
        y="FinalRatio",
        hue="Method",
        palette=METHOD_PALETTE,
        hue_order=HUE_ORDER,
        edgecolor="black",
        capsize=0.1, errwidth=1.5
    )

    plt.title("Scalability: Curse of Dimensionality", weight='bold', pad=15)
    plt.xlabel("Grid Dimension ($D$)")
    plt.ylabel("Modes Discovery Ratio (0-1)")
    plt.ylim(0, 1.05)

    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
    plt.savefig(f"{OUTPUT_DIR}/2_scalability.png")
    print("✅ Plot 2 Saved.")
    plt.close()

def plot_valley_robustness(df):
    if df is None: return
    plt.figure(figsize=(8, 6))

    target_dim = 4 if 4 in df['Dim'].unique() else 2
    subset = df[df['Dim'] == target_dim]

    sns.lineplot(
        data=subset,
        x="R0",
        y="FinalRatio",
        hue="Method",
        style="Method",
        palette=METHOD_PALETTE,
        hue_order=HUE_ORDER,
        markers=True, dashes=False
    )

    plt.xscale("log")
    plt.gca().invert_xaxis()

    plt.title(f"Robustness to Valley Depth ($R_0$) [Dim={target_dim}]", weight='bold', pad=15)
    plt.xlabel(r"Valley Reward ($R_0$) $\leftarrow$ Harder | Easier $\rightarrow$")
    plt.ylabel("Modes Discovery Ratio")
    plt.ylim(-0.05, 1.05)

    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
    plt.savefig(f"{OUTPUT_DIR}/3_valley_robustness.png")
    print("✅ Plot 3 Saved.")
    plt.close()

def plot_learning_dynamics(df):
    if df is None: return
    plt.figure(figsize=(8, 6))

    # انتخاب سناریوی جذاب برای پلات کردن
    # اولویت: Dim=4, R0=0.01 (جایی که چالش وجود دارد)
    target_dim = 4
    target_r0 = 0.01

    subset = df[(df['Dim'] == target_dim) & (df['R0'] == target_r0)]

    # اگر خالی بود، فال‌بک بزنیم به دیتای موجود
    if subset.empty:
        if not df.empty:
            target_dim = df['Dim'].iloc[0]
            target_r0 = df['R0'].iloc[0]
            subset = df[(df['Dim'] == target_dim) & (df['R0'] == target_r0)]
            print(f"⚠️ Using fallback data for dynamics: Dim={target_dim}, R0={target_r0}")

    if subset.empty:
        print("❌ No dynamics data suitable for plotting.")
        return

    sns.lineplot(
        data=subset,
        x="Step",
        y="ModesRatio",
        hue="Method",
        palette=METHOD_PALETTE,
        hue_order=HUE_ORDER,
        linewidth=2.5
    )

    plt.title(f"Learning Dynamics (Dim={target_dim}, $R_0$={target_r0})", weight='bold', pad=15)
    plt.xlabel("Training Steps / MCMC Steps")
    plt.ylabel("Modes Covered Ratio")
    plt.ylim(-0.05, 1.05)
    plt.grid(True, which='major', linestyle='--', alpha=0.6)

    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
    plt.savefig(f"{OUTPUT_DIR}/4_learning_dynamics.png")
    print("✅ Plot 4 Saved.")
    plt.close()

if __name__ == "__main__":
    # اگر اسکریپت داخل scripts اجرا شود، پلات‌ها را می‌ریزیم در ../plots
    # یا اگر در روت اجرا شود، در ./plots
    if os.path.basename(os.getcwd()) == "scripts":
        OUTPUT_DIR = "../plots"

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"🎨 Generating plots in: {OUTPUT_DIR}")

    df_sigma, df_bench, df_dyn = load_data()

    plot_sigma_sweep(df_sigma)
    plot_scalability(df_bench)
    plot_valley_robustness(df_bench)
    plot_learning_dynamics(df_dyn)

    print("\n✨ Done!")
