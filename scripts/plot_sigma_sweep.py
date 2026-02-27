import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# تنظیمات ظاهری آکادمیک
sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['lines.linewidth'] = 2.5
plt.rcParams['lines.markersize'] = 10

def plot_final_sigma_sweep(csv_file="results/final_sigma_sweep.csv"):
    if not os.path.exists(csv_file):
        print(f"❌ File {csv_file} not found!")
        return

    # خواندن دیتا
    df = pd.read_csv(csv_file)

    # مرتب‌سازی متدها
    methods_order = sorted(df['Method'].unique())
    palette = sns.color_palette("bright", len(methods_order))

    plt.figure(figsize=(10, 6))

    # رسم نمودار خطی
    ax = sns.lineplot(
        data=df,
        x="Sigma",
        y="FinalModesFound", # تعداد مدها را نشان می‌دهیم که ملموس‌تر است
        hue="Method",
        style="Method",
        markers=True,
        dashes=False,
        hue_order=methods_order,
        palette=palette
    )

    # تنظیم محور X (لگاریتمی معکوس)
    plt.xscale("log")
    from matplotlib.ticker import ScalarFormatter
    ax.xaxis.set_major_formatter(ScalarFormatter())

    # جهت محور: از پهن (2.0) به تیز (0.05)
    plt.xlim(max(df["Sigma"]) * 1.1, min(df["Sigma"]) * 0.9)

    # برچسب‌ها
    plt.title("Mode Discovery vs. Reward Peak Sharpness (8D Hypergrid)", fontsize=16, weight='bold', pad=20)
    plt.xlabel("Peak Width ($\sigma$) - [Left: Wide $\\rightarrow$ Right: Sharp]", fontsize=14)
    plt.ylabel("Number of Modes Found (Total=256)", fontsize=14)

    # خط راهنما برای کل مدها
    plt.axhline(y=256, color='gray', linestyle='--', alpha=0.5, label="Total Modes")

    plt.legend(title="Algorithm", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    # ذخیره
    save_path = "plots/final_sigma_sweep.png"
    os.makedirs("plots", exist_ok=True)
    plt.savefig(save_path, dpi=300)
    print(f"✅ Plot saved to {save_path}")
    plt.show()

if __name__ == "__main__":
    plot_final_sigma_sweep()
