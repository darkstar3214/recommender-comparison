import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

with open("results.json") as f:
    r = json.load(f)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

models = list(r["single_split"].keys())
colors = ["#4C72B0", "#DD8452"]

# --- Figure 1: RMSE / MAE bar chart (cross-validated) ---
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
cv = r["cross_validation"]

rmse_means = [cv[m]["RMSE_mean"] for m in models]
rmse_stds = [cv[m]["RMSE_std"] for m in models]
mae_means = [cv[m]["MAE_mean"] for m in models]
mae_stds = [cv[m]["MAE_std"] for m in models]

axes[0].bar(models, rmse_means, yerr=rmse_stds, color=colors, capsize=5)
axes[0].set_ylabel("RMSE")
axes[0].set_title("RMSE (5-fold CV)")
axes[0].set_ylim(0, max(rmse_means) * 1.3)
for i, v in enumerate(rmse_means):
    axes[0].text(i, v + rmse_stds[i] + 0.01, f"{v:.3f}", ha="center")

axes[1].bar(models, mae_means, yerr=mae_stds, color=colors, capsize=5)
axes[1].set_ylabel("MAE")
axes[1].set_title("MAE (5-fold CV)")
axes[1].set_ylim(0, max(mae_means) * 1.3)
for i, v in enumerate(mae_means):
    axes[1].text(i, v + mae_stds[i] + 0.01, f"{v:.3f}", ha="center")

for ax in axes:
    ax.tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig("results/fig1_rmse_mae.png", dpi=200)
plt.close()

# --- Figure 2: Precision@10 / Recall@10 ---
fig, ax = plt.subplots(figsize=(6, 4))
x = np.arange(len(models))
width = 0.35
prec = [r["single_split"][m]["Precision@10"] for m in models]
rec = [r["single_split"][m]["Recall@10"] for m in models]

ax.bar(x - width/2, prec, width, label="Precision@10", color=colors[0])
ax.bar(x + width/2, rec, width, label="Recall@10", color=colors[1])
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=15)
ax.set_ylabel("Score")
ax.set_title("Ranking Quality (threshold = 3.5)")
ax.legend()
ax.set_ylim(0, 1.0)
for i, v in enumerate(prec):
    ax.text(i - width/2, v + 0.02, f"{v:.2f}", ha="center")
for i, v in enumerate(rec):
    ax.text(i + width/2, v + 0.02, f"{v:.2f}", ha="center")

plt.tight_layout()
plt.savefig("results/fig2_precision_recall.png", dpi=200)
plt.close()

# --- Figure 3: Cold-start vs warm-start RMSE ---
fig, ax = plt.subplots(figsize=(6.5, 4))
strat = r["stratified"]
cold_rmse = [strat[m]["cold_rmse"] for m in models]
warm_rmse = [strat[m]["warm_rmse"] for m in models]

ax.bar(x - width/2, cold_rmse, width, label="Cold-start users (\u226429 ratings)", color="#C44E52")
ax.bar(x + width/2, warm_rmse, width, label="Warm-start users (\u2265172 ratings)", color="#55A868")
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=15)
ax.set_ylabel("RMSE")
ax.set_title("Cold-start vs. Warm-start Prediction Error")
ax.legend()
ax.set_ylim(0, max(cold_rmse + warm_rmse) * 1.3)
for i, v in enumerate(cold_rmse):
    ax.text(i - width/2, v + 0.02, f"{v:.3f}", ha="center")
for i, v in enumerate(warm_rmse):
    ax.text(i + width/2, v + 0.02, f"{v:.3f}", ha="center")

plt.tight_layout()
plt.savefig("results/fig3_coldstart.png", dpi=200)
plt.close()

print("Saved 3 figures to results/")
