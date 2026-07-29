"""
Comparing Collaborative Filtering Approaches for Recommender Systems
----------------------------------------------------------------------
Compares memory-based CF (KNNBasic, item-based, cosine similarity)
against model-based CF (SVD / matrix factorization) on MovieLens 100k.

Evaluates:
  - RMSE, MAE (rating prediction accuracy)
  - Precision@K, Recall@K (ranking quality)
  - Stratified performance for cold-start vs warm-start users

Author: [Your Name]
"""

import pandas as pd
import numpy as np
from collections import defaultdict
import json

from surprise import Dataset, Reader, KNNBasic, SVD
from surprise.model_selection import train_test_split, cross_validate
from surprise import accuracy

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

DATA_PATH = "data/ml-100k/u.data"

# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
reader = Reader(line_format="user item rating timestamp", sep="\t")
data = Dataset.load_from_file(DATA_PATH, reader=reader)

raw_df = pd.read_csv(
    DATA_PATH, sep="\t", names=["user", "item", "rating", "timestamp"]
)
print(f"Loaded {len(raw_df)} ratings, "
      f"{raw_df['user'].nunique()} users, "
      f"{raw_df['item'].nunique()} items")

# Count ratings per user (for cold-start stratification later)
ratings_per_user = raw_df.groupby("user").size().to_dict()

# ---------------------------------------------------------------
# 2. Train/test split (80/20)
# ---------------------------------------------------------------
trainset, testset = train_test_split(data, test_size=0.2, random_state=RANDOM_SEED)

# ---------------------------------------------------------------
# 3. Define models
# ---------------------------------------------------------------
# Memory-based: item-based KNN with cosine similarity
sim_options = {"name": "cosine", "user_based": False}  # item-based
knn_model = KNNBasic(sim_options=sim_options, k=40, verbose=False)

# Model-based: SVD (matrix factorization), default-ish hyperparameters
svd_model = SVD(n_factors=100, n_epochs=20, random_state=RANDOM_SEED)

models = {"KNNBasic (item-based)": knn_model, "SVD": svd_model}

# ---------------------------------------------------------------
# 4. Fit + evaluate RMSE / MAE on held-out test set
# ---------------------------------------------------------------
results = {}
predictions_store = {}

for name, model in models.items():
    print(f"\nTraining {name} ...")
    model.fit(trainset)
    preds = model.test(testset)
    predictions_store[name] = preds
    rmse = accuracy.rmse(preds, verbose=False)
    mae = accuracy.mae(preds, verbose=False)
    results[name] = {"RMSE": rmse, "MAE": mae}
    print(f"{name}: RMSE={rmse:.4f}, MAE={mae:.4f}")

# ---------------------------------------------------------------
# 5. 5-fold cross-validation (robustness check, not just 1 split)
#    Both models are evaluated on the SAME folds (paired design), which
#    is what allows a paired significance test in step 5b below. Using
#    surprise's built-in cross_validate() separately per model would not
#    guarantee identical folds across models, so we build the folds
#    ourselves with a fixed random_state and reuse them for both.
# ---------------------------------------------------------------
from surprise.model_selection import KFold

print("\nRunning 5-fold cross-validation (paired folds across models) ...")
kf = KFold(n_splits=5, random_state=RANDOM_SEED)

model_factories = {
    "KNNBasic (item-based)": lambda: KNNBasic(sim_options=sim_options, k=40, verbose=False),
    "SVD": lambda: SVD(n_factors=100, n_epochs=20, random_state=RANDOM_SEED),
}

fold_scores = {name: {"rmse": [], "mae": []} for name in model_factories}

for fold_i, (fold_train, fold_test) in enumerate(kf.split(data)):
    for name, factory in model_factories.items():
        m = factory()
        m.fit(fold_train)
        preds = m.test(fold_test)
        fold_scores[name]["rmse"].append(accuracy.rmse(preds, verbose=False))
        fold_scores[name]["mae"].append(accuracy.mae(preds, verbose=False))
    print(f"  fold {fold_i + 1}/5 done")

cv_results = {}
for name in model_factories:
    r = fold_scores[name]["rmse"]
    a = fold_scores[name]["mae"]
    cv_results[name] = {
        "RMSE_mean": float(np.mean(r)), "RMSE_std": float(np.std(r)),
        "MAE_mean": float(np.mean(a)), "MAE_std": float(np.std(a)),
        "RMSE_folds": [float(x) for x in r], "MAE_folds": [float(x) for x in a],
    }
    print(f"{name}: RMSE={cv_results[name]['RMSE_mean']:.4f} "
          f"(+/-{cv_results[name]['RMSE_std']:.4f}), "
          f"MAE={cv_results[name]['MAE_mean']:.4f} "
          f"(+/-{cv_results[name]['MAE_std']:.4f})")

# ---------------------------------------------------------------
# 5b. Paired significance test (paired t-test across the 5 folds)
#     H0: the mean per-fold RMSE (resp. MAE) difference between the two
#     models is zero. Since both models were evaluated on identical folds,
#     a paired test is appropriate and more powerful than an unpaired one.
# ---------------------------------------------------------------
from scipy import stats

names = list(model_factories.keys())
rmse_a = fold_scores[names[0]]["rmse"]
rmse_b = fold_scores[names[1]]["rmse"]
mae_a = fold_scores[names[0]]["mae"]
mae_b = fold_scores[names[1]]["mae"]

rmse_t, rmse_p = stats.ttest_rel(rmse_a, rmse_b)
mae_t, mae_p = stats.ttest_rel(mae_a, mae_b)

significance_results = {
    "compared": f"{names[0]} vs {names[1]}",
    "RMSE_t_stat": float(rmse_t), "RMSE_p_value": float(rmse_p),
    "MAE_t_stat": float(mae_t), "MAE_p_value": float(mae_p),
    "alpha": 0.05,
    "RMSE_significant": bool(rmse_p < 0.05),
    "MAE_significant": bool(mae_p < 0.05),
}
print(f"\nPaired t-test ({names[0]} vs {names[1]}):")
print(f"  RMSE: t={rmse_t:.3f}, p={rmse_p:.5f} "
      f"({'significant' if rmse_p < 0.05 else 'not significant'} at alpha=0.05)")
print(f"  MAE:  t={mae_t:.3f}, p={mae_p:.5f} "
      f"({'significant' if mae_p < 0.05 else 'not significant'} at alpha=0.05)")

# ---------------------------------------------------------------
# 6. Precision@K / Recall@K  (ranking metrics)
#    Implementation lives in metrics.py (imported below) so that it can
#    be unit-tested independently in tests.py against a hand-worked
#    example, rather than being defined inline and untested.
# ---------------------------------------------------------------
from metrics import precision_recall_at_k


ranking_results = {}
for name, preds in predictions_store.items():
    precisions, recalls = precision_recall_at_k(preds, k=10, threshold=3.5)
    avg_p = np.mean(list(precisions.values()))
    avg_r = np.mean(list(recalls.values()))
    ranking_results[name] = {"Precision@10": avg_p, "Recall@10": avg_r}
    print(f"{name}: Precision@10={avg_p:.4f}, Recall@10={avg_r:.4f}")
    results[name].update(ranking_results[name])

# ---------------------------------------------------------------
# 7. Cold-start stratified analysis
#    Define cold-start users as those with <= 20 ratings in the FULL
#    dataset (MovieLens 100k's own minimum is 20, so we compare the
#    bottom decile against well-established / "power" users).
# ---------------------------------------------------------------
counts = np.array(list(ratings_per_user.values()))
cold_threshold = np.percentile(counts, 20)   # bottom 20% = cold-start
warm_threshold = np.percentile(counts, 80)   # top 20% = warm/power users
print(f"\nCold-start threshold (<= {cold_threshold:.0f} ratings), "
      f"warm-start threshold (>= {warm_threshold:.0f} ratings)")

def stratified_rmse_mae(predictions, ratings_per_user, cold_thr, warm_thr):
    cold_errs, warm_errs = [], []
    for uid, iid, true_r, est, _ in predictions:
        n = ratings_per_user.get(int(uid), 0)
        err = est - true_r
        if n <= cold_thr:
            cold_errs.append(err)
        elif n >= warm_thr:
            warm_errs.append(err)
    def rmse(errs):
        return float(np.sqrt(np.mean(np.square(errs)))) if errs else None
    def mae(errs):
        return float(np.mean(np.abs(errs))) if errs else None
    return {
        "cold_rmse": rmse(cold_errs), "cold_mae": mae(cold_errs), "cold_n": len(cold_errs),
        "warm_rmse": rmse(warm_errs), "warm_mae": mae(warm_errs), "warm_n": len(warm_errs),
    }

stratified_results = {}
for name, preds in predictions_store.items():
    strat = stratified_rmse_mae(preds, ratings_per_user, cold_threshold, warm_threshold)
    stratified_results[name] = strat
    print(f"{name}: cold-start RMSE={strat['cold_rmse']:.4f} (n={strat['cold_n']}), "
          f"warm-start RMSE={strat['warm_rmse']:.4f} (n={strat['warm_n']})")

# ---------------------------------------------------------------
# 8. Save all results to JSON for report + plotting
# ---------------------------------------------------------------
all_results = {
    "single_split": results,
    "cross_validation": cv_results,
    "significance_test": significance_results,
    "stratified": stratified_results,
    "cold_threshold": float(cold_threshold),
    "warm_threshold": float(warm_threshold),
}

with open("results.json", "w") as f:
    json.dump(all_results, f, indent=2)

print("\nSaved results.json")
