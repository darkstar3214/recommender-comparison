"""
Ranking metrics for recommender system evaluation.

scikit-surprise does not provide Precision@K / Recall@K natively (it only
provides RMSE/MAE), so this implementation follows the standard formulation
used in recommender-systems literature:

  Precision@K = |{recommended items} ∩ {relevant items}| / |{recommended items}|
  Recall@K    = |{recommended items} ∩ {relevant items}| / |{relevant items}|

where "relevant" means true_rating >= threshold, and "recommended" means
the item is among the user's top-K predictions AND predicted_rating >=
threshold. Metrics are computed per user and then averaged across users.

This module is unit-tested in tests.py against a hand-worked example.
"""
from collections import defaultdict


def precision_recall_at_k(predictions, k=10, threshold=3.5):
    """
    Compute per-user Precision@K and Recall@K from a list of surprise
    Prediction objects (or any iterable of (uid, iid, true_r, est, details)
    tuples).

    Returns
    -------
    precisions, recalls : dict, dict
        Mapping from user id -> precision (resp. recall) for that user.
    """
    user_est_true = defaultdict(list)
    for uid, iid, true_r, est, _ in predictions:
        user_est_true[uid].append((est, true_r))

    precisions, recalls = {}, {}
    for uid, user_ratings in user_est_true.items():
        # Rank this user's predictions by estimated rating, descending
        user_ratings.sort(key=lambda x: x[0], reverse=True)

        n_rel = sum((true_r >= threshold) for (_, true_r) in user_ratings)
        top_k = user_ratings[:k]
        n_rec_k = sum((est >= threshold) for (est, _) in top_k)
        n_rel_and_rec_k = sum(
            ((true_r >= threshold) and (est >= threshold))
            for (est, true_r) in top_k
        )

        precisions[uid] = n_rel_and_rec_k / n_rec_k if n_rec_k != 0 else 0.0
        recalls[uid] = n_rel_and_rec_k / n_rel if n_rel != 0 else 0.0

    return precisions, recalls
