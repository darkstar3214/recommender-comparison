# Comparing Collaborative Filtering Approaches for Recommender Systems

Computer Science Project — Phase 2 draft.

Compares **memory-based collaborative filtering** (item-based KNN, cosine
similarity) against **model-based collaborative filtering** (SVD / matrix
factorization) on the [MovieLens 100k](https://grouplens.org/datasets/movielens/100k/)
dataset, evaluating both rating-prediction accuracy (RMSE, MAE) and ranking
quality (Precision@K, Recall@K), with a stratified analysis of cold-start
vs. warm-start users.

## Key finding

SVD is more accurate than the memory-based method on every metric in
absolute terms, but its relative advantage **shrinks** for cold-start users:
SVD's error increases by 10.6% moving from warm- to cold-start users,
compared to only 5.0% for the memory-based method. The "better" model is
comparatively less robust to data sparsity, even though it remains the more
accurate choice overall on this dataset.

See [`report/report.pdf`](report/report.pdf) for the full write-up.

## Setup

```bash
pip install -r requirements.txt
python download_data.py      # downloads MovieLens 100k into data/
python experiment.py         # trains both models, saves results.json
python make_plots.py         # generates figures in results/
```

## Repository structure

```
recommender-comparison/
|-- download_data.py     # fetches MovieLens 100k
|-- experiment.py        # main experiment: training + evaluation
|-- make_plots.py        # generates result figures
|-- results.json         # saved numeric results
|-- results/             # generated figures (PNG)
|-- report/              # LaTeX source + compiled PDF report
|-- requirements.txt
`-- .gitignore
```

## References

- Sarwar et al. (2001) — *Item-based collaborative filtering recommendation algorithms*, WWW '01.
- Koren, Bell & Volinsky (2009) — *Matrix factorization techniques for recommender systems*, IEEE Computer 42(8).
- Schein et al. (2002) — *Methods and metrics for cold-start recommendations*, SIGIR '02.
- Harper & Konstan (2015) — *The MovieLens datasets: History and context*, ACM TiiS 5(4).
