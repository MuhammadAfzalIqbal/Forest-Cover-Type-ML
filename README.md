# Forest Cover Type Predictor

A Streamlit app built from your `Forest_ML_.ipynb` notebook. It trains and
compares 6 classifiers (Logistic Regression, Decision Tree, Random Forest,
Gradient Boosting, SVC, KNN) on the Forest Cover Type dataset, picks the
best-performing one, and serves it with:

- **Predict tab** — sliders/dropdowns for all terrain features → live prediction
  with per-class confidence.
- **Analytics tab** — the graphs from your EDA: model accuracy comparison,
  correlation heatmap, class distribution, elevation box plot, hillshade
  scatter, feature importance, confusion matrix.

On this dataset (~10k rows), **Random Forest** won with ~85.3% test accuracy.

## Files

```
forest_app/
├── app.py              # the Streamlit app
├── train.py            # retrains all 6 models, regenerates model.pkl + stats.json
├── model.pkl            # best trained model + scaler (already generated for you)
├── stats.json            # precomputed chart data (already generated for you)
├── feature_names.json
└── requirements.txt
```

`model.pkl` and `stats.json` are already built from your `covtype.csv`, so you
can run the app immediately without retraining. Only re-run `train.py` if you
want to use a different/larger dataset.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

It opens at `http://localhost:8501`.

## Deploy for free (Streamlit Community Cloud)

1. Push this folder to a **public GitHub repo** (include `model.pkl` and
   `stats.json`). Note: `model.pkl` is ~85 MB (the Random Forest has 300
   trees) — under GitHub's 100 MB hard limit, but if you hit push issues,
   use [Git LFS](https://git-lfs.com) or lower `n_estimators` in `train.py`
   and re-run it to shrink the file.
2. Go to https://share.streamlit.io → **New app**.
3. Pick your repo, branch, and set the main file path to `app.py`.
4. Click **Deploy**. You'll get a live URL like
   `https://yourname-forest-app.streamlit.app` in a couple of minutes.

## Deploy elsewhere

Any host that runs a Python web process works (Render, Railway, Fly.io, an
EC2/VM, etc.):

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

Point the platform's start command at that line and it'll serve the same app.

## Retraining on more data

If you later get the full ~581k-row UCI Covertype dataset (this one was ~10k
rows), just replace `covtype.csv` and re-run:

```bash
python train.py
```

It will retrain all 6 models, re-pick the best one, and overwrite
`model.pkl` / `stats.json` — no changes needed to `app.py`.
