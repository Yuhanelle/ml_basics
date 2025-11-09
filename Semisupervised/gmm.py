import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import metrics
import joblib
from sklearn.datasets import make_blobs

"""
gmm.py

Anomaly detection using Gaussian Mixture Model (GMM).

This file provides:
- fit_gmm: train a GMM on provided data
- anomaly_scores: compute negative log-likelihood scores
- select_threshold: choose a threshold by percentile or by optimizing F1 on labeled validation data
- predict_anomalies: binary anomaly predictions
- evaluate: precision/recall/F1 and basic reporting
- example usage with synthetic data (semi-supervised and unsupervised modes)

Dependencies:
- numpy
- scikit-learn
- matplotlib (optional, for plotting)

Usage:
python gmm.py
"""

import matplotlib.pyplot as plt


def fit_gmm(X, n_components=1, covariance_type='full', random_state=0, reg_covar=1e-6, max_iter=200):
    """
    Fit a Gaussian Mixture Model to X.
    Returns the trained GaussianMixture object and scaler used.
    """
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=random_state,
        reg_covar=reg_covar,
        max_iter=max_iter
    )
    gmm.fit(Xs)
    return gmm, scaler


def anomaly_scores(gmm, scaler, X):
    """
    Compute anomaly scores for X. Lower log-likelihood -> more anomalous.
    We return negative log-likelihood so higher score = more anomalous.
    """
    Xs = scaler.transform(X)
    # score_samples returns log probability density
    log_probs = gmm.score_samples(Xs)
    return -log_probs


def select_threshold(scores, method='percentile', percentile=99.0, y_val=None):
    """
    Select threshold to mark anomalies.
    - method='percentile': choose threshold at given percentile of scores
    - method='f1': requires y_val (binary: 1 anomaly, 0 normal) and finds threshold maximizing F1
    - method='contamination': set threshold so that `contamination` fraction are anomalies (percentile)
    Returns threshold and dictionary of additional info.
    """
    info = {}
    scores = np.asarray(scores)
    if method == 'percentile':
        thr = np.percentile(scores, percentile)
        info['percentile'] = percentile
    elif method == 'contamination':
        # percentile = (1 - contamination) * 100
        thr = np.percentile(scores, 100.0 - 100.0 * percentile)
        info['contamination'] = percentile
    elif method == 'f1':
        if y_val is None:
            raise ValueError("y_val required for f1 method")
        best_f1 = -1.0
        best_thr = None
        # try thresholds at unique score values
        for thr_candidate in np.unique(scores):
            preds = (scores >= thr_candidate).astype(int)
            f1 = metrics.f1_score(y_val, preds)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = thr_candidate
        thr = best_thr
        info['best_f1'] = best_f1
    else:
        raise ValueError("Unknown method: choose 'percentile', 'f1', or 'contamination'")
    return thr, info


def predict_anomalies(scores, threshold):
    """
    Binary predictions: 1 = anomaly, 0 = normal
    """
    return (np.asarray(scores) >= threshold).astype(int)


def evaluate(y_true, y_pred):
    """
    Evaluate binary predictions. Returns dict with precision, recall, f1, auc (if y_true provided)
    """
    res = {}
    res['precision'] = metrics.precision_score(y_true, y_pred, zero_division=0)
    res['recall'] = metrics.recall_score(y_true, y_pred, zero_division=0)
    res['f1'] = metrics.f1_score(y_true, y_pred, zero_division=0)
    try:
        res['auc'] = metrics.roc_auc_score(y_true, y_pred)
    except Exception:
        res['auc'] = None
    return res


def plot_scores(scores, y=None, threshold=None, title="Anomaly scores"):
    """
    Optional helper to visualize scores.
    """
    plt.figure(figsize=(8, 4))
    order = np.argsort(scores)
    s = np.array(scores)[order]
    if y is None:
        plt.plot(s, '.', markersize=4)
    else:
        plt.scatter(range(len(s)), s, c=np.array(y)[order], cmap='coolwarm', s=8)
        plt.legend(['normal=0 / anomaly=1'])
    if threshold is not None:
        plt.axhline(threshold, color='k', linestyle='--')
    plt.xlabel("samples (sorted by score)")
    plt.ylabel("anomaly score (higher = more anomalous)")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def example_synthetic(semi_supervised=True):
    """
    Build synthetic dataset and demonstrate GMM anomaly detection.
    semi_supervised=True -> train GMM only on normal samples
    semi_supervised=False -> train GMM on mixed data (unsupervised)
    """

    # Normal cluster(s)
    X_norm, _ = make_blobs(n_samples=1000, centers=[(-2, -2), (2, 2)], cluster_std=0.8, random_state=0)
    # Anomalies uniformly distributed far away
    rng = np.random.RandomState(42)
    X_ano = rng.uniform(low=-8, high=8, size=(80, 2))

    # Construct dataset
    X = np.vstack([X_norm, X_ano])
    y = np.hstack([np.zeros(len(X_norm), dtype=int), np.ones(len(X_ano), dtype=int)])

    # Split into train/validation/test
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=1)

    if semi_supervised:
        # Only use normal samples for training
        X_train_used = X_train[y_train == 0]
    else:
        X_train_used = X_train

    # Fit GMM
    gmm, scaler = fit_gmm(X_train_used, n_components=2, covariance_type='full', random_state=0)

    # Get scores
    scores_val = anomaly_scores(gmm, scaler, X_val)
    scores_test = anomaly_scores(gmm, scaler, X_test)

    # Choose threshold by maximizing F1 on val set (requires labels)
    thr, info = select_threshold(scores_val, method='f1', y_val=y_val)
    preds_test = predict_anomalies(scores_test, thr)
    evals = evaluate(y_test, preds_test)

    print("Semi-supervised training:" if semi_supervised else "Unsupervised training:")
    print(f"Threshold (f1-tuned on val): {thr:.4f}, info: {info}")
    print("Test evaluation:", evals)

    # plot
    plot_scores(scores_test, y=y_test, threshold=thr, title="Test set anomaly scores")

    return {
        'gmm': gmm,
        'scaler': scaler,
        'threshold': thr,
        'val_info': info,
        'evals': evals
    }


def save_model(gmm, scaler, path_prefix="gmm_model"):
    joblib.dump({'gmm': gmm, 'scaler': scaler}, f"{path_prefix}.joblib")


def load_model(path_prefix="gmm_model"):
    d = joblib.load(f"{path_prefix}.joblib")
    return d['gmm'], d['scaler']


def main():
    # Run both semi-supervised and unsupervised examples
    print("Running example: semi-supervised (train on normals only)")
    example_synthetic(semi_supervised=True)
    print("\nRunning example: unsupervised (train on mixed data)")
    example_synthetic(semi_supervised=False)


if __name__ == "__main__":
    main()