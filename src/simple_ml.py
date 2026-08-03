"""
simple_ml.py

A small, dependency-free (NumPy-only) toolkit used in place of
scikit-learn / joblib for this project, so the anomaly detection pipeline
has zero hard dependency on packages that may not be installable in
restricted/offline environments.

Implements:
  - StandardScaler: zero-mean/unit-variance feature scaling.
  - IsolationForest: the real Isolation Forest algorithm (Liu, Ting & Zhou,
    2008) — an ensemble of random isolation trees where anomalies are
    isolated with shorter average path lengths than normal points.
  - train_test_split, precision/recall/F1/ROC-AUC, confusion_matrix.
  - Lightweight joblib-style save/load using pickle.
"""
from __future__ import annotations

import pickle

import numpy as np


# --------------------------------------------------------------------------
# joblib-style persistence (pickle under the hood)
# --------------------------------------------------------------------------

def dump(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------

class StandardScaler:
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def train_test_split(*arrays, test_size=0.3, random_state=None, stratify=None):
    n = len(arrays[0])
    rng = np.random.default_rng(random_state)
    indices = np.arange(n)

    if stratify is not None:
        stratify = np.asarray(stratify)
        test_idx_parts, train_idx_parts = [], []
        for cls in np.unique(stratify):
            cls_idx = indices[stratify == cls]
            rng.shuffle(cls_idx)
            n_test = max(1, int(round(len(cls_idx) * test_size)))
            test_idx_parts.append(cls_idx[:n_test])
            train_idx_parts.append(cls_idx[n_test:])
        test_idx = np.concatenate(test_idx_parts)
        train_idx = np.concatenate(train_idx_parts)
        rng.shuffle(test_idx)
        rng.shuffle(train_idx)
    else:
        rng.shuffle(indices)
        n_test = int(round(n * test_size))
        test_idx = indices[:n_test]
        train_idx = indices[n_test:]

    result = []
    for arr in arrays:
        if hasattr(arr, "iloc"):
            result.append(arr.iloc[train_idx])
            result.append(arr.iloc[test_idx])
        else:
            arr_np = np.asarray(arr)
            result.append(arr_np[train_idx])
            result.append(arr_np[test_idx])
    result.append(train_idx)
    result.append(test_idx)
    return result


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def precision_score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall_score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def f1_score(y_true, y_pred):
    p, r = precision_score(y_true, y_pred), recall_score(y_true, y_pred)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def roc_auc_score(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score)
    ranks = np.empty(len(y_score))
    ranks[order] = np.arange(1, len(y_score) + 1)

    sorted_scores = y_score[order]
    sorted_ranks = ranks[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            sorted_ranks[i:j + 1] = sorted_ranks[i:j + 1].mean()
        i = j + 1
    ranks[order] = sorted_ranks

    sum_ranks_pos = ranks[y_true == 1].sum()
    return (sum_ranks_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def confusion_matrix(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn = np.sum((y_pred == 0) & (y_true == 0))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    tp = np.sum((y_pred == 1) & (y_true == 1))
    return np.array([[tn, fp], [fn, tp]])


def roc_curve(y_true, y_score):
    """Returns (fpr, tpr, thresholds), same convention as sklearn."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    thresholds = np.unique(y_score)[::-1]
    thresholds = np.concatenate([[thresholds[0] + 1e-9], thresholds])

    tpr_list, fpr_list = [], []
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    for t in thresholds:
        y_pred = (y_score >= t).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        tpr_list.append(tp / n_pos if n_pos > 0 else 0.0)
        fpr_list.append(fp / n_neg if n_neg > 0 else 0.0)
    return np.array(fpr_list), np.array(tpr_list), thresholds


# --------------------------------------------------------------------------
# Isolation Forest (Liu, Ting & Zhou, 2008)
# --------------------------------------------------------------------------

def _c_factor(n):
    """Average path length of unsuccessful search in a Binary Search Tree,
    used to normalize path lengths (standard Isolation Forest formula)."""
    if n <= 1:
        return 0.0
    euler_gamma = 0.5772156649
    return 2.0 * (np.log(n - 1) + euler_gamma) - 2.0 * (n - 1) / n


class _ITreeNode:
    __slots__ = ("split_feature", "split_value", "left", "right", "size", "is_leaf")

    def __init__(self):
        self.split_feature = None
        self.split_value = None
        self.left = None
        self.right = None
        self.size = 0
        self.is_leaf = True


class _IsolationTree:
    def __init__(self, height_limit, random_state):
        self.height_limit = height_limit
        self.rng = np.random.default_rng(random_state)
        self.root = None

    def fit(self, X):
        self.root = self._build(X, current_height=0)
        return self

    def _build(self, X, current_height):
        node = _ITreeNode()
        node.size = len(X)

        if current_height >= self.height_limit or len(X) <= 1:
            return node

        n_features = X.shape[1]
        # pick a random feature that has variance
        feature_order = self.rng.permutation(n_features)
        chosen_feature = None
        for feat in feature_order:
            col = X[:, feat]
            if col.max() > col.min():
                chosen_feature = feat
                break
        if chosen_feature is None:
            return node

        col = X[:, chosen_feature]
        split_value = self.rng.uniform(col.min(), col.max())

        left_mask = col < split_value
        right_mask = ~left_mask
        if left_mask.sum() == 0 or right_mask.sum() == 0:
            return node

        node.is_leaf = False
        node.split_feature = chosen_feature
        node.split_value = split_value
        node.left = self._build(X[left_mask], current_height + 1)
        node.right = self._build(X[right_mask], current_height + 1)
        return node

    def path_length(self, x):
        node = self.root
        depth = 0
        while not node.is_leaf:
            if x[node.split_feature] < node.split_value:
                node = node.left
            else:
                node = node.right
            depth += 1
        return depth + _c_factor(node.size)


class IsolationForest:
    def __init__(self, n_estimators=100, max_samples="auto", contamination=0.05, random_state=None, n_jobs=None):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state
        self.trees_ = []
        self.sample_size_ = None
        self.threshold_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n_samples = X.shape[0]

        if self.max_samples == "auto":
            sample_size = min(256, n_samples)
        else:
            sample_size = min(int(self.max_samples), n_samples)
        self.sample_size_ = sample_size
        height_limit = int(np.ceil(np.log2(max(sample_size, 2))))

        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        for i in range(self.n_estimators):
            seed = rng.integers(0, 2**31 - 1)
            sample_idx = rng.choice(n_samples, size=sample_size, replace=False)
            tree = _IsolationTree(height_limit, seed)
            tree.fit(X[sample_idx])
            self.trees_.append(tree)

        # calibrate threshold on training data using the contamination rate
        scores = self._anomaly_score(X)
        self.threshold_ = np.quantile(scores, 1 - self.contamination)
        return self

    def _avg_path_length(self, X):
        c = _c_factor(self.sample_size_)
        path_lengths = np.zeros(len(X))
        for tree in self.trees_:
            path_lengths += np.array([tree.path_length(x) for x in X])
        path_lengths /= len(self.trees_)
        return path_lengths, c

    def _anomaly_score(self, X):
        """Higher = more anomalous, in [0, 1], matching the original paper's
        anomaly score s(x, n) = 2^(-E[h(x)]/c(n))."""
        avg_path_lengths, c = self._avg_path_length(X)
        if c == 0:
            return np.zeros(len(X))
        return 2 ** (-avg_path_lengths / c)

    def decision_function(self, X):
        """Matches sklearn convention: higher = more normal. Defined as
        threshold_ - anomaly_score, so values < 0 are anomalies."""
        X = np.asarray(X, dtype=float)
        scores = self._anomaly_score(X)
        return self.threshold_ - scores

    def predict(self, X):
        """Returns 1 for normal (inlier), -1 for anomaly (outlier), matching
        sklearn's IsolationForest.predict convention."""
        decision = self.decision_function(X)
        return np.where(decision >= 0, 1, -1)

    def score_samples(self, X):
        X = np.asarray(X, dtype=float)
        return -self._anomaly_score(X)
