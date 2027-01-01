"""Ivanitsky's two classifiers from the 2006 article.

* ``PatternAssociator`` — a two-layer (input -> output) sigmoid network with
  delta-rule / squared-error training, i.e. a single-layer perceptron.  No
  hidden layer.
* ``LinearSystemClassifier`` — the over/under-determined linear system solved
  by the generalised inverse (SVD), i.e. least-squares regression on one-hot
  targets.

Both expose the sklearn-like ``fit`` / ``predict`` / ``predict_proba`` surface
so they can be used inside the same within-subject folds as RF/SVM/logistic.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class PatternAssociator(ClassifierMixin, BaseEstimator):
    def __init__(self, lr: float = 0.01, epochs: int = 1000, random_state: int = 42):
        self.lr = lr
        self.epochs = epochs
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        Y = (y[:, None] == self.classes_[None, :]).astype(float)
        Xb = np.column_stack([np.ones(len(X)), X])
        rng = np.random.default_rng(self.random_state)
        self.W_ = rng.normal(0.0, 0.01, size=(Xb.shape[1], len(self.classes_)))
        for _ in range(int(self.epochs)):
            o = _sigmoid(Xb @ self.W_)
            err = (Y - o) * o * (1.0 - o)
            self.W_ += self.lr * (Xb.T @ err) / len(X)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        Xb = np.column_stack([np.ones(len(X)), X])
        return _sigmoid(Xb @ self.W_)

    def predict(self, X):
        prob = self.predict_proba(X)
        return self.classes_[np.argmax(prob, axis=1)]


class LinearSystemClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        Y = (y[:, None] == self.classes_[None, :]).astype(float)
        Xb = np.column_stack([np.ones(len(X)), X])
        self.W_ = np.linalg.pinv(Xb) @ Y
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        Xb = np.column_stack([np.ones(len(X)), X])
        return _softmax(Xb @ self.W_)

    def predict(self, X):
        prob = self.predict_proba(X)
        return self.classes_[np.argmax(prob, axis=1)]
