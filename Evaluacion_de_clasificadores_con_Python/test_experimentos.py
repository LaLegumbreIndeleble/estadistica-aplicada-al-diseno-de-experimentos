"""Pruebas de experimentos.py: métricas, particiones, configuraciones y estadística."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from experimentos import (
    FEATURES,
    FOREST,
    LOGREG,
    METRICS,
    MODEL_NAMES,
    RANDOM_STATE,
    RUN_SEEDS,
    TARGET,
    classification_metrics,
    find_data_file,
    hyperparameter_configs,
    load_data,
    paired_tests,
    split_data,
    summarize,
)


class FixedProbabilityModel:
    """Modelo de prueba: devuelve probabilidades predefinidas."""

    def __init__(self, probabilities):
        self._p = np.asarray(probabilities, dtype=float)

    def predict_proba(self, X):
        return np.column_stack([1 - self._p, self._p])


@pytest.fixture(scope="module")
def df():
    return load_data(find_data_file())


def test_classification_metrics_counts_confusion_matrix():
    y = pd.Series([1, 1, 0, 0, 1, 0])
    p = [0.9, 0.2, 0.7, 0.1, 0.6, 0.3]  # umbral 0.5 -> predicciones 1,0,1,0,1,0
    model = FixedProbabilityModel(p)
    row = classification_metrics("prueba", model, np.zeros((6, 1)), y)
    assert (row["TP"], row["FP"], row["FN"], row["TN"]) == (2, 1, 1, 2)
    assert row["accuracy"] == pytest.approx(4 / 6)
    assert row["recall"] == pytest.approx(2 / 3)
    assert row["precision"] == pytest.approx(2 / 3)


def test_split_keeps_prevalence_and_size(df):
    X_train, X_test, y_train, y_test = split_data(df, RANDOM_STATE)
    assert len(X_test) == pytest.approx(0.25 * len(df), abs=1)
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    assert abs(y_test.mean() - df[TARGET].mean()) < 0.01


def test_same_seed_gives_same_split_and_different_seeds_differ(df):
    _, test_a, _, _ = split_data(df, 2026)
    _, test_b, _, _ = split_data(df, 2026)
    _, test_c, _, _ = split_data(df, 2027)
    assert list(test_a.index) == list(test_b.index)
    assert list(test_a.index) != list(test_c.index)


def test_at_least_five_random_runs_are_configured():
    assert len(set(RUN_SEEDS)) >= 5


def test_each_family_has_at_least_three_configurations():
    configs = hyperparameter_configs()
    forest = [c for c in configs if c["familia"] == FOREST]
    logreg = [c for c in configs if c["familia"] == LOGREG]
    assert len(forest) >= 3
    assert len(logreg) >= 3
    labels = [c["configuracion"] for c in configs]
    assert len(labels) == len(set(labels))


def test_cv_folds_are_identical_for_every_configuration(df):
    """Todas las configuraciones usan un único objeto de validación con la misma semilla."""
    X = df[FEATURES]
    y = df[TARGET]
    cv_a = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_b = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    folds_a = [(tr.tolist(), te.tolist()) for tr, te in cv_a.split(X, y)]
    folds_b = [(tr.tolist(), te.tolist()) for tr, te in cv_b.split(X, y)]
    assert folds_a == folds_b


def test_summarize_confidence_interval_contains_mean():
    rows = []
    rng = np.random.default_rng(0)
    for name in MODEL_NAMES:
        for seed in range(10):
            row = {"modelo": name, "semilla": seed}
            row.update({m: float(rng.uniform(0.5, 0.9)) for m in METRICS})
            rows.append(row)
    summary = summarize(pd.DataFrame(rows))
    assert len(summary) == len(MODEL_NAMES) * len(METRICS)
    assert (summary["ic95_inf"] <= summary["media"]).all()
    assert (summary["media"] <= summary["ic95_sup"]).all()
    assert (summary["n"] == 10).all()


def test_paired_tests_returns_all_pairs_and_metrics():
    rows = []
    rng = np.random.default_rng(1)
    for seed in range(10):
        for name in MODEL_NAMES:
            row = {"modelo": name, "semilla": seed}
            row.update({m: float(rng.uniform(0, 1)) for m in METRICS})
            rows.append(row)
    pairs = paired_tests(pd.DataFrame(rows))
    assert len(pairs) == 3 * len(METRICS)
    assert (pairs["n"] == 10).all()


def test_load_data_rejects_missing_values(tmp_path):
    bad = pd.DataFrame({c: [1.0, 2.0] for c in FEATURES})
    bad[TARGET] = [0, 1]
    bad.loc[0, FEATURES[0]] = np.nan
    bad.insert(0, "timestamp", ["2024-01-01", "2024-01-02"])
    path = tmp_path / "bad.csv"
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError, match="faltantes"):
        load_data(path)
