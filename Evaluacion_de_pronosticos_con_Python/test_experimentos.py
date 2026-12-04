"""Pruebas de experimentos.py: sin fuga de información, coincidencia con el notebook y particiones."""

import numpy as np
import pandas as pd
import pytest

from experimentos import (
    FEATURES,
    TEST_HOURS,
    Contexto,
    build_samples,
    find_data_file,
    load_data,
    run_context,
    split_for_context,
)


@pytest.fixture(scope="module")
def df():
    return load_data(find_data_file())


def test_h1_features_match_notebook(df):
    """Con h=1 las variables deben coincidir con lag_1, lag_24, lag_168 y rolling_mean_24 del notebook."""
    samples = build_samples(df, horizon=1).set_index("timestamp")
    demand = df.set_index("timestamp")["demand_mw"]

    pd.testing.assert_series_equal(samples["last_obs"], demand.shift(1).reindex(samples.index), check_names=False)
    pd.testing.assert_series_equal(samples["same_hour_lag"], demand.shift(24).reindex(samples.index), check_names=False)
    pd.testing.assert_series_equal(samples["weekly_lag"], demand.shift(168).reindex(samples.index), check_names=False)
    expected_roll = demand.shift(1).rolling(24).mean().reindex(samples.index)
    pd.testing.assert_series_equal(samples["rolling_mean_24"], expected_roll, check_names=False)


@pytest.mark.parametrize("horizon", [1, 24, 48, 168])
def test_features_never_use_demand_after_origin(df, horizon):
    """Cambiar la demanda posterior al origen (t - horizonte) no debe alterar las variables de t."""
    target_pos = 5000
    origin_pos = target_pos - horizon

    perturbed = df.copy()
    perturbed.loc[perturbed.index > origin_pos, "demand_mw"] += 500.0

    base = build_samples(df, horizon).set_index("timestamp")
    pert = build_samples(perturbed, horizon).set_index("timestamp")
    t = df["timestamp"].iloc[target_pos]

    pd.testing.assert_series_equal(base.loc[t, FEATURES], pert.loc[t, FEATURES])


def test_horizon_features_are_available_at_origin(df):
    """Para h=48 el rezago de misma hora debe ser de hace dos días, no de ayer."""
    samples = build_samples(df, horizon=48).set_index("timestamp")
    demand = df.set_index("timestamp")["demand_mw"]
    t = samples.index[1000]
    assert samples.loc[t, "same_hour_lag"] == demand.loc[t - pd.Timedelta(hours=48)]
    assert samples.loc[t, "last_obs"] == demand.loc[t - pd.Timedelta(hours=48)]


@pytest.mark.parametrize("gap", [0, 24, 168])
def test_gap_separates_train_and_test(df, gap):
    samples = build_samples(df, horizon=1)
    train, test = split_for_context(samples, Contexto(None, gap, 1))
    test_start = test["timestamp"].min()
    assert len(test) == TEST_HOURS
    assert train["timestamp"].max() == test_start - pd.Timedelta(hours=1 + gap)


@pytest.mark.parametrize("weeks", [1, 2, 3])
def test_window_has_exact_number_of_weeks(df, weeks):
    samples = build_samples(df, horizon=1)
    train, _ = split_for_context(samples, Contexto(weeks, 24, 1))
    assert len(train) == 168 * weeks
    span = train["timestamp"].max() - train["timestamp"].min()
    assert span == pd.Timedelta(hours=168 * weeks - 1)


def test_test_set_is_identical_across_contexts(df):
    """Todas las configuraciones se comparan sobre las mismas horas de prueba."""
    for horizon in [1, 24, 168]:
        samples = build_samples(df, horizon)
        reference = None
        for weeks in [1, None]:
            for gap in [0, 168]:
                _, test = split_for_context(samples, Contexto(weeks, gap, horizon))
                stamps = test["timestamp"].reset_index(drop=True)
                if reference is None:
                    reference = stamps
                pd.testing.assert_series_equal(stamps, reference)


def test_run_context_returns_finite_metrics(df):
    samples = build_samples(df, horizon=24)
    rows, test, predictions = run_context(samples, Contexto(1, 0, 24))
    assert [r["modelo"] for r in rows] == ["Línea base estacional", "Regresión lineal", "Bosque aleatorio"]
    for r in rows:
        assert np.isfinite(r["MAE_MW"]) and np.isfinite(r["RMSE_MW"]) and np.isfinite(r["sMAPE_pct"])
        assert r["MAE_MW"] <= r["RMSE_MW"] + 1e-9
        assert r["n_test"] == TEST_HOURS
        assert r["n_train"] == 168
    assert len(predictions["Bosque aleatorio"]) == len(test)


def test_load_data_rejects_gaps_in_series(tmp_path):
    bad = pd.DataFrame(
        {
            "timestamp": ["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 03:00"],
            "demand_mw": [1.0, 2.0, 3.0],
            "temperature_c": [1.0, 1.0, 1.0],
            "humidity_pct": [50.0, 50.0, 50.0],
            "holiday": [0, 0, 0],
            "hour": [0, 1, 3],
            "day_of_week": [0, 0, 0],
        }
    )
    path = tmp_path / "bad.csv"
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError, match="horaria"):
        load_data(path)
