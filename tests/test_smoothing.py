import numpy as np
import pandas as pd
import pytest

from demand_replenishment.smoothing import (
    INIT_DAYS,
    SEASON,
    Params,
    State,
    add_es_best,
    fit,
    forecast,
    forecasts_at_origins,
    pick_best,
    run,
)


def _p(n, alpha=0.3, beta=0.1, phi=1.0, gamma=0.1):
    return Params(*(np.full(n, v, dtype=float) for v in (alpha, beta, phi, gamma)))


def test_ses_matches_hand_calculation():
    d = np.array([[10.0, 12.0, 9.0]])
    state = State(np.array([10.0]), np.zeros(1), np.zeros((1, SEASON)), 0)
    f, end = run(d, _p(1, alpha=0.5), "SES", state)
    # level: 10 -> 10 -> 11 -> 10; each forecast is the previous level
    np.testing.assert_allclose(f[0], [10.0, 10.0, 11.0])
    np.testing.assert_allclose(end.level, [10.0])
    np.testing.assert_allclose(forecast(end, _p(1), "SES", 3)[0], [10.0, 10.0, 10.0])


def test_holt_is_exact_on_a_straight_line():
    t = np.arange(60, dtype=float)
    d = (5 + 2 * t)[None, :]
    state = State(np.array([5.0 - 2.0]), np.array([2.0]), np.zeros((1, SEASON)), 0)
    f, end = run(d, _p(1), "Holt", state)
    np.testing.assert_allclose(f, d)
    np.testing.assert_allclose(forecast(end, _p(1), "Holt", 3)[0], 5 + 2 * np.arange(60, 63))


def test_damped_with_phi_one_equals_holt():
    rng = np.random.default_rng(0)
    d = rng.poisson(4, size=(3, 90)).astype(float)
    holt, _ = run(d, _p(3), "Holt")
    damped, _ = run(d, _p(3, phi=1.0), "Damped")
    np.testing.assert_allclose(holt, damped)


def test_damped_forecast_flattens():
    state = State(np.array([10.0]), np.array([1.0]), np.zeros((1, SEASON)), 0)
    fc = forecast(state, _p(1, phi=0.5), "Damped", 30)[0]
    assert fc[-1] == pytest.approx(10 + 1.0, abs=1e-6)  # 0.5 + 0.25 + ... -> 1


def test_holt_winters_learns_a_pure_weekly_pattern():
    pattern = np.array([2, 2, 3, 3, 4, 8, 6], dtype=float)
    d = np.tile(pattern, 20)[None, :]
    f, end = run(d, _p(1, alpha=0.2, beta=0.05, phi=0.98, gamma=0.2), "HoltWinters")
    np.testing.assert_allclose(f[0, INIT_DAYS:], d[0, INIT_DAYS:], atol=1e-9)
    nxt = forecast(end, _p(1, phi=0.98), "HoltWinters", 7)[0]
    np.testing.assert_allclose(nxt, pattern, atol=1e-9)


def test_missing_days_do_not_update_the_state():
    d = np.array([[5.0, 5.0, np.nan, np.nan, 5.0]])
    state = State(np.array([4.0]), np.zeros(1), np.zeros((1, SEASON)), 0)
    full, _ = run(d[:, [0, 1, 4]], _p(1), "SES", state)
    gaps, _ = run(d, _p(1), "SES", state)
    np.testing.assert_allclose(gaps[0, [0, 1, 4]], full[0])


def test_fit_picks_a_small_alpha_for_noise_and_a_large_one_for_a_level_shift():
    rng = np.random.default_rng(1)
    noise = 10 + rng.normal(0, 3, 300)
    shift = np.r_[np.full(150, 5.0), np.full(150, 20.0)] + rng.normal(0, 0.2, 300)
    params, mae = fit(np.vstack([noise, shift]), "SES")
    assert params.alpha[0] < params.alpha[1]
    assert np.all(np.isfinite(mae))


def test_forecasts_at_origins_use_no_future_data():
    dates = pd.date_range("2020-01-01", periods=80)
    rng = np.random.default_rng(2)
    values = rng.poisson(5, size=(2, 80)).astype(float)
    demand = pd.DataFrame(values, index=["a", "b"], columns=dates)
    params = {"SES": _p(2)}
    origin = dates[50]
    before = forecasts_at_origins(demand, params, 0, [origin], 5)
    changed = demand.copy()
    changed.iloc[:, 51:] = 1000.0  # the future must not matter
    after = forecasts_at_origins(changed, params, 0, [origin], 5)
    pd.testing.assert_frame_equal(before, after)
    assert len(before) == 2 * 5


def test_pick_best_and_es_best_column():
    rows = []
    for item, good in (("a", "SES"), ("b", "Holt")):
        for step in (1, 2):
            rows.append(
                {
                    "item_id": item,
                    "origin": pd.Timestamp("2020-01-01"),
                    "step": step,
                    "actual": 5.0,
                    "SES": 5.0 if good == "SES" else 9.0,
                    "Holt": 5.0 if good == "Holt" else 9.0,
                    "Damped": 7.0,
                    "SeasonalES": 7.0,
                    "HoltWinters": 7.0,
                }
            )
    fc = pd.DataFrame(rows)
    choice = pick_best(fc)
    assert choice.to_dict() == {"a": "SES", "b": "Holt"}
    assert (add_es_best(fc, choice)["ESBest"] == 5.0).all()


def test_ses_agrees_with_statsforecast_after_burn_in():
    from statsforecast.models import SimpleExponentialSmoothing

    rng = np.random.default_rng(3)
    y = rng.poisson(6, 200).astype(float)
    ours = forecast(run(y[None, :], _p(1, alpha=0.3), "SES")[1], _p(1), "SES", 1)[0, 0]
    theirs = SimpleExponentialSmoothing(alpha=0.3).forecast(y=y, h=1)["mean"][0]
    assert ours == pytest.approx(theirs, rel=1e-6)  # start-up differs by 0.7^200
