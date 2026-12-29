"""Correctness tests for the custom exact SHAP implementation.

Each test checks the code against an answer calculated independently:
closed-form results for simple functions, and a brute-force calculation that averages over
every possible ordering of inputs (the textbook definition of Shapley values).
"""

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from hdb import config
from hdb import explain as X


def brute_force_shapley(f, x, background):
    """Textbook definition: average marginal contribution over all M! orderings."""
    m = len(x)

    def v(subset):
        rows = background.copy()
        idx = list(subset)
        rows[:, idx] = x[idx]
        return f(rows).mean()

    phi = np.zeros(m)
    perms = list(itertools.permutations(range(m)))
    for order in perms:
        seen = []
        for i in order:
            phi[i] += v(seen + [i]) - v(seen)
            seen.append(i)
    return phi / len(perms)


def test_weight_matrix_efficiency_property():
    masks = X.coalition_masks(4)
    w = X.shapley_weight_matrix(masks)
    total = w.sum(axis=0)  # summing all inputs' SHAP gives v(full) - v(empty)
    full = masks.all(axis=1)
    empty = ~masks.any(axis=1)
    assert np.allclose(total[full], 1) and np.allclose(total[empty], -1)
    assert np.allclose(total[~full & ~empty], 0)


def test_linear_function_closed_form():
    rng = np.random.default_rng(0)
    w = np.array([2.0, -1.0, 0.5, 3.0, 0.0])
    bg = rng.normal(size=(20, 5))
    x = rng.normal(size=5)
    phi = X.ExactShapley(lambda a: a @ w, bg).shap_values(x)[0]
    assert np.allclose(phi, w * (x - bg.mean(axis=0)))


def test_product_function_closed_form():
    bg = np.array([[1.0, 2.0]])
    x = np.array([3.0, 5.0])
    phi = X.ExactShapley(lambda a: a[:, 0] * a[:, 1], bg).shap_values(x)[0]
    # phi_0 = (x0 - b0)(x1 + b1) / 2, phi_1 = (x1 - b1)(x0 + b0) / 2
    assert np.allclose(phi, [(3 - 1) * (5 + 2) / 2, (5 - 2) * (3 + 1) / 2])


def test_matches_brute_force_on_nonlinear_function():
    rng = np.random.default_rng(1)

    def f(a):
        return np.sin(a[:, 0]) * a[:, 1] + np.maximum(a[:, 2], 0) ** 2 - a[:, 3] * a[:, 0]

    bg = rng.normal(size=(7, 4))
    for _ in range(3):
        x = rng.normal(size=4)
        exact = X.ExactShapley(f, bg).shap_values(x)[0]
        assert np.allclose(exact, brute_force_shapley(f, x, bg), atol=1e-12)


def test_additivity_dummy_and_symmetry():
    rng = np.random.default_rng(2)
    bg = rng.normal(size=(10, 3))
    bg[:, 1] = bg[:, 0]  # symmetry also needs the background to treat inputs 0 and 1 alike

    def f(a):
        return a[:, 0] * a[:, 1] + 0 * a[:, 2]  # input 2 unused; inputs 0 and 1 symmetric

    engine = X.ExactShapley(f, bg)
    x = np.array([1.5, 1.5, 9.0])
    phi = engine.shap_values(x)[0]
    assert engine.base_value + phi.sum() == pytest.approx(f(x[None])[0])
    assert phi[2] == pytest.approx(0.0, abs=1e-12)
    assert phi[0] == pytest.approx(phi[1])


def test_batching_gives_same_result():
    rng = np.random.default_rng(3)
    bg = rng.normal(size=(15, 4))
    xs = rng.normal(size=(3, 4))

    def f(a):
        return np.exp(a[:, 0]) - a[:, 1] * a[:, 2] + a[:, 3]

    a = X.ExactShapley(f, bg).shap_values(xs)
    b = X.ExactShapley(f, bg, max_rows_per_call=7).shap_values(xs)
    assert np.allclose(a, b)


def test_input_validation():
    with pytest.raises(ValueError):
        X.ExactShapley(lambda a: a.sum(axis=1), np.empty((0, 3)))
    engine = X.ExactShapley(lambda a: a.sum(axis=1), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        engine.shap_values(np.zeros(4))


def test_dollar_steps_add_up_to_prediction():
    expl = X.Explanation(["a", "b", "c"], base_value=math.log(500_000),
                         values=np.array([[0.10, -0.05, 0.20]]),
                         raw_prediction=np.array([math.log(500_000) + 0.25]))
    steps = X.dollar_steps(expl, 0)
    assert steps["dollar_effect"].sum() == pytest.approx(expl.predicted_price[0] - 500_000)
    assert steps["feature"].tolist() == ["c", "a", "b"]  # largest effect first
    assert steps.set_index("feature").loc["a", "pct_effect"] == pytest.approx(
        (math.exp(0.10) - 1) * 100)


class _SumModel:
    def predict(self, df):
        return df["a"].to_numpy() * 100 + 1000


def test_permutation_importance_detects_used_and_unused_inputs():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
    df["resale_price"] = df["a"] * 100 + 1000
    out = X.permutation_importance_mae(_SumModel(), df, {"a": ["a"], "b": ["b"]}, n_repeats=3)
    res = out.set_index("input")
    assert res.loc["a", "mae_increase"] > 50
    assert res.loc["b", "mae_increase"] == pytest.approx(0.0)


MODEL = config.PROJECT_ROOT / "models" / "gradient_boosting.joblib"


@pytest.mark.skipif(not MODEL.exists()
                    or not (config.PROCESSED_DIR / config.RESALE_RECENT_FILE).exists(),
                    reason="Milestone 4 comparison model is local only (not committed)")
def test_milestone4_model_shap_adds_up_to_prediction():
    """Historical check on the earlier 9-input model (kept locally for comparison only).
    The production model is covered by test_selected_model_shap_adds_up_to_prediction."""
    import joblib

    from hdb import eda
    from hdb import features as F

    model = joblib.load(MODEL)
    data = F.prepare_model_data(eda.load_resale(), eda.load_price_index())
    background = X.sample_background(data[data["year"] <= 2025], size=20, seed=0)
    explainer = X.ModelExplainer(model, background)
    rows = data[data["year"] == 2026].sample(3, random_state=1)
    expl = explainer.explain(rows)
    # explained output is exactly the model's log-price prediction
    assert np.allclose(np.exp(expl.raw_prediction), model.predict(rows))
    assert expl.additivity_error() < 1e-8
    assert explainer.features == ["town", "flat_type", "flat_model", "floor_area_sqm",
                                  "storey_mid", "remaining_lease_years", "lease_commence_year",
                                  "time_index", "rpi_lag1"]


@pytest.mark.skipif(not (config.REPORTS_DIR / "selected_model" / "metadata.json").exists(),
                    reason="selected model not built")
def test_selected_model_shap_adds_up_to_prediction():
    """Production model: SHAP values add up exactly to its predictions."""
    from hdb import eda
    from hdb import features as F
    from hdb.selection import load_selected

    model, meta = load_selected()
    data = F.prepare_model_data(eda.load_resale(), eda.load_price_index())
    background = X.sample_background(data[data["year"] <= 2025], size=20, seed=0)
    explainer = X.ModelExplainer(model, background)
    rows = data[data["year"] == 2026].sample(3, random_state=1)
    expl = explainer.explain(rows)
    assert np.allclose(np.exp(expl.raw_prediction), model.predict(rows))
    assert expl.additivity_error() < 1e-8
    assert explainer.features == meta["encoded_feature_order"]


def test_repeated_rows_are_asked_once_and_the_answer_is_the_same():
    rng = np.random.default_rng(4)
    bg = rng.integers(0, 3, size=(30, 5)).astype(float)
    x = np.array([1.0, 2.0, 0.0, 1.0, 2.0])
    asked = []

    def f(a):
        asked.append(len(a))
        return np.exp(a[:, 0] * 0.3) * a[:, 1] + a[:, 2] * a[:, 3] - a[:, 4] ** 2

    engine = X.ExactShapley(f, bg)
    asked.clear()
    phi = engine.shap_values(x)[0]
    assert sum(asked) < 2 ** 5 * len(bg)
    assert np.allclose(phi, brute_force_shapley(f, x, bg))
