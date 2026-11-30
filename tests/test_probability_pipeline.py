import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit
from sklearn.base import BaseEstimator, clone
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from pier_ds_utils.estimator import PredictProbaSelector, ProbabilityClipClassifier
from pier_ds_utils.frame_transformer import LogitTransformer


def binary_model():
    X = np.array([[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    return LogisticRegression().fit(X, y), X, y


def test_probability_selector_transform_fit_clone_and_names():
    model, X, y = binary_model()
    selector = PredictProbaSelector(clone(model), column=1)
    assert selector.fit(X, y) is selector
    expected = selector.model.predict_proba(X)[:, 1]
    np.testing.assert_array_equal(selector.transform(X), expected[:, None])
    assert selector.predict_proba(X) == expected.tolist()  # Preserve the previous API.
    assert selector.get_feature_names_out().tolist() == ["probability_1"]
    assert selector.transform(X).dtype == np.float64
    copied = clone(selector)
    assert isinstance(copied.model, LogisticRegression)
    copied.set_params(model__C=0.3)
    assert copied.model.C == 0.3
    assert selector.model.C == 1.0
    with pytest.raises(AttributeError):
        selector.not_an_attribute


def test_probability_selector_all_columns_dataframe_output():
    model, X, _ = binary_model()
    selector = PredictProbaSelector(model, column=None)
    np.testing.assert_array_equal(selector.transform(X), model.predict_proba(X))
    assert selector.get_feature_names_out().tolist() == [
        "probability_0",
        "probability_1",
    ]
    selector.set_output(transform="pandas")
    result = selector.transform(pd.DataFrame(X))
    # BaseCustomTransformer retains its historical pandas/no-op output behavior.
    assert result.shape == (len(X), 2)


def test_frozen_classifier_is_not_refitted(monkeypatch):
    model, X, y = binary_model()
    coefficients = model.coef_.copy()

    def fail_fit(*args, **kwargs):
        raise AssertionError("Frozen classifier must not be fitted again")

    monkeypatch.setattr(model, "fit", fail_fit)
    selector = PredictProbaSelector(FrozenEstimator(model), column=1)
    assert selector.fit(X, y) is selector
    np.testing.assert_array_equal(model.coef_, coefficients)
    assert selector.transform(X).shape == (len(X), 1)


class FixedProbabilities(BaseEstimator):
    def __init__(self, width=2):
        self.width = width
        self.classes_ = np.arange(width)

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        row = np.zeros(self.width)
        row[-1] = 1
        return np.tile(row, (len(X), 1))


def test_probability_clip_bounds_clone_and_invalid_config():
    X = np.array([[0.0], [1.0]])
    wrapper = ProbabilityClipClassifier(FixedProbabilities())
    expected = np.tile([1e-12, 1 - 1e-12], (2, 1))
    np.testing.assert_array_equal(wrapper.predict_proba(X), expected)
    np.testing.assert_allclose(wrapper.predict_proba(X).sum(axis=1), 1)
    np.testing.assert_array_equal(wrapper.predict(X), [1, 1])
    assert clone(wrapper).get_params()["epsilon"] == 1e-12
    with pytest.raises(ValueError, match="binary"):
        ProbabilityClipClassifier(FixedProbabilities(3)).predict_proba(X)
    with pytest.raises(ValueError, match="epsilon"):
        wrapper.set_params(epsilon=0).predict_proba(X)


def test_end_to_end_calibration_prediction_and_pickle():
    model, X, y = binary_model()
    p = model.predict_proba(X)[:, 1].astype(float)
    logits = logit(np.clip(p, 1e-12, 1 - 1e-12))[:, None]
    calibration = LogisticRegression().fit(logits, y)
    pipeline = Pipeline(
        [
            ("probability", PredictProbaSelector(FrozenEstimator(model), column=1)),
            ("logit", LogitTransformer()),
            ("calibration", ProbabilityClipClassifier(FrozenEstimator(calibration))),
        ]
    )
    expected = np.clip(calibration.predict_proba(logits), 1e-12, 1 - 1e-12)
    np.testing.assert_array_equal(pipeline.predict_proba(X), expected)
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(pipeline)).predict_proba(X), expected
    )
    np.testing.assert_array_equal(clone(pipeline).predict_proba(X), expected)
