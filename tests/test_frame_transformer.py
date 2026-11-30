import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from pier_ds_utils.frame_transformer import (
    ColumnSelector,
    LogitTransformer,
    MissingCountTransformer,
    NumericTransformer,
    StringTransformer,
)
from pier_ds_utils.transformer import (
    BoundariesTransformer,
    CustomDiscreteCategorizer,
    CustomIntervalCategorizer,
    CustomMathOperationByConstant,
    LogTransformer,
)


def test_numeric_coercion_nulls_and_non_mutation():
    values = pd.DataFrame(
        {"x": [" 1 ", "", "bad", None, pd.NA, np.inf, -np.inf]}, index=range(4, 11)
    )
    original = values.copy(deep=True)
    result = NumericTransformer().fit_transform(values)
    np.testing.assert_equal(result.x.to_numpy(), [1, *[np.nan] * 6])
    pd.testing.assert_frame_equal(values, original)
    assert result.dtypes.tolist() == [np.dtype("float64")]
    assert result.index.equals(values.index)
    with pytest.raises(ValueError):
        NumericTransformer(errors="raise").fit_transform(values)
    with pytest.raises(ValueError, match="errors"):
        NumericTransformer(errors="ignore").transform(values)
    assert np.isinf(
        NumericTransformer(replace_infinite=False).transform(values).x.iloc[-1]
    )


def test_strings_preserve_nulls_and_unselected_columns():
    values = pd.DataFrame(
        {"text": [" A ", "", " ", None, pd.NA, 1.0], "number": range(6)}
    )
    result = StringTransformer(columns=["text"], lowercase=True).fit_transform(values)
    assert result.text.iloc[0] == "a" and result.text.iloc[-1] == "1.0"
    assert result.text.iloc[1:5].isna().all()
    pd.testing.assert_series_equal(result.number, values.number)
    keep = StringTransformer(
        columns=["text"], strip=False, empty_to_nan=False
    ).transform(values)
    assert keep.text.iloc[:3].tolist() == [" A ", "", " "]
    assert values.text.iloc[0] == " A "
    with pytest.raises(ValueError, match="missing"):
        StringTransformer(columns=["absent"]).transform(values)


def test_select_reorder_rename_and_copy():
    values = pd.DataFrame({"a": [1, 2], "b": [3, 4], "extra": [5, 6]}, index=[7, 5])
    selector = ColumnSelector(["b", "a"], rename={"b": "renamed"})
    result = selector.fit_transform(values)
    assert result.columns.tolist() == ["renamed", "a"]
    assert selector.get_feature_names_out().tolist() == result.columns.tolist()
    result.iloc[0, 0] = 999
    assert values.b.iloc[0] == 3
    assert clone(selector).get_params() == selector.get_params()
    selector.set_params(columns=["a"], rename=None)
    assert selector.transform(values).columns.tolist() == ["a"]


@pytest.mark.parametrize(
    "selector",
    [
        ColumnSelector(["absent"]),
        ColumnSelector(["a", "a"]),
        ColumnSelector(["a"], rename={"wrong": "x"}),
        ColumnSelector(["a", "b"], rename={"a": "b"}),
    ],
)
def test_column_selector_invalid_schema(selector):
    with pytest.raises(ValueError):
        selector.fit_transform(pd.DataFrame({"a": [1], "b": [2]}))


@pytest.mark.parametrize(
    "transformer",
    [
        ColumnSelector(),
        NumericTransformer(),
        StringTransformer(),
        MissingCountTransformer(),
    ],
)
def test_frame_schema_rejects_ambiguous_or_non_frame_inputs(transformer):
    with pytest.raises(TypeError, match="DataFrame"):
        transformer.fit(np.array([[1, 2]]))
    with pytest.raises(ValueError, match="unique"):
        transformer.transform(pd.DataFrame([[1, 2]], columns=["x", "x"]))


def test_missing_counts_fraction_indicator_and_empty_inputs():
    values = pd.DataFrame(
        {"a": [np.nan, 1, np.nan], "b": [None, "", "x"]}, index=[8, 4, 3]
    )
    count = MissingCountTransformer("n").fit_transform(values)
    assert count.n.tolist() == [2.0, 0.0, 1.0]
    assert count.index.equals(values.index)
    assert MissingCountTransformer("n", normalize=True).transform(
        values
    ).n.tolist() == [1.0, 0.0, 0.5]
    assert MissingCountTransformer("flag").transform(values[["a"]]).flag.tolist() == [
        1.0,
        0.0,
        1.0,
    ]
    with pytest.raises(ValueError, match="At least one"):
        MissingCountTransformer().transform(values.iloc[:, :0])


def test_native_composition_feature_names_and_serialization():
    values = pd.DataFrame(
        {"amount": ["100", None, "300"], "name": [" A ", "", "B"]}, index=[3, 1, 8]
    )
    normalize = ColumnTransformer(
        [
            ("numeric", NumericTransformer(), ["amount"]),
            ("text", StringTransformer(), ["name"]),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    derive = ColumnTransformer(
        [
            ("raw", ColumnSelector(), ["name"]),
            (
                "log",
                Pipeline(
                    [
                        (
                            "divide",
                            CustomMathOperationByConstant(
                                "division", "amount", 100, "amount"
                            ),
                        ),
                        (
                            "log1p",
                            LogTransformer(offset=1, output_columns=["log_amount"]),
                        ),
                    ]
                ),
                ["amount"],
            ),
            ("missing", MissingCountTransformer("missing"), ["amount", "name"]),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    pipe = Pipeline([("normalize", normalize), ("derive", derive)])
    transformed = pipe.fit_transform(values)
    assert pipe.get_feature_names_out().tolist() == ["name", "log_amount", "missing"]
    pd.testing.assert_frame_equal(
        pickle.loads(pickle.dumps(pipe)).transform(values), transformed
    )
    pd.testing.assert_frame_equal(clone(pipe).fit_transform(values), transformed)
    assert transformed.index.equals(values.index)


@pytest.mark.parametrize(
    "closed,expected",
    [
        ("left", ["inside", "inside", None]),
        ("right", [None, "inside", "inside"]),
        ("both", ["inside", "inside", "inside"]),
        ("neither", [None, "inside", None]),
    ],
)
def test_interval_boundary_modes(closed, expected):
    values = pd.DataFrame({"x": [0.0, 0.5, 1.0, np.nan]})
    categorizer = CustomIntervalCategorizer("x", [(0, 1)], ["inside"], closed=closed)
    result = categorizer.fit_transform(values)
    assert result.x.iloc[:3].where(result.x.notna(), None).tolist() == expected
    assert pd.isna(result.x.iloc[-1])
    assert values.x.iloc[0] == 0
    assert categorizer.get_feature_names_out().tolist() == ["x"]


def test_interval_legacy_default_and_parameter_changes():
    values = pd.DataFrame({"x": [0.0, 1.0]})
    categorizer = CustomIntervalCategorizer("x", [(0, 1)], ["inside"])
    del categorizer._closed  # Simulate artifacts created before the new parameter.
    assert categorizer.transform(values).x.iloc[0] == "inside"
    assert clone(categorizer).get_params()["closed"] == "left"
    categorizer.set_params(closed="right")
    assert categorizer.transform(values).x.iloc[1] == "inside"
    with pytest.raises(ValueError, match="closed"):
        categorizer.set_params(closed="invalid").transform(values)


def test_log1p_accuracy_names_and_legacy_default():
    values = pd.DataFrame({"x": [0.0, 1e-20, 1.0, np.nan]})
    transformer = LogTransformer(offset=1, output_columns=["log_x"])
    result = transformer.fit_transform(values)
    np.testing.assert_array_equal(
        result.log_x.to_numpy(), np.log1p(values.x.to_numpy())
    )
    assert result.log_x.iloc[1] > 0  # log(1 + x) would lose this small positive value.
    assert transformer.get_feature_names_out().tolist() == ["log_x"]
    old = LogTransformer()
    del old.offset
    del old.output_columns
    np.testing.assert_array_equal(old.transform(values + 1), np.log(values + 1))
    assert clone(old).get_params() == {"offset": 0.0, "output_columns": None}
    with pytest.raises(ValueError, match="output_columns"):
        LogTransformer(output_columns=["a", "b"]).transform(values)
    with pytest.raises(ValueError, match="offset"):
        LogTransformer(offset=np.inf).transform(values)


def test_existing_component_parameter_updates_are_effective():
    values = pd.DataFrame({"x": [1.0, 3.0]})
    operation = CustomMathOperationByConstant("addition", "x", 1, "out").set_params(
        constant=2
    )
    assert operation.fit_transform(values).out.tolist() == [3.0, 5.0]
    assert operation.get_feature_names_out().tolist() == ["x", "out"]
    assert values.columns.tolist() == ["x"]
    bounds = BoundariesTransformer(0, 10).set_params(lower_bound=2)
    assert bounds.transform(values).x.tolist() == [2.0, 3.0]
    categories = CustomDiscreteCategorizer("x", [[1]], ["a"])
    assert clone(categories).get_params()["column"] == "x"


def test_private_parameter_sync_respects_public_property_setters():
    from pier_ds_utils.predictor import StaticGLM

    model = StaticGLM({"x": 1}).set_params(coefficients_map={"x": 2}, constant=3)
    assert model.coefficients_map == {"x": 2.0}
    assert isinstance(model.coefficients_map["x"], float)
    assert isinstance(model.constant, float)


def test_logit_endpoints_float64_dataframe_and_serialization():
    values = np.array([[0.0], [0.25], [1.0]], dtype=np.float32)
    transformer = LogitTransformer().fit(values)
    expected = logit(np.clip(values.astype(float), 1e-12, 1 - 1e-12))
    np.testing.assert_array_equal(transformer.transform(values), expected)
    frame = pd.DataFrame(values, columns=["p"], index=[7, 2, 4])
    result = transformer.transform(frame)
    assert result.index.equals(frame.index) and result.columns.equals(frame.columns)
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(transformer)).transform(values), expected
    )


@pytest.mark.parametrize("epsilon", [0, -0.1, 0.5, 1, np.nan, 1e-30])
def test_logit_rejects_invalid_epsilon(epsilon):
    with pytest.raises(ValueError, match="epsilon"):
        LogitTransformer(epsilon).transform(np.array([[0.2]]))


@pytest.mark.parametrize(
    "values",
    [np.array([0.5]), np.array([[np.nan]]), np.array([[2.0]]), np.array([[-0.1]])],
)
def test_logit_rejects_invalid_probabilities(values):
    with pytest.raises(ValueError):
        LogitTransformer().transform(values)
