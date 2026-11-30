"""Reusable, schema-aware DataFrame transformations for inference pipelines.

No application-specific feature names, target access, or fit-time statistics.
All transformations preserve row order and leave the caller's input unchanged.
"""
import numpy as np
import pandas as pd
from scipy.special import logit

from pier_ds_utils.transformer import BaseCustomTransformer


def _frame(X):
    if not isinstance(X, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")
    if not X.columns.is_unique:
        raise ValueError("Input column names must be unique")
    return X


class ColumnSelector(BaseCustomTransformer):
    """Select/reorder columns, optionally rename them, and return a copy.

    columns=None selects all input columns. Unknown columns and duplicate
    output names raise; extra input columns are dropped when columns is set.
    This also provides an explicit identity instead of sklearn passthrough.
    """

    def __init__(self, columns=None, rename=None):
        self.columns = columns
        self.rename = rename

    def fit(self, X, y=None):
        self.transform(_frame(X).iloc[:0])
        return self._record_input(X)

    def transform(self, X):
        X = _frame(X)
        columns = list(X.columns if self.columns is None else self.columns)
        if len(set(columns)) != len(columns):
            raise ValueError("Selected columns must be unique")
        missing = set(columns) - set(X.columns)
        if missing:
            raise ValueError(f"Required columns missing: {sorted(missing)}")
        mapping = self.rename or {}
        if set(mapping) - set(columns):
            raise ValueError("rename contains columns outside the selection")
        out = X.loc[:, columns].copy().rename(columns=mapping)
        if not out.columns.is_unique:
            raise ValueError("Output column names must be unique")
        return out

    def get_feature_names_out(self, input_features=None):
        names = (
            self.columns
            if self.columns is not None
            else super().get_feature_names_out(input_features)
        )
        mapping = self.rename or {}
        return np.asarray([mapping.get(name, name) for name in names], dtype=object)


class NumericTransformer(BaseCustomTransformer):
    """Convert selected input values to numbers, with explicit invalid handling.

    errors is 'coerce' (invalid -> NaN) or 'raise'. Infinite values can be
    replaced with NaN. Input columns are usually selected by ColumnTransformer.
    """

    def __init__(self, errors="coerce", replace_infinite=True, dtype="float64"):
        self.errors = errors
        self.replace_infinite = replace_infinite
        self.dtype = dtype

    def fit(self, X, y=None):
        self.transform(_frame(X).iloc[:0])
        return self._record_input(X)

    def transform(self, X):
        if self.errors not in {"coerce", "raise"}:
            raise ValueError("errors must be 'coerce' or 'raise'")
        out = _frame(X).apply(pd.to_numeric, errors=self.errors).astype(self.dtype)
        return out.replace([np.inf, -np.inf], np.nan) if self.replace_infinite else out


class StringTransformer(BaseCustomTransformer):
    """Convert selected columns to strings; preserve nulls as np.nan.

    columns=None applies to every input column. Other columns pass through
    unchanged. Empty strings are mapped to NaN after optional strip/lowercase.
    Output is object dtype, suitable for SimpleImputer and OneHotEncoder.
    """

    def __init__(self, columns=None, strip=True, empty_to_nan=True, lowercase=False):
        self.columns = columns
        self.strip = strip
        self.empty_to_nan = empty_to_nan
        self.lowercase = lowercase

    def fit(self, X, y=None):
        self.transform(_frame(X).iloc[:0])
        return self._record_input(X)

    def _convert(self, value):
        if pd.isna(value):
            return np.nan
        text = str(value)
        if self.strip:
            text = text.strip()
        if self.lowercase:
            text = text.lower()
        return np.nan if self.empty_to_nan and text == "" else text

    def transform(self, X):
        out = _frame(X).copy()
        columns = list(out.columns if self.columns is None else self.columns)
        missing = set(columns) - set(out.columns)
        if missing:
            raise ValueError(f"Required columns missing: {sorted(missing)}")
        for column in columns:
            out[column] = out[column].map(self._convert).astype(object)
        return out


class MissingCountTransformer(BaseCustomTransformer):
    """Number (or fraction) of null input columns per row, as one float column.

    One selected column yields its missing-value indicator. No statistics are
    learned, so the count always refers only to the supplied columns.
    """

    def __init__(self, output_column="missing_count", normalize=False):
        self.output_column = output_column
        self.normalize = normalize

    def fit(self, X, y=None):
        self.transform(_frame(X).iloc[:0])
        return self._record_input(X)

    def transform(self, X):
        X = _frame(X)
        if X.shape[1] == 0:
            raise ValueError("At least one input column is required")
        values = X.isna().sum(axis=1).astype(float)
        if self.normalize:
            values /= X.shape[1]
        return pd.DataFrame({self.output_column: values}, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([self.output_column], dtype=object)


class LogitTransformer(BaseCustomTransformer):
    """Clip probabilities to [epsilon, 1-epsilon], then apply the log odds.

    Converts to float64 before clipping, including float32 tree probabilities.
    Accepts 2-D arrays or DataFrames; preserves the input container and schema.
    """

    def __init__(self, epsilon=1e-12):
        self.epsilon = epsilon

    def fit(self, X, y=None):
        self.transform(X)
        return self._record_input(X)

    def transform(self, X):
        if (
            not np.isfinite(self.epsilon)
            or not 0 < self.epsilon < 0.5
            or 1 - self.epsilon == 1
        ):
            raise ValueError("epsilon must be finite and between 0 and 0.5")
        values = np.asarray(X, dtype=float)
        if values.ndim != 2:
            raise ValueError("Expected a 2-D probability matrix")
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError("Probabilities must be finite and between 0 and 1")
        transformed = logit(np.clip(values, self.epsilon, 1 - self.epsilon))
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(transformed, index=X.index, columns=X.columns)
        return transformed
