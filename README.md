# Data Science Utils

A toolkit for day-to-day DS tasks such as using custom transformers or
estimators.

Found a bug or have a feature request?
[Open an issue](https://github.com/pier-digital/pier-ds-utils/issues/new/choose)!

## Explicit inference pipelines

The components in `pier_ds_utils.frame_transformer` let a pipeline describe its
prediction steps without embedding application functions in `FunctionTransformer`.
They accept pandas DataFrames, preserve row order/index, and do not mutate inputs.

| Component | Behavior |
| --- | --- |
| `ColumnSelector(columns=None, rename=None)` | Select/reorder/rename columns; a copy with all columns when `columns=None`. Missing required columns raise. |
| `NumericTransformer(errors="coerce", replace_infinite=True, dtype="float64")` | Convert numeric values and handle invalid or infinite values explicitly. |
| `StringTransformer(columns=None, strip=True, empty_to_nan=True, lowercase=False)` | Convert selected columns to strings while preserving missing values. |
| `MissingCountTransformer(output_column="missing_count", normalize=False)` | Count missing inputs per row, or return their fraction. A single input gives a missingness indicator. |
| `LogitTransformer(epsilon=1e-12)` | Convert to float64, clip probabilities, then calculate log odds. Also accepts 2-D arrays. |

Existing components support additional inference use cases:

- `LogTransformer(offset=1, output_columns=None)` uses `np.log1p` without losing
  accuracy near zero. The default `offset=0` retains the original `log(x)`.
- `CustomIntervalCategorizer(..., closed="right")` supports `(a, b]` intervals.
  The default remains `closed="left"`, or `[a, b)`. `both` and `neither` are also
  supported; if intervals overlap, the last matching interval still wins.
- `PredictProbaSelector(model, column=1).transform(X)` returns a 2-D probability
  column for a subsequent pipeline step. Its existing `predict_proba` output is
  retained. `column=None` in `transform` keeps all probability columns.
- `ProbabilityClipClassifier(model, epsilon=1e-12)` bounds a binary classifier's
  output probabilities. It does not fit a calibration method or choose a threshold.

Example of reusable feature transformations:

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from pier_ds_utils.frame_transformer import (
    ColumnSelector, MissingCountTransformer, NumericTransformer,
)
from pier_ds_utils.transformer import LogTransformer

features = Pipeline([
    ("numeric", NumericTransformer()),
    ("derive", ColumnTransformer([
        ("original", ColumnSelector(), ["amount", "duration"]),
        ("log", LogTransformer(offset=1, output_columns=["log_amount"]), ["amount"]),
        ("missing", MissingCountTransformer("missing_count"), ["amount", "duration"]),
    ], verbose_feature_names_out=False).set_output(transform="pandas")),
])
```

Fit the classifier and calibrator on their respective training partitions
outside the inference graph. With scikit-learn >=1.6, wrap those fitted estimators
in `FrozenEstimator` to protect them against accidental refitting:

```python
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import Pipeline
from pier_ds_utils.estimator import PredictProbaSelector, ProbabilityClipClassifier
from pier_ds_utils.frame_transformer import LogitTransformer

# fitted_features, fitted_preprocessing, fitted_classifier and fitted_sigmoid
# are fitted separately; the sigmoid expects log odds of positive probability.
inference = Pipeline([
    ("features", fitted_features),
    ("preprocessing", fitted_preprocessing),
    ("probability", PredictProbaSelector(FrozenEstimator(fitted_classifier), column=1)),
    ("logit", LogitTransformer()),
    ("calibration", ProbabilityClipClassifier(FrozenEstimator(fitted_sigmoid))),
])
probability = inference.predict_proba(input_frame)[:, 1]
decision = probability >= threshold  # Policy chosen outside the inference graph.
```

Use matching class order when selecting a probability column. Missing values,
interval boundaries and numerical clipping are explicit parameters, so these
choices can be validated and serialized with the model. Stateless transformations
do not learn from scoring data. `get_feature_names_out`, cloning and parameter
updates are supported by these components and the extended existing transformers.

## Usage

First, import the library:

```python
import pier_ds_utils as ds
```

### Transformers

#### CustomDiscreteCategorizer

```python
discrete_categorizer = ds.transformer.CustomDiscreteCategorizer(
        column="input_col_name",
        categories=[["my_category_value_1", "my_category_value_2"], ["my_category_value_3"]],
        labels=["label_1", "label_2"],
        default_value="a-default-value",
        output_column="output_col_name",
    )
```

#### CustomIntervalCategorizer

```python
interval_categorizer = ds.transformer.CustomIntervalCategorizer(
    column="price",
    intervals=[(6700000, sys.maxsize)],
    labels=["gt_67k"],
    default_value="lt_67k",
    output_column="cat_price",
    output_type="object",  # optional, dtype of the output column (default: "object")
)
```

#### CustomIntervalCategorizerByCategory

```python
interval_categorizer_by_category = ds.transformer.CustomIntervalCategorizerByCategory(
    category_column: "category",
    interval_categorizers: {
        "category_1": CustomIntervalCategorizer(
            column="price",
            intervals=[(6700000, sys.maxsize)],
            labels=["gt_67k"],
            default_value="lt_67k",
            output_column="cat_price",
        ),
        "category_2": CustomIntervalCategorizer(
            column="price",
            intervals=[(0, 1000000)],
            labels=["lt_1M"],
            default_value="gt_1M",
            output_column="cat_price",
        ),
    },
    output_column = "cat_price",
)
```

#### CustomMathOperation

```python
math_operation = ds.transformer.CustomMathOperation(
    operation="multiplication",  # also accepts addition, subtraction, division, exponentiation
    column_a="discrete_col",
    column_b="numeric_col",
    output_column="output_col_name",
)
```

#### CustomMathOperationByConstant

```python
math_operation_by_constant = ds.transformer.CustomMathOperationByConstant(
    operation="multiplication",  # also accepts addition, subtraction, division, exponentiation
    column="numeric_col",
    constant=1.1,
    output_column="output_col_name",
    invert_order=False,  # set True to compute constant op column instead of column op constant (e.g. constant ** column for exponentiation)
)
```

#### LogTransformer

```python
log_transformer = ds.transformer.LogTransformer()
```

#### BoundariesTransformer

```python
boundaries_transformer = ds.transformer.BoundariesTransformer(
    lower_bound=0,
    upper_bound=1000000,
)
```

```python
boundaries_transformer = ds.transformer.BoundariesTransformer(
    lower_bound=0,
    upper_bound=1000000,
    lower_value=10,
    upper_value=1200000
)
```

#### CustomRounder

Rounds a numeric column up (`"up"`, ceil), down (`"down"`, floor) or to the nearest value (`"nearest"`, halves go to the nearest even number), keeping the chosen number of decimal digits. Negative `decimals` round to tens, hundreds, etc. It rounds every column it receives, so select the numeric columns beforehand.

```python
rounder = ds.transformer.CustomRounder(
    direction="up",
    decimals=1,
)
```

#### CustomBinarizer

Like scikit-learn's `Binarizer`, but with a configurable condition (`">"`, `">="`, `"="`, `"<"`, `"<="`) and configurable values. Missing values never meet the condition, so they receive `false_value`.

```python
binarizer = ds.transformer.CustomBinarizer(
    threshold=100,
    condition=">=",
    true_value="high",
    false_value="low",
)
```


### Estimators

```python
glm_wrapper = ds.estimator.GLMWrapper(...)
predict_proba_selector = ds.estimator.PredictProbaSelector(...)
```

`ClusterLabelMapper` wraps a clustering estimator and translates the cluster indexes returned by `predict` into string labels:

```python
mapper = ds.estimator.ClusterLabelMapper(
    ds.kmodes.KModes(n_clusters=2, random_state=0),
    cluster_map={0: "low_risk", 1: "high_risk"},
)
mapper.fit(df).predict(df)  # array(["low_risk", "high_risk", ...], dtype=object)
```

Indexes missing from `cluster_map` raise a `ValueError`.

### Clustering

`KModes` clusters purely categorical data; `KPrototypes` clusters mixed numeric and categorical data. Categorical columns of `KPrototypes` can be given by name (DataFrame input) or by positional index. Missing values are not supported (impute them first); categories not seen during `fit` are accepted by `predict` and simply count as mismatches.

#### KModes

```python
km = ds.kmodes.KModes(n_clusters=3, init="Cao", n_init=5, random_state=0)
labels = km.fit_predict(df[["state", "channel"]])  # all columns are categorical
km.cluster_centroids_, km.cost_
```

Every column of `X` is treated as categorical, so select the columns to cluster on before calling `fit`.

| Parameter | Default | Description |
|---|---|---|
| `n_clusters` | `8` | Number of clusters (and centroids) to form. |
| `max_iter` | `100` | Maximum number of passes over the data in a single run. A run stops earlier when no point changes cluster or the cost stops improving. |
| `cat_dissim` | `None` | Dissimilarity between rows and centroids: a callable `f(points, centroids, cl_attr_freq, cl_sizes)` returning an `(n_points, n_clusters)` matrix. `None` uses `matching_dissim` (number of columns where the values differ). `ng_dissim` (frequency based, Ng et al. 2007) is available in `pier_ds_utils.kmodes.dissim`. |
| `init` | `"Cao"` | How the initial centroids are chosen. `"Huang"` samples each column from its category frequencies (random); `"Cao"` picks dense, well separated rows (deterministic); `"random"` picks random rows; or an array of shape `(n_clusters, n_columns)` with the initial centroids, in which case only one run is made. |
| `n_init` | `10` | Number of runs with different initialisations. The run with the lowest cost is kept. |
| `verbose` | `0` | When non-zero, logs the cost and number of moves of each iteration through the `logging` module. |
| `random_state` | `None` | Seed (int or `RandomState`) for reproducible results. |
| `n_jobs` | `1` | Number of parallel jobs used to run the `n_init` initialisations. `-1` uses all cores. |

#### KPrototypes

```python
kp = ds.kmodes.KPrototypes(n_clusters=3, random_state=0,
                           categorical=["state", "channel"])  # the rest is numeric
kp.fit(df)
kp.predict(df_new)
```

The distance between a row and a centroid is `numeric_dissim + gamma * categorical_dissim`. Numeric centroids are the cluster means, categorical centroids the cluster modes.

| Parameter | Default | Description |
|---|---|---|
| `n_clusters` | `8` | Number of clusters. |
| `max_iter` | `100` | Maximum number of passes over the data in a single run (see `KModes`). |
| `num_dissim` | `None` | Dissimilarity for the numeric columns, same callable signature as `cat_dissim`. `None` uses the squared euclidean distance. Scale the numeric columns first if their ranges differ a lot. |
| `cat_dissim` | `None` | Dissimilarity for the categorical columns (see `KModes`). `None` uses `matching_dissim`. |
| `gamma` | `None` | Weight of the categorical part against the numeric part: larger values make categorical mismatches matter more. `None` uses half of the mean standard deviation of the numeric columns (available after `fit` as `gamma_`). |
| `init` | `"Cao"` | Initialisation method (see `KModes`). With `"Huang"` and `"Cao"` the categorical centroids follow the chosen method and the numeric centroids are the column means plus random noise scaled by the standard deviation; `"random"` takes both parts from the same random rows. An array must have one column per column of `X`, in their original order. |
| `n_init` | `10` | Number of runs with different initialisations; the best is kept. |
| `verbose` | `0` | When non-zero, logs each iteration. |
| `random_state` | `None` | Seed for reproducible results. |
| `n_jobs` | `1` | Number of parallel jobs for the `n_init` runs. |
| `categorical` | `None` | Required. List of the categorical columns, either all names (DataFrame input) or all positional indices; names and indices cannot be mixed. Every other column is treated as numeric. It can also be passed to `fit(X, categorical=...)`, which takes precedence. |

#### Methods and attributes

- `fit(X)`, `fit_predict(X)`: fit the model (`fit_predict` also returns the labels); `predict(X)`: assign new rows to the closest cluster. `X` is a DataFrame or a 2D array.
- `labels_`: cluster of each training row. `cluster_centroids_`: array `(n_clusters, n_columns)` with the centroids in the original column order (modes for categorical, means for numeric columns).
- `cost_`: total dissimilarity of the best run (lower is better). `n_iter_`: iterations of the best run. `epoch_costs_`: cost after each iteration.
- `gamma_` (`KPrototypes`): the weight actually used. `categorical_idx_` / `numeric_idx_`: positions of the categorical and numeric columns. `feature_names_in_` / `n_features_in_`: the columns seen in `fit`, checked again in `predict`.

### Predictors

```python
predictor = ds.predictor.StaticGLM(...)
```

Example usage:

```python
from pier_ds_utils.predictor import StaticGLM
import pandas as pd

glm = StaticGLM(
    coefficients_map={"feature1": 0.5, "feature2": 1.5},  # required
    constant=2.0,  # optional
    os_factor=1.0,  # optional
)

df = pd.DataFrame({"feature1": [1, 2], "feature2": [3, 4]})

# The predict is equivalent to:
# y = (0.5 * feature1 + 1.5 * feature2 + constant) * os_factor
print(glm.predict(df))  # Output: [7. 9.]
```

## Installation

```bash
pip install pier-ds-utils

# or

poetry add pier-ds-utils

# or

uv add pier-ds-utils
```

For a specific
[version](https://github.com/pier-digital/pier-ds-utils/releases):

```bash
pip install pier-ds-utils@_version_

# or

poetry add pier-ds-utils@_version_

# or

uv add pier-ds-utils@_version_
```

## Contributing

Contributions are welcome! Please read the
[contributing guidelines](CONTRIBUTING.md) first.
