# Apply transformers to columns of a data frame

Follows `sklearn.compose.ColumnTransformer`: each transformer is fitted
on its own columns, and the results are placed side by side. This is how
mixed tables are prepared, for example scaling the numeric columns and
one-hot encoding the text and factor columns of the same data frame, and
it can be the first step of a
[Pipeline](https://rprodigest.github.io/sklearnR/reference/Pipeline.md).

## Usage

``` r
make_column_transformer(
  ...,
  remainder = "drop",
  sparse_threshold = 0.3,
  n_jobs = NULL,
  verbose_feature_names_out = TRUE
)
```

## Arguments

- ...:

  For `make_column_transformer()`, one `list(transformer, columns)` per
  transformer.

- remainder, sparse_threshold, n_jobs, verbose_feature_names_out:

  See Construction.

## Construction

`ColumnTransformer$new(transformers, remainder = "drop", sparse_threshold = 0.3, n_jobs = NULL, transformer_weights = NULL, verbose_feature_names_out = TRUE)`

`make_column_transformer(..., remainder = "drop", sparse_threshold = 0.3, n_jobs = NULL, verbose_feature_names_out = TRUE)`
names the transformers for you, after their class in lower case, as
scikit-learn does.

- `transformers`: a list with one entry per transformer, each
  `list(name, transformer, columns)`; or a named list of
  `list(transformer, columns)`. For `make_column_transformer()`, pass
  each `list(transformer, columns)` as an argument.

- `transformer`: any sklearnR transformer, a
  [Pipeline](https://rprodigest.github.io/sklearnR/reference/Pipeline.md)
  of transformers, `"drop"` or `"passthrough"`.

- `columns`: column names, column positions (counting from 1), a logical
  vector, or a function of the data returning names or positions, such
  as one made by
  [`make_column_selector()`](https://rprodigest.github.io/sklearnR/reference/make_column_selector.md).

- `remainder`: what happens to the columns no transformer names:
  `"drop"`, `"passthrough"` or a transformer.

- `transformer_weights`: a named numeric vector multiplying each
  transformer's output.

- `sparse_threshold`: when a transformer returns a sparse 'Matrix' and
  the share of stored values in the whole output is below this, the
  output is a sparse `dgCMatrix`, as in scikit-learn; otherwise it is
  dense.

- `n_jobs` is accepted for compatibility; the transformers are fitted
  one after another.

- `verbose_feature_names_out`: `TRUE` names output columns
  `<transformer>__<feature>`; `FALSE` keeps the features' own names,
  which must then be unique.

## Methods

`$fit(X, y = NULL)`, `$transform(X)`, `$fit_transform(X, y = NULL)`,
`$get_feature_names_out()`, `$set_params(...)` and `$clone()`.
`$set_params()` takes `remainder`, a transformer's name to replace it,
or `<name>__<parameter>` to change one of its settings.

The output is a numeric matrix (sparse as `sparse_threshold` says), or a
data frame when a transformer returns text (for example `"passthrough"`
on a text column). Columns are named by `$get_feature_names_out()`: a
transformer's own output names, or, when it has none, its class in lower
case followed by a number from 0, as in scikit-learn.

## Fitted attributes

`transformers_` (each name with its fitted transformer and columns, the
remainder included when it has columns), `named_transformers_`,
`output_indices_` (the output columns of each transformer),
`n_features_in_` and `feature_names_in_`.

## See also

[`make_column_selector()`](https://rprodigest.github.io/sklearnR/reference/make_column_selector.md)

## Examples

``` r
X <- data.frame(band = c(800, 1800, 2100, 800), load = c(0.2, 0.9, 0.5, 0.4),
                vendor = c("A", "B", "A", "C"))
ct <- make_column_transformer(
  list(StandardScaler$new(), c("band", "load")),
  list(OneHotEncoder$new(), "vendor")
)
ct$fit_transform(X)
#>      standardscaler__band standardscaler__load onehotencoder__vendor_A
#> [1,]           -0.9834090           -1.1766968                       1
#> [2,]            0.7268675            1.5689291                       0
#> [3,]            1.2399505            0.0000000                       1
#> [4,]           -0.9834090           -0.3922323                       0
#>      onehotencoder__vendor_B onehotencoder__vendor_C
#> [1,]                       0                       0
#> [2,]                       1                       0
#> [3,]                       0                       0
#> [4,]                       0                       1
ct$get_feature_names_out()
#> [1] "standardscaler__band"    "standardscaler__load"   
#> [3] "onehotencoder__vendor_A" "onehotencoder__vendor_B"
#> [5] "onehotencoder__vendor_C"

# By type, inside a pipeline
model <- Pipeline$new(list(
  prep = ColumnTransformer$new(list(
    list("num", StandardScaler$new(), make_column_selector(dtype_include = "numeric")),
    list("cat", OneHotEncoder$new(), make_column_selector(dtype_include = "character"))
  )),
  model = LogisticRegression$new()
))
model$fit(X, c(0, 1, 1, 0))$predict(X)
#> [1] 0 1 1 0
```
