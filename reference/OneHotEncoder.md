# Encode categories as 0/1 columns

Replaces every column with one indicator column per category, following
`sklearn.preprocessing.OneHotEncoder`. The result is always a dense
matrix.

## Details

All columns are encoded, numeric ones included, so pass only the
categorical features. Categories are sorted; factors keep their level
order. Missing values form a category of their own, placed last.

## Construction

`OneHotEncoder$new(categories = "auto", drop = NULL, handle_unknown = "error")`

- `categories`: `"auto"` learns them from the training data. Otherwise a
  list with one vector per column, in the order you want.

- `drop`: `NULL` keeps every category, `"first"` drops the first of each
  feature, and `"if_binary"` drops the first only for two-category
  features. Dropping avoids collinear columns in unpenalised linear
  models.

- `handle_unknown`: `"error"` stops at a category not seen in training.
  `"ignore"` encodes it as all zeros, which cross-validation needs when
  a rare category can be missing from a training fold.

## Methods

`$fit(X)`, `$transform(X)`, `$fit_transform(X)`,
`$inverse_transform(X)`, `$get_feature_names_out()`, `$set_params(...)`
and `$clone()`.

`$inverse_transform(X)` turns 0/1 columns back into categories. A row of
zeros is the dropped category; without one it is `NA` with
`handle_unknown = "ignore"` and an error otherwise.

Output columns are named `<feature>_<category>`. As in scikit-learn,
unnamed features are called `x0`, `x1` and so on, and the missing
category `nan`.

## Fitted attributes

`categories_` (a list with one vector per feature), `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
X <- data.frame(vendor = c("A", "B", "C", "A"), band = c(800, 1800, 800, 800))
encoder <- OneHotEncoder$new(handle_unknown = "ignore")$fit(X)
encoder$transform(X)
#>      vendor_A vendor_B vendor_C band_800 band_1800
#> [1,]        1        0        0        1         0
#> [2,]        0        1        0        0         1
#> [3,]        0        0        1        1         0
#> [4,]        1        0        0        1         0
encoder$transform(data.frame(vendor = "D", band = 800))
#>      vendor_A vendor_B vendor_C band_800 band_1800
#> [1,]        0        0        0        1         0
```
