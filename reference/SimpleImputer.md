# Fill in missing values

Replaces missing values column by column with a statistic learned from
the training data, following `sklearn.impute.SimpleImputer`. Both `NA`
and `NaN` count as missing.

## Construction

`SimpleImputer$new(strategy = "mean", fill_value = NULL, add_indicator = FALSE, keep_empty_features = FALSE)`

- `strategy`: `"mean"` or `"median"` for numeric columns,
  `"most_frequent"` or `"constant"` for numeric or text columns. Ties
  for the most frequent value go to the smallest.

- `fill_value`: replacement for `strategy = "constant"`. By default 0 in
  numeric columns and `"missing_value"` in text columns.

- `add_indicator`: append a 0/1 column, named
  `missingindicator_<feature>`, for each feature that had missing values
  during fitting.

- `keep_empty_features`: a feature with no observed training values is
  dropped with a warning, unless this is `TRUE`. It is then filled with
  0, `"missing_value"` or `fill_value`.

## Methods

`$fit(X)`, `$transform(X)`, `$fit_transform(X)`,
`$get_feature_names_out()`, `$set_params(...)`, `$clone()` and, with
`add_indicator = TRUE`, `$inverse_transform(X)`, which puts the missing
values back. The result is a numeric matrix, or a data frame if any
column holds text. Factors are returned as text.

## Fitted attributes

`statistics_` (the replacement for each feature, `NA` for dropped ones;
a list when features differ in type), `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
X <- airquality[c("Ozone", "Solar.R", "Wind")]
imputer <- SimpleImputer$new(strategy = "median")
head(imputer$fit_transform(X))
#>      Ozone Solar.R Wind
#> [1,]  41.0     190  7.4
#> [2,]  36.0     118  8.0
#> [3,]  12.0     149 12.6
#> [4,]  18.0     313 11.5
#> [5,]  31.5     205 14.3
#> [6,]  28.0     205 14.9
imputer$statistics_
#>   Ozone Solar.R    Wind 
#>    31.5   205.0     9.7 

pets <- data.frame(pet = c("cat", NA, "dog", "cat"))
SimpleImputer$new(strategy = "most_frequent")$fit_transform(pets)
#>   pet
#> 1 cat
#> 2 cat
#> 3 dog
#> 4 cat
```
