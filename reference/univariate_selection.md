# Select features by univariate tests

Score each feature on its own against the target with `score_func`, then
keep the best, following the selectors of the same names in
`sklearn.feature_selection`:

## Details

- `SelectKBest`: the `k` highest scores.

- `SelectPercentile`: the highest `percentile` per cent of the scores.

- `SelectFpr`: p-values below `alpha` (false positive rate).

- `SelectFdr`: p-values passing the Benjamini-Hochberg procedure at
  false discovery rate `alpha`.

- `SelectFwe`: p-values below `alpha` divided by the number of features
  (Bonferroni, family-wise error).

- `GenericUnivariateSelect`: any of these, chosen by `mode`, with its
  setting in `param`.

Ties are broken as in scikit-learn: `SelectKBest` keeps the later of
equal scores, `SelectPercentile` the earlier. Undefined (`NaN`) scores
rank lowest.

## Construction

`SelectKBest$new(score_func = f_classif, k = 10)`

`SelectPercentile$new(score_func = f_classif, percentile = 10)`

`SelectFpr$new(score_func = f_classif, alpha = 0.05)`, and likewise
`SelectFdr` and `SelectFwe`.

`GenericUnivariateSelect$new(score_func = f_classif, mode = "percentile", param = 1e-5)`

- `score_func`: a function of `(X, y)` returning one score per feature,
  or a list of scores and p-values, such as
  [`f_classif()`](https://rprodigest.github.io/sklearnR/reference/univariate_scores.md),
  [`f_regression()`](https://rprodigest.github.io/sklearnR/reference/univariate_scores.md),
  [`chi2()`](https://rprodigest.github.io/sklearnR/reference/univariate_scores.md),
  [`r_regression()`](https://rprodigest.github.io/sklearnR/reference/univariate_scores.md),
  [`mutual_info_classif()`](https://rprodigest.github.io/sklearnR/reference/mutual_info.md)
  or
  [`mutual_info_regression()`](https://rprodigest.github.io/sklearnR/reference/mutual_info.md).
  Use `f_classif`, `chi2` or `mutual_info_classif` for classes and
  `f_regression`, `r_regression` or `mutual_info_regression` for
  numbers. The `alpha` selectors need p-values.

- `k`: number of features to keep, from 0 up, or `"all"`. More than
  there are keeps all, with a warning.

- `percentile`: share of the features to keep, from 0 to 100.

- `alpha`: the error rate, from 0 to 1.

- `mode`: `"percentile"`, `"k_best"`, `"fpr"`, `"fdr"` or `"fwe"`.

## Methods

`$fit(X, y)`, `$transform(X)`, `$fit_transform(X, y)`,
`$get_support(indices = FALSE)`, `$get_feature_names_out()`,
`$inverse_transform(X)`, `$set_params(...)` and `$clone()`, as for
[VarianceThreshold](https://rprodigest.github.io/sklearnR/reference/VarianceThreshold.md).
A new setting takes effect at the next fit. The selectors work as steps
of a
[Pipeline](https://rprodigest.github.io/sklearnR/reference/Pipeline.md)
and their settings can be tuned by
[GridSearchCV](https://rprodigest.github.io/sklearnR/reference/GridSearchCV.md).

## Fitted attributes

`scores_`, `pvalues_` (`NULL` when `score_func` gives none), `support_`,
`n_features_in_` and `feature_names_in_`.

## Examples

``` r
selector <- SelectKBest$new(f_classif, k = 2)
head(selector$fit_transform(iris[1:4], iris$Species), 3)
#>      Petal.Length Petal.Width
#> [1,]          1.4         0.2
#> [2,]          1.4         0.2
#> [3,]          1.3         0.2
selector$scores_
#> Sepal.Length  Sepal.Width Petal.Length  Petal.Width 
#>    119.26450     49.16004   1180.16118    960.00715 

SelectFdr$new(f_regression, alpha = 0.01)$fit(mtcars[-1], mtcars$mpg)$
  get_feature_names_out()
#> [1] "cyl"  "disp" "hp"   "drat" "wt"   "vs"   "am"   "gear" "carb"

model <- Pipeline$new(list(
  select = SelectPercentile$new(f_regression, percentile = 30),
  regress = LinearRegression$new()
))
model$fit(mtcars[-1], mtcars$mpg)$score(mtcars[-1], mtcars$mpg)
#> [1] 0.832607
```
