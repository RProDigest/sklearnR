# R generics for sklearnR models

Optional S3 methods so fitted sklearnR objects work with R's own tools.
The scikit-learn methods stay as they are: `predict(model, newdata)`
calls `model$predict(newdata)`, and so on.

## Usage

``` r
# S3 method for class 'sklearnR_estimator'
predict(object, newdata, type = "response", ...)

# S3 method for class 'sklearnR_pipeline'
predict(object, newdata, type = "response", ...)

# S3 method for class 'sklearnR_search'
predict(object, newdata, type = "response", ...)

# S3 method for class 'sklearnR_search'
as.data.frame(x, row.names = NULL, optional = FALSE, ...)

# S3 method for class 'sklearnR_search'
tidy(x, ...)

# S3 method for class 'sklearnR_search'
glance(x, ...)

# S3 method for class 'sklearnR_classification_report'
tidy(x, ...)

# S3 method for class 'sklearnR_classification_report'
glance(x, ...)

# S3 method for class 'sklearnR_estimator'
tidy(x, ...)

# S3 method for class 'sklearnR_estimator'
glance(x, ...)

# S3 method for class 'sklearnR_search'
autoplot(object, ...)

# S3 method for class 'sklearnR_classification_report'
autoplot(object, ...)

# S3 method for class 'sklearnR_estimator'
autoplot(object, ...)
```

## Arguments

- object, x:

  A fitted estimator,
  [Pipeline](https://rprodigest.github.io/sklearnR/reference/Pipeline.md)
  or
  [GridSearchCV](https://rprodigest.github.io/sklearnR/reference/GridSearchCV.md),
  or the result of
  [`classification_report()`](https://rprodigest.github.io/sklearnR/reference/classification_metrics.md).

- newdata:

  Features to predict for.

- type:

  `"response"`, `"prob"` or `"decision"`.

- ...:

  Not used.

- row.names, optional:

  Not used.

## Value

[`predict()`](https://rdrr.io/r/stats/predict.html) returns what the
matching `$` method returns; `tidy()`, `glance()` and
[`as.data.frame()`](https://rdrr.io/r/base/as.data.frame.html) return
data frames (tibbles for `tidy()` and `glance()` when 'tibble' is
installed); `autoplot()` returns a ggplot.

## Details

- [`predict()`](https://rdrr.io/r/stats/predict.html) for estimators,
  pipelines and searches, with `type = "response"` (`$predict()`),
  `"prob"` (`$predict_proba()`) or `"decision"`
  (`$decision_function()`).

- [`as.data.frame()`](https://rdrr.io/r/base/as.data.frame.html) for a
  grid search gives `cv_results_`.

- `tidy()` and `glance()` (generics from the 'generics' package, used by
  'broom') for searches, classification reports and fitted estimators:
  one row per candidate, class or term, and a one-row summary.

- `autoplot()` (from 'ggplot2') draws the scores of a search against its
  first parameter, a classification report's precision, recall and F1,
  or an estimator's feature importances or coefficients.

'generics', 'ggplot2' and 'tibble' are suggested packages: the methods
are registered when those packages are loaded, and `tidy()` and
`glance()` return tibbles when 'tibble' is installed, data frames
otherwise.

## Examples

``` r
model <- LogisticRegression$new()$fit(iris[1:4], iris$Species)
head(predict(model, iris[1:4], type = "prob"), 3)
#>         setosa versicolor    virginica
#> [1,] 0.9815835 0.01841649 1.449867e-08
#> [2,] 0.9713364 0.02866358 3.019292e-08
#> [3,] 0.9852769 0.01472312 1.233762e-08
report <- classification_report(iris$Species, predict(model, iris[1:4]))
if (requireNamespace("generics", quietly = TRUE)) {
  generics::tidy(report)
  generics::glance(report)
  generics::tidy(model)
}
#> # A tibble: 15 × 3
#>    class      term         estimate
#>    <chr>      <chr>           <dbl>
#>  1 setosa     (Intercept)     9.85 
#>  2 versicolor (Intercept)     2.24 
#>  3 virginica  (Intercept)   -12.1  
#>  4 setosa     Sepal.Length   -0.424
#>  5 versicolor Sepal.Length    0.534
#>  6 virginica  Sepal.Length   -0.111
#>  7 setosa     Sepal.Width     0.967
#>  8 versicolor Sepal.Width    -0.322
#>  9 virginica  Sepal.Width    -0.646
#> 10 setosa     Petal.Length   -2.52 
#> 11 versicolor Petal.Length   -0.206
#> 12 virginica  Petal.Length    2.72 
#> 13 setosa     Petal.Width    -1.08 
#> 14 versicolor Petal.Width    -0.944
#> 15 virginica  Petal.Width     2.02 
search <- GridSearchCV$new(LogisticRegression$new(),
                           list(C = c(0.01, 0.1, 1)), cv = 3)
search$fit(iris[1:4], iris$Species)
head(as.data.frame(search)[c("param_C", "mean_test_score")])
#>   param_C mean_test_score
#> 1    0.01       0.8733333
#> 2    0.10       0.9466667
#> 3    1.00       0.9733333
if (requireNamespace("ggplot2", quietly = TRUE)) {
  ggplot2::autoplot(search)
}
```
