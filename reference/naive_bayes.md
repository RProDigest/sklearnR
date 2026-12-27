# Naive Bayes classifiers

The five naive Bayes models of `sklearn.naive_bayes`:

## Details

- `GaussianNB`: a normal distribution per feature and class. Variances
  are widened by `var_smoothing` times the largest feature variance.

- `MultinomialNB`: counts, such as word counts, with additive smoothing.

- `ComplementNB`: the complement-class variant suited to unbalanced text
  data.

- `BernoulliNB`: binary features; values above `binarize` count as 1.
  `binarize = NULL` takes the data as already binary.

- `CategoricalNB`: categories coded as whole numbers from 0.

## Construction

`GaussianNB$new(priors = NULL, var_smoothing = 1e-9)`

`MultinomialNB$new(alpha = 1, fit_prior = TRUE, class_prior = NULL)`

`ComplementNB$new(alpha = 1, fit_prior = TRUE, class_prior = NULL, norm = FALSE)`

`BernoulliNB$new(alpha = 1, binarize = 0, fit_prior = TRUE, class_prior = NULL)`

`CategoricalNB$new(alpha = 1, fit_prior = TRUE, class_prior = NULL)`

## Methods

`$fit(X, y)`, `$predict(X)`, `$predict_proba(X)`,
`$predict_log_proba(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`class_prior_` (Gaussian) or `class_log_prior_`, `theta_` and `var_`
(Gaussian), `feature_count_` and `feature_log_prob_` (the discrete
models), `class_count_`, `classes_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
GaussianNB$new()$fit(iris[1:4], iris$Species)$score(iris[1:4], iris$Species)
#> [1] 0.96
```
