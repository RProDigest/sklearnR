# Linear and quadratic discriminant analysis

Gaussian class models with a shared covariance (linear) or one
covariance per class (quadratic), following
`sklearn.discriminant_analysis.LinearDiscriminantAnalysis` (its default
`"svd"` solver) and `QuadraticDiscriminantAnalysis`. The shared
covariance is the maximum-likelihood estimate (divided by \\n\\, and
each class covariance by \\n_k\\), as in scikit-learn 1.10.

## Construction

`LinearDiscriminantAnalysis$new(priors = NULL)`

`QuadraticDiscriminantAnalysis$new(priors = NULL, reg_param = 0)`

- `priors`: class probabilities; by default the class shares in the
  training data.

- `reg_param`: shrinks each class covariance towards the identity,
  \\(1 - r)\Sigma_k + rI\\.

## Methods

`$fit(X, y)`, `$predict(X)`, `$predict_proba(X)`,
`$decision_function(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`. The dimension-reducing
[`transform()`](https://rdrr.io/r/base/transform.html) of the linear
model is not provided yet.

## Fitted attributes

`means_`, `priors_`, `classes_`, `n_features_in_`, `feature_names_in_`;
`coef_`, `intercept_` and `covariance_` for the linear model;
`covariance_` (a list) for the quadratic one.

## Examples

``` r
lda <- LinearDiscriminantAnalysis$new()$fit(iris[1:4], iris$Species)
lda$score(iris[1:4], iris$Species)
#> [1] 0.98
qda <- QuadraticDiscriminantAnalysis$new()$fit(iris[1:4], iris$Species)
head(qda$predict_proba(iris[1:4]))
#>      setosa   versicolor    virginica
#> [1,]      1 1.531298e-26 4.631660e-42
#> [2,]      1 3.341913e-19 2.782813e-35
#> [3,]      1 5.970550e-22 6.659211e-37
#> [4,]      1 3.629271e-19 2.069429e-32
#> [5,]      1 9.920165e-28 3.097629e-42
#> [6,]      1 4.473024e-27 2.035241e-41
```
