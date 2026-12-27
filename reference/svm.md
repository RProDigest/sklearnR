# Support vector machines

The kernel support vector machines of `sklearn.svm`, fitted by 'libsvm'
(the same library scikit-learn uses) through the 'e1071' package.
Features are not rescaled, matching scikit-learn.

## Details

- `SVC` and `NuSVC` classify, one versus one internally. With
  `decision_function_shape = "ovr"` (the default) the decision values
  are turned into one column per class as scikit-learn does.

- `SVR` and `NuSVR` regress.

- `OneClassSVM` detects outliers: `$predict()` gives 1 for inliers and
  -1 for outliers.

- `LinearSVC` is the linear classifier of `sklearn.svm.LinearSVC` with
  its default squared hinge loss and L2 penalty. Like 'liblinear' it
  penalises the intercept, treated as a feature of value
  `intercept_scaling`. It is solved in the primal by Newton's method to
  a tight tolerance.

`probability = TRUE` gives `$predict_proba()` by 'libsvm”s internal
cross-validated Platt scaling, which agrees with scikit-learn's only
statistically.

## Construction

`SVC$new(C = 1, kernel = "rbf", degree = 3, gamma = "scale", coef0 = 0, shrinking = TRUE, probability = FALSE, tol = 1e-3, cache_size = 200, class_weight = NULL, decision_function_shape = "ovr", break_ties = FALSE, random_state = NULL)`

`NuSVC$new(nu = 0.5, kernel = "rbf", ...)` with the same remaining
arguments as `SVC` except `C`.

`SVR$new(kernel = "rbf", degree = 3, gamma = "scale", coef0 = 0, tol = 1e-3, C = 1, epsilon = 0.1, shrinking = TRUE, cache_size = 200)`

`NuSVR$new(nu = 0.5, C = 1, kernel = "rbf", degree = 3, gamma = "scale", coef0 = 0, shrinking = TRUE, tol = 1e-3, cache_size = 200)`

`OneClassSVM$new(kernel = "rbf", degree = 3, gamma = "scale", coef0 = 0, tol = 1e-3, nu = 0.5, shrinking = TRUE, cache_size = 200)`

`LinearSVC$new(C = 1, fit_intercept = TRUE, intercept_scaling = 1, tol = 1e-4, max_iter = 1000)`

- `gamma`: `"scale"` (one over features times the variance of `X`),
  `"auto"` (one over features) or a positive number.

- `class_weight`: a named vector of weights by class.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)`,
`$clone()`, and `$decision_function(X)` for the classifiers and
`OneClassSVM`. `SVC` and `NuSVC` have `$predict_proba(X)` when
`probability = TRUE`.

## Fitted attributes

`support_` (1-based row numbers), `support_vectors_`, `dual_coef_`,
`intercept_`, `n_support_` (classifiers), `model_` (the 'e1071' fit)
and, for `LinearSVC`, `coef_` and `intercept_`.

## Examples

``` r
m <- SVC$new()$fit(iris[1:4], iris$Species)
m$score(iris[1:4], iris$Species)
#> [1] 0.9733333
head(m$decision_function(iris[1:4]))
#>          [,1]     [,2]       [,3]
#> [1,] 2.235437 1.160963 -0.2565071
#> [2,] 2.230708 1.165129 -0.2545271
#> [3,] 2.236218 1.137979 -0.2527916
#> [4,] 2.230261 1.157985 -0.2527199
#> [5,] 2.236741 1.152963 -0.2557957
#> [6,] 2.225706 1.189564 -0.2578440
```
