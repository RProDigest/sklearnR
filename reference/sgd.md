# Linear models fitted by stochastic gradient descent

`SGDClassifier`, `SGDRegressor` and `SGDOneClassSVM` follow
`sklearn.linear_model` of the same names. They visit the rows one at a
time, take a gradient step on the loss of that row and shrink the
weights by the penalty, epoch after epoch, until the objective stops
improving.

## Details

The loop is scikit-learn's own, step for step: the same learning-rate
schedules (including how `"optimal"` picks its starting point), weight
scaling, truncated-gradient L1 penalty, averaging, class weights,
stopping rule and `t_` counter. Random numbers are drawn as scikit-learn
draws them: with a whole-number `random_state` the rows are shuffled in
the same order every epoch and the early-stopping validation set holds
the same rows, so fits agree with scikit-learn's whether shuffled or
not. With `random_state = NULL` a seed is drawn from R's generator, so
[`set.seed()`](https://rdrr.io/r/base/Random.html) applies.

- `SGDClassifier` fits one binary model per class against the rest (a
  single model for two classes). Losses `"hinge"` (a linear SVM),
  `"log_loss"` (logistic regression), `"modified_huber"`,
  `"squared_hinge"`, `"perceptron"` and the regression losses below.
  `$predict_proba()` is available for `"log_loss"` and
  `"modified_huber"`.

- `SGDRegressor` has losses `"squared_error"`, `"huber"`,
  `"epsilon_insensitive"` and `"squared_epsilon_insensitive"`.

- `SGDOneClassSVM` is a linear one-class SVM: `$predict()` gives 1 for
  inliers and -1 for outliers.

The passive-aggressive algorithms are `learning_rate = "pa1"` or `"pa2"`
with `loss = "hinge"` (classifier) or `"epsilon_insensitive"`
(regressor); `eta0` is then the aggressiveness `C`. scikit-learn 1.10
offers them this way in place of the removed
`PassiveAggressiveClassifier` and `PassiveAggressiveRegressor`, which
corresponded to `penalty = NULL, learning_rate = "pa1", eta0 = 1`.

Two scikit-learn behaviours are kept on purpose so that results agree.
The early-stopping score is computed from the weights before their
running scale is applied, and for `loss = "log_loss"` it compares
predictions of -1 and 1 with targets of 0 and 1. With `average` and
`$partial_fit()`, the intercept that a later call starts from is the one
scikit-learn keeps.

Not supported: sample weights, `coef_init` and `intercept_init` (use
`warm_start = TRUE`), sparse input, `n_jobs` and `verbose`.

## Construction

`SGDClassifier$new(loss = "hinge", penalty = "l2", alpha = 1e-4, l1_ratio = 0.15, fit_intercept = TRUE, max_iter = 1000, tol = 1e-3, shuffle = TRUE, epsilon = 0.1, random_state = NULL, learning_rate = "optimal", eta0 = 0.01, power_t = 0.5, early_stopping = FALSE, validation_fraction = 0.1, n_iter_no_change = 5, class_weight = NULL, warm_start = FALSE, average = FALSE)`

`SGDRegressor$new(loss = "squared_error", penalty = "l2", alpha = 1e-4, l1_ratio = 0.15, fit_intercept = TRUE, max_iter = 1000, tol = 1e-3, shuffle = TRUE, epsilon = 0.1, random_state = NULL, learning_rate = "invscaling", eta0 = 0.01, power_t = 0.25, early_stopping = FALSE, validation_fraction = 0.1, n_iter_no_change = 5, warm_start = FALSE, average = FALSE)`

`SGDOneClassSVM$new(nu = 0.5, fit_intercept = TRUE, max_iter = 1000, tol = 1e-3, shuffle = TRUE, random_state = NULL, learning_rate = "optimal", eta0 = 0.01, power_t = 0.5, warm_start = FALSE, average = FALSE)`

- `penalty`: `"l2"`, `"l1"`, `"elasticnet"` or `NULL`.

- `learning_rate`: `"optimal"` (\\1 / (\alpha (t_0 + t))\\),
  `"constant"` (`eta0`), `"invscaling"` (`eta0 / t^power_t`),
  `"adaptive"` (`eta0`, divided by 5 whenever the objective stalls), or
  `"pa1"` and `"pa2"` as above.

- `tol = NULL` runs all `max_iter` epochs.

- `average`: `TRUE` averages the weights over all updates, a whole
  number starts averaging after that many updates.

- `class_weight`: `NULL`, `"balanced"` or a named vector of weights by
  class.

- `random_state`: `NULL` or a whole number from 0 to 2^32 - 1, used as
  NumPy's seed.

## Methods

`$fit(X, y)`, `$partial_fit(X, y, classes = NULL)` (one epoch over the
rows given, continuing from the current model; `classes` is needed on
the first call), `$predict(X)`, `$decision_function(X)`, `$score(X, y)`,
`$set_params(...)` and `$clone()`. `SGDClassifier` also has
`$predict_proba(X)` and `$predict_log_proba(X)` for the two losses
above. `SGDRegressor` has `$partial_fit(X, y)`. `SGDOneClassSVM` has
`$fit(X)`, `$partial_fit(X)`, `$predict(X)`, `$fit_predict(X)`,
`$decision_function(X)` and `$score_samples(X)`.

## Fitted attributes

`coef_` (one row per binary model for the classifier), `intercept_` (or
`offset_` for the one-class SVM), `n_iter_` (epochs of the last fit, the
most over the binary models), `t_` (updates made plus one, counted over
all rows), `n_features_in_`, `feature_names_in_` and, for the
classifier, `classes_`.

## Examples

``` r
X <- scale(iris[1:4])
m <- SGDClassifier$new(loss = "log_loss", random_state = 0)$fit(X, iris$Species)
m$score(X, iris$Species)
#> [1] 0.96
head(m$predict_proba(X), 3)
#>         setosa versicolor    virginica
#> [1,] 0.8661216  0.1338784 1.118840e-32
#> [2,] 0.5825501  0.4174499 1.850930e-31
#> [3,] 0.6511828  0.3488172 4.629113e-32

r <- SGDRegressor$new(random_state = 0)$fit(scale(mtcars[-1]), mtcars$mpg)
r$score(scale(mtcars[-1]), mtcars$mpg)
#> [1] 0.8602837
```
