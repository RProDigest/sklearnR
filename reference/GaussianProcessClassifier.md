# Gaussian process classification

Gaussian process classification by the Laplace approximation, following
`sklearn.gaussian_process.GaussianProcessClassifier` with the kernel
`1.0 * RBF(1.0)`, that is \\c \exp(-\|\|x - x'\|\|^2 / (2\ell^2))\\ with
scikit-learn's bounds of 1e-5 to 1e5 on `constant_value` (\\c\\) and
`length_scale` (\\\ell\\). Two classes are fitted as in Rasmussen and
Williams (2006), Algorithms 3.1, 3.2 and 5.1, with the logistic link.
More classes are fitted one versus rest (each binary model has its own
kernel) or one versus one.

## Details

The kernel hyperparameters start from the values given and maximise the
log marginal likelihood with L-BFGS-B, using its analytic gradient and
scipy's default settings (10 corrections, `ftol` 2.2e-9, `gtol` 1e-5).
`optimizer = NULL` keeps them fixed, which is what scikit-learn does
with its own default `kernel = None`. `optimizer` may also be a function
`function(obj_func, initial_theta, bounds)` returning
`list(theta = , value = )`, as in scikit-learn:
`obj_func(theta, eval_gradient = TRUE)` gives
`list(value = , gradient = )` of the negative log marginal likelihood at
the log hyperparameters `theta`, and `bounds` is a two-column matrix of
their log bounds.

Probabilities use scikit-learn's approximation of the expected logistic
function by a weighted sum of five error functions. With
`n_restarts_optimizer > 0`, further starts are drawn as scikit-learn
draws them (the exponential of a uniform draw within the log bounds,
clipped to the bounds). A whole-number `random_state` reproduces NumPy's
`RandomState` draws; `NULL` uses R's generator.

Not supported: other kernels (only an isotropic or per-feature
`length_scale`), `warm_start`, `copy_X_train` and `n_jobs`.

## Construction

`GaussianProcessClassifier$new(length_scale = 1, constant_value = 1, optimizer = "fmin_l_bfgs_b", n_restarts_optimizer = 0, max_iter_predict = 100, random_state = NULL, multi_class = "one_vs_rest")`

- `length_scale`: one positive number, or one per feature.

- `multi_class`: `"one_vs_rest"` or `"one_vs_one"` (no probabilities).

- `max_iter_predict`: Newton steps for the posterior mode.

## Methods

`$fit(X, y)`, `$predict(X)`, `$predict_proba(X)`, `$score(X, y)`,
`$log_marginal_likelihood(theta = NULL)` (`theta` the log
hyperparameters, shared by every binary model or given for each in
turn), `$latent_mean_and_variance(X)` (two classes only),
`$set_params(...)` and `$clone()`.

## Fitted attributes

`kernel_` (the fitted hyperparameters: a named vector for two classes,
otherwise a matrix with one row per binary model),
`log_marginal_likelihood_value_` (the mean over binary models for more
than two classes), `estimators_` (the binary models), `classes_`,
`n_classes_`, `n_features_in_` and `feature_names_in_`.

## References

Rasmussen, C. E. and Williams, C. K. I. (2006). *Gaussian Processes for
Machine Learning*. MIT Press.

## Examples

``` r
x <- as.matrix(iris[51:150, 3:4])
y <- droplevels(iris$Species[51:150])
gpc <- GaussianProcessClassifier$new()$fit(x, y)
gpc$kernel_
#> constant_value   length_scale 
#>     126.241311       1.653577 
head(gpc$predict_proba(x), 3)
#>      versicolor  virginica
#> [1,]  0.9403684 0.05963156
#> [2,]  0.9412633 0.05873674
#> [3,]  0.7532594 0.24674056
```
