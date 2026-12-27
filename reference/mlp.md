# Multi-layer perceptrons

Fully connected neural networks, following
`sklearn.neural_network.MLPClassifier` and `MLPRegressor` (scikit-learn
1.10): Glorot-uniform initial weights, an L2 penalty `alpha` divided by
the sample size, and the `"adam"`, `"sgd"` or `"lbfgs"` solvers. The
classifier ends in a logistic unit for two classes and softmax otherwise
and minimises the log loss; the regressor is linear with half squared
error, or uses an exponential output with half Poisson deviance when
`loss = "poisson"`.

## Details

A whole-number `random_state` draws from NumPy's
`RandomState(random_state)` stream, as scikit-learn does, so the initial
weights, the early-stopping split and the order of the mini-batches are
those of scikit-learn and the stochastic solvers reach the same weights
up to rounding. With `random_state = NULL` R's own generator is used (so
[`set.seed()`](https://rdrr.io/r/base/Random.html) applies). The
`"lbfgs"` solver is an R version of the unconstrained L-BFGS-B method
that scikit-learn calls through SciPy (10 correction pairs, the same
line search and the same stopping rules); it follows SciPy's path
closely but not to the last bit.

Early stopping holds back `validation_fraction` of the rows, stratified
for a two-class classifier and drawn at random otherwise, exactly as
scikit-learn; training stops when the validation score (accuracy, or
\\R^2\\ for the regressor) fails to improve by `tol` for more than
`n_iter_no_change` epochs, and the weights with the best score are kept.
Without early stopping the same rule is applied to the training loss.
With `learning_rate = "adaptive"` (solver `"sgd"`) such a stall divides
the learning rate by 5 instead, until it falls to 1e-6. As in
scikit-learn, a later warm-started fit that finds no better validation
score ends with its last weights rather than the earlier best ones.

Sample weights and multilabel targets are not supported, and `verbose`
prints progress for the stochastic solvers only.

## Construction

`MLPClassifier$new(hidden_layer_sizes = 100, activation = "relu", solver = "adam", alpha = 1e-4, batch_size = "auto", learning_rate = "constant", learning_rate_init = 1e-3, power_t = 0.5, max_iter = 200, shuffle = TRUE, random_state = NULL, tol = 1e-4, verbose = FALSE, warm_start = FALSE, momentum = 0.9, nesterovs_momentum = TRUE, early_stopping = FALSE, validation_fraction = 0.1, beta_1 = 0.9, beta_2 = 0.999, epsilon = 1e-8, n_iter_no_change = 10, max_fun = 15000)`

`MLPRegressor$new(loss = "squared_error", hidden_layer_sizes = 100, ...)`
with the same arguments after `loss`, in scikit-learn's order.

- `loss`: `"squared_error"` or `"poisson"` (regressor only; Poisson
  needs non-negative targets).

- `hidden_layer_sizes`: units in each hidden layer, such as `c(50, 20)`;
  `integer(0)` gives a network without hidden layers.

- `activation`: `"relu"`, `"tanh"`, `"logistic"` or `"identity"`.

- `solver`: `"adam"`, `"sgd"` or `"lbfgs"`.

- `alpha`: strength of the L2 penalty.

- `batch_size`: rows per mini-batch, or `"auto"` for `min(200, n)`.

- `learning_rate`: schedule for `"sgd"`: `"constant"`, `"invscaling"`
  (`learning_rate_init / (t + 1)^power_t` after each epoch, `t` counting
  the rows seen) or `"adaptive"`.

- `learning_rate_init`, `power_t`: step size and the inverse-scaling
  power.

- `max_iter`: epochs for the stochastic solvers, iterations for
  `"lbfgs"`.

- `shuffle`: shuffle the rows before each epoch.

- `random_state`: `NULL` or a whole number from 0 to 2^32 - 1.

- `tol`, `n_iter_no_change`: the stopping rule above (`n_iter_no_change`
  may be `Inf`); `tol` is also the gradient tolerance of `"lbfgs"`.

- `verbose`: print the loss (and validation score) after each epoch.

- `warm_start`: `fit()` continues from the current weights instead of
  starting again, with a new optimiser as in scikit-learn; the classes,
  features and layer sizes must stay the same. Weights assigned to
  `coefs_` and `intercepts_` of an unfitted model (a list of matrices
  and a list of vectors of the right sizes) are the starting point of
  its first `partial_fit()`, and of its first `fit()` when
  `warm_start = TRUE`.

- `momentum`, `nesterovs_momentum`: momentum for `"sgd"`, with or
  without Nesterov's correction.

- `early_stopping`, `validation_fraction`: hold out rows and stop on
  their score (stochastic solvers only).

- `beta_1`, `beta_2`, `epsilon`: Adam's parameters.

- `max_fun`: largest number of loss evaluations for `"lbfgs"`; as in
  SciPy it is checked after each iteration.

## Methods

`$fit(X, y)`, `$partial_fit(X, y)`, `$predict(X)`, `$score(X, y)`,
`$set_params(...)`, `$clone()` and, for the classifier,
`$predict_proba(X)` and `$partial_fit(X, y, classes = NULL)`.

`$partial_fit()` runs one epoch over `X` for the `"sgd"` and `"adam"`
solvers, keeping the optimiser's state between calls; the classifier
needs every class in `classes` on the first call. It is not available
for `"lbfgs"` or with `early_stopping = TRUE`. As in scikit-learn, each
call starts the random stream from `random_state` again and sets
`n_iter_` to 1.

## Fitted attributes

`coefs_` and `intercepts_` (one per layer), `loss_`, `n_iter_`,
`n_layers_`, `n_outputs_`, `out_activation_` (`"identity"`, `"exp"`,
`"logistic"` or `"softmax"`), `t_` (rows seen by the stochastic
solvers), `n_features_in_`, `feature_names_in_` and, for the classifier,
`classes_`. The stochastic solvers also give `loss_curve_` (the training
loss of each epoch), `best_loss_` (`NULL` with early stopping) and, with
early stopping, `validation_scores_` and `best_validation_score_`.

## Examples

``` r
x <- scale(iris[1:4])
net <- MLPClassifier$new(hidden_layer_sizes = 10, solver = "lbfgs",
                         random_state = 1)
net$fit(x, iris$Species)$score(x, iris$Species)
#> [1] 1

# one epoch at a time
online <- MLPClassifier$new(hidden_layer_sizes = 5, random_state = 0)
for (epoch in 1:3) {
  online$partial_fit(x, iris$Species, classes = levels(iris$Species))
}
online$t_
#> [1] 450
```
