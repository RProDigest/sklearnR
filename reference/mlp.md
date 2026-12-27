# Multi-layer perceptrons

Fully connected neural networks, following
`sklearn.neural_network.MLPClassifier` and `MLPRegressor`:
Glorot-uniform initial weights, an L2 penalty `alpha`, and the `"adam"`,
`"sgd"` or `"lbfgs"` solvers. The classifier ends in a logistic unit for
two classes and softmax otherwise; the regressor is linear with half
squared error.

## Details

This is a first, pure-R version. Initial weights and mini-batches come
from R's generator, so fits agree with scikit-learn statistically, not
weight by weight. Early stopping on a validation split, momentum
schedules other than Nesterov's, and `partial_fit()` are not provided
yet.

## Construction

`MLPClassifier$new(hidden_layer_sizes = 100, activation = "relu", solver = "adam", alpha = 1e-4, batch_size = "auto", learning_rate_init = 1e-3, max_iter = 200, shuffle = TRUE, random_state = NULL, tol = 1e-4, momentum = 0.9, beta_1 = 0.9, beta_2 = 0.999, epsilon = 1e-8, n_iter_no_change = 10, max_fun = 15000)`

`MLPRegressor$new(...)` with the same arguments.

- `hidden_layer_sizes`: units in each hidden layer, such as `c(50, 20)`.

- `activation`: `"relu"`, `"tanh"`, `"logistic"` or `"identity"`.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)`,
`$clone()` and, for the classifier, `$predict_proba(X)`.

## Fitted attributes

`coefs_` and `intercepts_` (one per layer), `loss_`, `loss_curve_`
(stochastic solvers), `n_iter_`, `n_layers_`, `out_activation_`,
`n_features_in_`, `feature_names_in_` and, for the classifier,
`classes_`.

## Examples

``` r
net <- MLPClassifier$new(hidden_layer_sizes = 10, solver = "lbfgs",
                         random_state = 1)
net$fit(scale(iris[1:4]), iris$Species)$score(scale(iris[1:4]), iris$Species)
#> [1] 0.9866667
```
