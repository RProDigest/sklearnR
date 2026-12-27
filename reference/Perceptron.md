# Perceptron

The perceptron of `sklearn.linear_model.Perceptron`: stochastic gradient
descent on the perceptron loss with a constant learning rate, one versus
the rest for more than two classes. With `shuffle = FALSE` the updates
match scikit-learn exactly. With shuffling, rows are reordered each
epoch by R's generator, so results agree only statistically.

## Construction

`Perceptron$new(fit_intercept = TRUE, max_iter = 1000, tol = 1e-3, shuffle = TRUE, eta0 = 1, n_iter_no_change = 5, random_state = NULL)`

## Methods

`$fit(X, y)`, `$predict(X)`, `$decision_function(X)`, `$score(X, y)`,
`$set_params(...)` and `$clone()`.

## Fitted attributes

`coef_`, `intercept_`, `n_iter_`, `classes_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
p <- Perceptron$new(random_state = 0)$fit(scale(iris[1:4]), iris$Species)
p$score(scale(iris[1:4]), iris$Species)
#> [1] 0.94
```
