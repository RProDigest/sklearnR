# Bernoulli restricted Boltzmann machine

`sklearn.neural_network.BernoulliRBM`: a restricted Boltzmann machine
with binary visible and hidden units, trained by persistent contrastive
divergence on mini-batches of `batch_size` rows. Inputs should be binary
or scaled to \[0, 1\]. `$transform()` gives the hidden units' activation
probabilities, which serve as learned features.

## Details

With a whole-number `random_state`, the initial weights and every Gibbs
sample are drawn from NumPy's `RandomState(random_state)` stream in
scikit-learn's order, so the fit reproduces scikit-learn's; with `NULL`
they come from R's generator. `$score_samples()` is the
pseudo-likelihood of each row, from the free energy after flipping one
randomly chosen unit; it draws the units afresh from `random_state` on
every call, as scikit-learn does.

## Construction

`BernoulliRBM$new(n_components = 256, learning_rate = 0.1, batch_size = 10, n_iter = 10, verbose = 0, random_state = NULL)`

## Methods

`$fit(X)`, `$partial_fit(X)` (one update on all rows of `X`,
initialising the model on the first call), `$transform(X)`,
`$fit_transform(X)`, `$gibbs(v)` (one Gibbs step from visible rows `v`:
a logical matrix of sampled visible units), `$score_samples(X)`,
`$set_params(...)` and `$clone()`.

## Fitted attributes

`components_` (one row of weights per hidden unit), `intercept_hidden_`,
`intercept_visible_`, `h_samples_` (the persistent hidden chain),
`n_features_in_` and `feature_names_in_`.

## Examples

``` r
X <- as.matrix(iris[1:4]) / 8
rbm <- BernoulliRBM$new(n_components = 3, n_iter = 5, random_state = 0)
head(rbm$fit_transform(X))
#>           [,1]      [,2]      [,3]
#> [1,] 0.5464609 0.5473938 0.5434675
#> [2,] 0.5455191 0.5465456 0.5426180
#> [3,] 0.5437737 0.5447363 0.5409867
#> [4,] 0.5430493 0.5440339 0.5402686
#> [5,] 0.5455704 0.5464733 0.5426238
#> [6,] 0.5461684 0.5469558 0.5429522
mean(rbm$score_samples(X))
#> [1] -2.07628
```
