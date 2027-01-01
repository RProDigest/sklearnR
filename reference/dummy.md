# Baselines that ignore the features

`DummyClassifier` and `DummyRegressor` learn only from the target,
following `sklearn.dummy`. Score one next to your models: a model that
does not beat it has learnt nothing useful from the features.

## Construction

`DummyClassifier$new(strategy = "prior", random_state = NULL, constant = NULL)`

`DummyRegressor$new(strategy = "mean", constant = NULL, quantile = NULL)`

- `strategy` for the classifier: `"prior"` and `"most_frequent"` predict
  the commonest class, with the class shares or 0 and 1 as
  probabilities; `"stratified"` draws classes at random by their shares;
  `"uniform"` draws them with equal chances; `"constant"` always
  predicts `constant`.

- `strategy` for the regressor: the `"mean"`, the `"median"` or a
  `"quantile"` of the training target, or a `"constant"`.

- `constant`: the class or value for `strategy = "constant"`, one per
  output. A class must occur in the training target.

- `quantile`: a number from 0 to 1 for `strategy = "quantile"`.

- `random_state`: optional seed for the random strategies. R's random
  numbers differ from Python's, so those agree only on average.

## Methods

`$fit(X, y, sample_weight = NULL)`, `$predict(X)`,
`$score(X, y, sample_weight = NULL)`, `$set_params(...)`, `$clone()`;
`$predict_proba(X)` and `$predict_log_proba(X)` for the classifier; and
`$predict_std(X)` for the regressor (zeros, scikit-learn's
`return_std = True`). Only the number of rows of `X` matters, so missing
values and text are allowed, and `$score()` takes `X = NULL`.

`y` can have several outputs: a matrix or data frame with one column
each. The classifier then predicts a data frame and returns a list of
probabilities, and its `$score()` needs outputs of 0 and 1 and counts
the rows with every output right. The regressor predicts a matrix.

## Fitted attributes

`n_outputs_`, `n_features_in_` and `feature_names_in_`; `classes_`,
`n_classes_` and `class_prior_` for the classifier (lists with one
element per output if there are several); `constant_` for the regressor.

## Examples

``` r
baseline <- DummyClassifier$new()$fit(iris[1:4], iris$Species)
baseline$score(iris[1:4], iris$Species)
#> [1] 0.3333333
DummyRegressor$new("median")$fit(mtcars[-1], mtcars$mpg)$constant_
#> [1] 19.2
```
