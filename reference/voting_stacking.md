# Voting and stacking ensembles

Combine several fitted models, following
`sklearn.ensemble.VotingClassifier`, `VotingRegressor`,
`StackingClassifier` and `StackingRegressor`.

## Details

- Voting: `voting = "hard"` takes the weighted majority of predicted
  classes (ties go to the first class); `"soft"` averages probabilities.
  The regressor averages predictions.

- Stacking: each model's out-of-fold predictions, from `cv` folds as in
  [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md),
  train `final_estimator`; the models are then refitted on all rows.
  Classifiers contribute probabilities (the second class only for two
  classes), decision values or predictions, in that order of preference,
  as scikit-learn's `stack_method = "auto"`.

## Construction

`VotingClassifier$new(estimators, voting = "hard", weights = NULL, flatten_transform = TRUE)`

`VotingRegressor$new(estimators, weights = NULL)`

`StackingClassifier$new(estimators, final_estimator = NULL, cv = 5, passthrough = FALSE)`
(final model `LogisticRegression$new()` by default)

`StackingRegressor$new(estimators, final_estimator = NULL, cv = 5, passthrough = FALSE)`
(final model `RidgeCV$new()` by default)

`estimators` is a named list of unfitted models. `flatten_transform`
only affects `$transform()` with soft voting.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)`,
`$clone()`, `$transform(X)`, `$fit_transform(X, y)` and, for soft voting
and stacking classifiers, `$predict_proba(X)`.

`$transform(X)` gives the stacked features for stacking and each model's
predictions, one column per model, for `VotingRegressor`. For
`VotingClassifier` it gives each model's predicted class, as its
position in `classes_` counted from 0, with hard voting; and each
model's probabilities with soft voting, side by side or, with
`flatten_transform = FALSE`, in an array of models by rows by classes.

## Fitted attributes

`estimators_` (fitted, by name), `final_estimator_` (stacking),
`n_features_in_`, `feature_names_in_` and, for classifiers, `classes_`.

## Examples

``` r
vote <- VotingClassifier$new(list(
  lr = LogisticRegression$new(), nb = GaussianNB$new()), voting = "soft")
vote$fit(iris[1:4], iris$Species)$score(iris[1:4], iris$Species)
#> [1] 0.96
```
