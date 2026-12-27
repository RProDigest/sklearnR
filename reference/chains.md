# Classifier and regressor chains

Multi-output models that feed each output to the models after it,
following `sklearn.multioutput.ClassifierChain` and `RegressorChain`.
One copy of `estimator` is fitted per column of `Y`, in the chain order;
each sees `X` plus the columns before it in the chain. In training those
extra columns are the true targets (`cv = NULL`) or, with `cv` a number
of folds or a splitter, out-of-fold predictions as from
`cross_val_predict()` (unshuffled
[StratifiedKFold](https://rprodigest.github.io/sklearnR/reference/splitters.md)
for classifiers and
[KFold](https://rprodigest.github.io/sklearnR/reference/splitters.md)
for regressors when `cv` is a number). At prediction time they are the
chain's own outputs: from `chain_method` for `ClassifierChain`
(`"predict"`, `"predict_proba"`, `"predict_log_proba"` or
`"decision_function"`, or several, taking the first the model has; the
probability methods give the positive class and need two classes per
output), and predictions for `RegressorChain`.

## Details

`order` is `NULL` (the columns as given), a permutation of column
numbers counted from 1 (scikit-learn counts from 0), or `"random"`. A
whole-number `random_state` gives the random order NumPy's `RandomState`
would draw; `NULL` uses R's generator.

## Construction

`ClassifierChain$new(estimator, order = NULL, cv = NULL, chain_method = "predict", random_state = NULL)`

`RegressorChain$new(estimator, order = NULL, cv = NULL, random_state = NULL)`

## Methods

`$fit(X, Y)` (`Y` a numeric matrix or data frame, one column per
output), `$predict(X)` (a matrix in the column order of `Y`),
`$score(X, Y)` (subset accuracy for `ClassifierChain`, R squared
averaged over outputs for `RegressorChain`), `$set_params(...)` and
`$clone()`. `ClassifierChain` also has `$predict_proba(X)` and
`$decision_function(X)` (positive-class values, one column per output)
when its model has them.

## Fitted attributes

`estimators_` (in chain order), `order_` (column numbers from 1),
`classes_` (`ClassifierChain`, a list in chain order), `chain_method_`
(`ClassifierChain`), `n_features_in_` and `feature_names_in_`.

## Examples

``` r
X <- scale(as.matrix(mtcars[c("mpg", "disp", "hp", "wt")]))
Y <- as.matrix(mtcars[c("vs", "am")])
chain <- ClassifierChain$new(LogisticRegression$new(), order = c(2, 1))
head(chain$fit(X, Y)$predict_proba(X))
#>             vs        am
#> [1,] 0.5165488 0.5706456
#> [2,] 0.7383627 0.4646184
#> [3,] 0.7328542 0.7486580
#> [4,] 0.5636500 0.2091146
#> [5,] 0.1104250 0.1571113
#> [6,] 0.5678826 0.1175844
reg <- RegressorChain$new(LinearRegression$new())
X <- mtcars[c("wt", "hp")]
head(reg$fit(X, as.matrix(mtcars[c("mpg", "qsec")]))$predict(X))
#>           mpg     qsec
#> [1,] 23.57233 18.28834
#> [2,] 22.58348 18.52843
#> [3,] 25.27582 18.47015
#> [4,] 21.26502 18.84855
#> [5,] 18.32727 17.28527
#> [6,] 20.47382 19.21578
```
