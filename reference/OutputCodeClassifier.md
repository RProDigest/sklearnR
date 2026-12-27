# Error-correcting output codes

Multiclass classification by error-correcting output codes, following
`sklearn.multiclass.OutputCodeClassifier`. Each class gets a random code
word of `floor(n_classes * code_size)` bits; one binary model is fitted
per bit, and a row is given the class whose code word is nearest (in
Euclidean distance) to the models' outputs.

## Details

Bits are coded -1/1 and read from `$decision_function()` when the model
has one, otherwise 0/1 and read from the positive-class probability (or,
for a regressor, its prediction). A bit that is the same for every class
is a constant. A whole-number `random_state` gives the code book NumPy's
`RandomState` would draw, so it matches scikit-learn's; `NULL` uses R's
generator.

## Construction

`OutputCodeClassifier$new(estimator, code_size = 1.5, random_state = NULL)`

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`code_book_` (classes by bits), `estimators_` (a fitted model, or the
constant bit, per column), `classes_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
ecoc <- OutputCodeClassifier$new(LinearDiscriminantAnalysis$new(),
                                 code_size = 2, random_state = 0)
ecoc$fit(iris[1:4], iris$Species)$score(iris[1:4], iris$Species)
#> [1] 0.8533333
ecoc$code_book_
#>            [,1] [,2] [,3] [,4] [,5] [,6]
#> setosa        1    1    1    1   -1    1
#> versicolor   -1    1    1   -1    1    1
#> virginica     1    1   -1   -1   -1    1
```
