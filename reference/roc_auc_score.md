# Area under the ROC curve

How well scores rank the classes: 0.5 is guessing and 1 is a perfect
ranking. Follows `sklearn.metrics.roc_auc_score()`.

## Usage

``` r
roc_auc_score(
  y_true,
  y_score,
  average = "macro",
  sample_weight = NULL,
  max_fpr = NULL,
  multi_class = "raise",
  labels = NULL
)
```

## Arguments

- y_true:

  Observed classes, or a matrix of 0 and 1 with one column per label
  when a row can have several labels.

- y_score:

  For two classes, a vector of scores that are larger for the second
  class, such as `model$predict_proba(X)[, 2]` or
  `model$decision_function(X)`. For more classes, a matrix of
  probabilities with one column per class, in the order of the classes.
  For several labels, a matrix of scores shaped like `y_true`.

- average:

  `"macro"` weights classes, pairs or labels equally and `"weighted"` by
  their number of rows. `"micro"` pools every cell (not for
  `multi_class = "ovo"`), `"samples"` averages over rows (several labels
  only), and `NULL` returns one value per class or label (not for
  `"ovo"`). Ignored for two classes.

- sample_weight:

  Optional weight of each row. Not for `multi_class = "ovo"`.

- max_fpr:

  For two classes or several labels, a number in (0, 1\]: use only the
  curve up to this false positive rate, standardised so that guessing is
  still 0.5 and perfection 1.

- multi_class:

  For more than two classes, `"ovr"` compares each class with the rest
  and `"ovo"` averages over all pairs of classes. The default,
  `"raise"`, asks you to choose.

- labels:

  For more than two classes, the class of each column, in order. Needed
  when `y_true` lacks one of them.

## Value

One number, or one per class or label for `average = NULL`. `NaN`, with
a warning, when a class that is needed does not occur.

## Examples

``` r
roc_auc_score(c("no", "no", "yes", "yes"), c(0.1, 0.4, 0.35, 0.8))
#> [1] 0.75
roc_auc_score(c(0, 0, 1, 1), c(0.1, 0.4, 0.35, 0.8), max_fpr = 0.5)
#> [1] 0.6666667

model <- LogisticRegression$new()$fit(iris[1:4], iris$Species)
roc_auc_score(iris$Species, model$predict_proba(iris[1:4]),
              multi_class = "ovr")
#> [1] 0.9983333
```
