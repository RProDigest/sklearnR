# Classification metrics

Classification metrics

## Usage

``` r
accuracy_score(y_true, y_pred)

confusion_matrix(y_true, y_pred)

classification_report(y_true, y_pred)

balanced_accuracy_score(y_true, y_pred, sample_weight = NULL, adjusted = FALSE)
```

## Arguments

- y_true:

  Observed classes.

- y_pred:

  Predicted classes.

- sample_weight:

  Optional weight of each row.

- adjusted:

  Whether to correct for chance.

## Value

- `accuracy_score()`: the share of correct predictions.

- `confusion_matrix()`: a table of counts with observed classes in rows
  and predicted classes in columns. Numeric classes are ordered by
  value.

- `classification_report()`: a data frame (class
  `sklearnR_classification_report`, with the accuracy as attribute
  `accuracy`) with `precision`, `recall`, `f1` and `support` for each
  class. Undefined ratios are reported as 0.

- `balanced_accuracy_score()`: the average recall of the observed
  classes, so every class counts the same however rare it is. With
  `adjusted = TRUE`, guessing scores 0 and perfection 1.

## Examples

``` r
truth <- c("cat", "dog", "dog", "bird")
guess <- c("cat", "dog", "cat", "bird")
accuracy_score(truth, guess)
#> [1] 0.75
confusion_matrix(truth, guess)
#>       predicted
#> actual bird cat dog
#>   bird    1   0   0
#>   cat     0   1   0
#>   dog     0   1   1
classification_report(truth, guess)
#>      precision recall        f1 support
#> bird       1.0    1.0 1.0000000       1
#> cat        0.5    1.0 0.6666667       1
#> dog        1.0    0.5 0.6666667       2
balanced_accuracy_score(truth, guess)
#> [1] 0.8333333
```
