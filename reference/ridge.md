# Ridge regression and classification

Least squares with an L2 penalty, following `sklearn.linear_model.Ridge`
and `RidgeClassifier`. The model minimises \\\|\|y - Xw\|\|^2 + \alpha
\|\|w\|\|^2\\; the intercept is not penalised. `RidgeClassifier`
regresses on targets of -1 and 1, one column per class (a single column
for two classes), and predicts the class with the largest decision
value.

## Construction

`Ridge$new(alpha = 1, fit_intercept = TRUE)`

`RidgeClassifier$new(alpha = 1, fit_intercept = TRUE)`

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`. `RidgeClassifier` also has `$decision_function(X)`. `Ridge`
accepts a matrix of responses.

## Fitted attributes

`coef_`, `intercept_`, `n_features_in_`, `feature_names_in_` and, for
the classifier, `classes_`.

## Examples

``` r
Ridge$new(alpha = 10)$fit(mtcars[-1], mtcars$mpg)$coef_
#>         cyl        disp          hp        drat          wt        qsec 
#> -0.51518422 -0.01316710 -0.01585353  0.46521146 -0.96009933 -0.13575338 
#>          vs          am        gear        carb 
#>  0.09185312  0.65572512  0.55455194 -0.66969722 
RidgeClassifier$new()$fit(iris[1:4], iris$Species)$score(iris[1:4], iris$Species)
#> [1] 0.8533333
```
