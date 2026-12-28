# Getting started with sklearnR

sklearnR follows scikit-learn’s conventions. You construct an estimator
with `$new()`, fit it with `$fit()`, and then transform, predict or
score.

``` r

library(sklearnR)
```

## Hold out a test set

``` r

X <- iris[, 1:4]
y <- iris$Species
d <- train_test_split(X, y, test_size = 0.2, random_state = 42)
table(d$y_test)
#> 
#>     setosa versicolor  virginica 
#>         10          9         11
```

`random_state` makes the split reproducible without touching your own
random stream.

## Build a pipeline

A pipeline chains transformers with a final model. Naming the steps
makes them easy to inspect later.

``` r

model <- Pipeline$new(list(
  scale    = StandardScaler$new(),
  pca      = PCA$new(n_components = 0.95),
  classify = LogisticRegression$new(C = 1)
))
model
#> Pipeline with 3 steps
#>   scale: StandardScaler()
#>   pca: PCA(n_components = 0.95)
#>   classify: LogisticRegression(C = 1, fit_intercept = TRUE, max_iter = 100, tol = 1e-08)
```

## Cross-validate, then fit

Each fold fits its own copy of the whole pipeline, so the scaler and the
PCA never see held-out rows.

``` r

scores <- cross_val_score(model, d$X_train, d$y_train, cv = 5)
round(scores, 3)
#> [1] 0.958 0.958 0.875 0.958 0.833
```

``` r

model$fit(d$X_train, d$y_train)
pred <- model$predict(d$X_test)
confusion_matrix(d$y_test, pred)
#>             predicted
#> actual       setosa versicolor virginica
#>   setosa         10          0         0
#>   versicolor      0          7         2
#>   virginica       0          1        10
classification_report(d$y_test, pred)
#>            precision    recall        f1 support
#> setosa     1.0000000 1.0000000 1.0000000      10
#> versicolor 0.8750000 0.7777778 0.8235294       9
#> virginica  0.8333333 0.9090909 0.8695652      11
head(model$predict_proba(d$X_test), 3)
#>           setosa   versicolor    virginica
#> 74  1.283136e-02 0.7781524231 2.090162e-01
#> 19  9.714993e-01 0.0284991859 1.496676e-06
#> 119 1.796919e-08 0.0008390014 9.991610e-01
```

Fitted steps are in `steps_`, and fitted attributes end in an
underscore:

``` r

model$steps_$pca$explained_variance_ratio_
#> [1] 0.7255142 0.2300092
model$steps_$classify$coef_
#>                  PC1        PC2
#> setosa     -2.771937  0.5124759
#> versicolor -0.196938 -0.1130102
#> virginica   2.968875 -0.3994657
```

## Regression

``` r

X <- mtcars[c("wt", "hp")]
y <- mtcars$mpg
cv <- KFold$new(4, shuffle = TRUE, random_state = 7)

cross_val_score(LinearRegression$new(), X, y, cv = cv)
#> [1] 0.1471895 0.7708885 0.7289526 0.8457141
cross_val_score(RandomForestRegressor$new(random_state = 42), X, y, cv = cv)
#> [1] 0.4392644 0.7418283 0.6659117 0.8994836

LinearRegression$new()$fit(X, y)$coef_
#>          wt          hp 
#> -3.87783074 -0.03177295
```

A whole-number `cv` cuts the rows into consecutive blocks without
shuffling. That is scikit-learn’s default, and it is misleading when
rows are sorted, which is why this example passes a shuffled splitter.

## Mixed data frames

`ColumnTransformer` prepares each kind of column its own way, so a data
frame with numbers and text goes straight into a pipeline. Columns can
be picked by name, by position or by type with
[`make_column_selector()`](https://rprodigest.github.io/sklearnR/reference/make_column_selector.md).

``` r

cars <- data.frame(mtcars[c("mpg", "wt", "hp")],
                   gears = as.character(mtcars$gear),
                   am = mtcars$am)
prep <- ColumnTransformer$new(list(
  list("num", StandardScaler$new(),
       make_column_selector(dtype_include = "numeric", pattern = "^[^a]")),
  list("cat", OneHotEncoder$new(handle_unknown = "ignore"), "gears")
))
model <- Pipeline$new(list(prep = prep, classify = LogisticRegression$new()))
model$fit(cars, cars$am)
model$steps_$prep$get_feature_names_out()
#> [1] "num__mpg"     "num__wt"      "num__hp"      "cat__gears_3" "cat__gears_4"
#> [6] "cat__gears_5"
```

## Working with R’s own tools

Fitted models answer R’s generics as well as the scikit-learn methods:
`predict(model, newdata, type = "prob")`,
[`as.data.frame()`](https://rdrr.io/r/base/as.data.frame.html) for a
grid search, `tidy()` and `glance()` (from ‘generics’, as used by
‘broom’) and `autoplot()` (from ‘ggplot2’).

``` r

head(predict(model, cars, type = "prob"), 3)
#>              0         1
#> [1,] 0.3539323 0.6460677
#> [2,] 0.4556293 0.5443707
#> [3,] 0.2439085 0.7560915
report <- classification_report(cars$am, predict(model, cars))
if (requireNamespace("generics", quietly = TRUE)) generics::tidy(report)
#> # A tibble: 2 × 5
#>   class precision recall    f1 support
#>   <chr>     <dbl>  <dbl> <dbl>   <dbl>
#> 1 0             1      1     1      19
#> 2 1             1      1     1      13
```
