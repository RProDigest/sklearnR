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
#>            setosa   versicolor    virginica
#> [1,] 1.283136e-02 0.7781524231 2.090162e-01
#> [2,] 9.714993e-01 0.0284991859 1.496676e-06
#> [3,] 1.796919e-08 0.0008390014 9.991610e-01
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
