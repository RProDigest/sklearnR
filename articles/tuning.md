# Missing values, categories and tuning

## Missing values

`airquality` has gaps in `Ozone` and `Solar.R`. Put `SimpleImputer`
first in the pipeline, so that each fold fills gaps using its own
training rows only.

``` r

X <- airquality[c("Ozone", "Solar.R", "Wind")]
y <- airquality$Temp
colSums(is.na(X))
#>   Ozone Solar.R    Wind 
#>      37       7       0

model <- Pipeline$new(list(
  impute = SimpleImputer$new(),
  scale  = StandardScaler$new(),
  forest = RandomForestRegressor$new(n_estimators = 100, random_state = 42)
))
cv <- KFold$new(5, shuffle = TRUE, random_state = 42)
cross_val_score(model, X, y, cv = cv)
#> [1] 0.1299246 0.2289216 0.3349980 0.5671750 0.4509973
```

`add_indicator = TRUE` also tells the model which values were filled in.

## Tuning

Name each parameter as `step__parameter`. Every combination is scored on
the same folds, and the best one is refitted on all the data.

``` r

search <- GridSearchCV$new(model, list(
  impute__strategy     = c("mean", "median"),
  forest__max_features = c(0.4, 0.7, 1)
), cv = cv, scoring = "neg_root_mean_squared_error")

search$fit(X, y)
search$best_params_
#> $forest__max_features
#> [1] 0.7
#> 
#> $impute__strategy
#> [1] "median"
search$cv_results_[c("param_impute__strategy", "param_forest__max_features",
                     "mean_test_score", "std_test_score", "rank_test_score")]
#>   param_impute__strategy param_forest__max_features mean_test_score
#> 1                   mean                        0.4       -7.414807
#> 2                 median                        0.4       -7.338267
#> 3                   mean                        0.7       -7.455227
#> 4                 median                        0.7       -7.303688
#> 5                   mean                        1.0       -7.516180
#> 6                 median                        1.0       -7.389711
#>   std_test_score rank_test_score
#> 1      0.6840327               4
#> 2      0.6076865               2
#> 3      0.7109140               5
#> 4      0.5635072               1
#> 5      0.6534354               6
#> 6      0.5756495               3
```

Scores named `neg_` are errors with the sign flipped, so larger is
always better.

`best_score_` is slightly optimistic, because it is the highest of
several noisy scores. For an honest estimate, judge the search on rows
it never saw, or cross-validate the search itself:

``` r

simple <- GridSearchCV$new(LogisticRegression$new(), list(C = c(0.01, 1, 100)))
cross_val_score(simple, iris[, 1:4], iris$Species)
#> [1] 0.9666667 1.0000000 0.9666667 0.9333333 1.0000000
```

## Categories

`OneHotEncoder` turns each category into a 0/1 column.

``` r

encoder <- OneHotEncoder$new(handle_unknown = "ignore")
head(encoder$fit_transform(CO2[c("Type", "Treatment")]), 3)
#>      Type_Quebec Type_Mississippi Treatment_nonchilled Treatment_chilled
#> [1,]           1                0                    1                 0
#> [2,]           1                0                    1                 0
#> [3,]           1                0                    1                 0
```

Use `handle_unknown = "ignore"` when cross-validating with rare
categories. A training fold may not contain all of them, and the default
is to stop.

## Mixed numeric and text columns

A pipeline applies each step to every column, and there is no
`ColumnTransformer` yet. For mixed data, encode the text columns first
and join the result to the numeric ones:

``` r

d <- train_test_split(CO2[c("Type", "Treatment", "conc")], CO2$uptake,
                      test_size = 0.25, random_state = 42)

text <- c("Type", "Treatment")
encoder <- OneHotEncoder$new(drop = "first")$fit(d$X_train[text])
prepare <- function(X) cbind(conc = X$conc, encoder$transform(X[text]))

model <- LinearRegression$new()$fit(prepare(d$X_train), d$y_train)
model$coef_
#>              conc  Type_Mississippi Treatment_chilled 
#>        0.01641364      -12.14141468       -6.60007641
model$score(prepare(d$X_test), d$y_test)
#> [1] 0.7098237
```

Fit the encoder on the training rows only, as above, so that the test
set stays unseen.
