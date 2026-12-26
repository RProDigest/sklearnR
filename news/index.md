# Changelog

## sklearnR 0.3.0

### New features

- `SimpleImputer` fills in missing values by mean, median, most frequent
  value or a constant, with optional missing-value indicators.
- `OneHotEncoder` turns categories into 0/1 columns, with `drop` and
  `handle_unknown`.
- `GridSearchCV` tunes any estimator or pipeline over a parameter grid.
  It orders candidates and resolves ties as scikit-learn does.
- [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md)
  gains `scoring`, which takes a metric name or a function.
- Estimators and pipelines gain `$set_params()`. Pipelines use
  scikit-learn’s `step__parameter` names.

### Changed behaviour

- [`train_test_split()`](https://rprodigest.github.io/sklearnR/reference/train_test_split.md)
  returns data frames for data frame input. It used to convert them to
  matrices.
- [`train_test_split()`](https://rprodigest.github.io/sklearnR/reference/train_test_split.md),
  [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md)
  and the splitters accept missing values and text columns. Estimators
  that need complete numeric data still reject them.
- Unnamed pipeline steps are named after their class, for example
  `standardscaler`, as in scikit-learn’s `make_pipeline()`.
- `Pipeline` keeps copies of the steps it is given, so changing the
  originals afterwards has no effect.

## sklearnR 0.2.0

This release brings defaults and results in line with scikit-learn, so
some results differ from 0.1.0.

### Changed results

- `LogisticRegression` applies an L2 penalty by default (`C = 1`), as
  scikit-learn does. Use `C = Inf` for the previous unpenalised fit.
- `PCA` signs components by scikit-learn’s convention.
- `LinearRegression` returns the minimum-norm solution for collinear or
  wide data instead of dropping columns.
- `RandomForestRegressor` tries every feature at each split and grows
  trees until leaves are pure.
- [`train_test_split()`](https://rprodigest.github.io/sklearnR/reference/train_test_split.md)
  selects the same rows, in the same order, as scikit-learn for a given
  `random_state`.
- [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md)
  no longer shuffles. Its `random_state` argument is replaced by
  splitters, for example
  `cv = StratifiedKFold$new(5, shuffle = TRUE, random_state = 42)`.
- [`confusion_matrix()`](https://rprodigest.github.io/sklearnR/reference/classification_metrics.md)
  orders numeric classes by value, so 10 follows 9.

### New features

- `LogisticRegression` handles three or more classes and gains `C`,
  `fit_intercept`, `max_iter` and `tol`.
- `LinearRegression` gains `fit_intercept`.
- `PCA` accepts a fractional `n_components`, such as 0.95.
- [`train_test_split()`](https://rprodigest.github.io/sklearnR/reference/train_test_split.md)
  accepts a whole number of test rows.
- Random forests gain `max_features`.
- New splitters `KFold` and `StratifiedKFold`.
- Estimators expose scikit-learn’s fitted attributes, including `coef_`,
  `intercept_`, `components_`, `explained_variance_ratio_`, `mean_` and
  `scale_`. These replace `model_`; the underlying random forest is now
  `forest_`.
- Pipeline steps can be named, and estimators and pipelines print their
  settings.

## sklearnR 0.1.0

- First version: scaling, PCA, linear and logistic regression, random
  forests, pipelines, cross-validation and metrics.
