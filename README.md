# sklearnR <img src="man/figures/logo.png" align="right" height="139" alt="sklearnR hex logo" />

<!-- badges: start -->
[![R-CMD-check](https://github.com/RProDigest/sklearnR/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/RProDigest/sklearnR/actions/workflows/R-CMD-check.yaml)
[![R package](https://img.shields.io/badge/R%20package-v0.3.0-276DC3?logo=r&logoColor=white)](https://github.com/RProDigest/sklearnR/blob/main/NEWS.md)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE.md)
<!-- badges: end -->

sklearnR brings the estimator workflow of Python's
[scikit-learn](https://scikit-learn.org) to native R. No Python installation is
needed, and results are tested against scikit-learn itself.

It provides:

- **Transformers**: `StandardScaler`, `PCA`, `SimpleImputer`, `OneHotEncoder`.
- **Models**: `LinearRegression`, `LogisticRegression` (binary and multinomial),
  `RandomForestClassifier`, `RandomForestRegressor`.
- **Pipelines and model selection**: `Pipeline`, `train_test_split()`,
  `cross_val_score()`, `GridSearchCV`, `KFold`, `StratifiedKFold`.
- **Metrics**: `accuracy_score()`, `confusion_matrix()`,
  `classification_report()`, `mean_squared_error()`, `r2_score()`.

## Installation

```r
# install.packages("remotes")
remotes::install_github("RProDigest/sklearnR")
```

## Quick start

```r
library(sklearnR)

d <- train_test_split(iris[, 1:4], iris$Species,
                      test_size = 0.2, random_state = 42)

model <- Pipeline$new(list(
  scale    = StandardScaler$new(),
  pca      = PCA$new(n_components = 0.95),
  classify = LogisticRegression$new(C = 1)
))

cross_val_score(model, d$X_train, d$y_train, cv = 5)

model$fit(d$X_train, d$y_train)
model$score(d$X_test, d$y_test)
confusion_matrix(d$y_test, model$predict(d$X_test))
```

Tune a pipeline by naming the step and the parameter:

```r
search <- GridSearchCV$new(model, list(
  pca__n_components = 1:3,
  classify__C       = c(0.01, 0.1, 1, 10)
), cv = 5)

search$fit(d$X_train, d$y_train)
search$best_params_
search$score(d$X_test, d$y_test)
```

The same code in Python differs mainly in punctuation: `$new()` constructs an
object, and `$` replaces the dot.

## How close is it to scikit-learn?

The test suite compares sklearnR with saved scikit-learn 1.9.1 results.

| Component | Agreement |
|---|---|
| `train_test_split()`, `KFold`, `StratifiedKFold` | Identical rows for the same `random_state` |
| `StandardScaler`, `PCA`, `SimpleImputer`, `OneHotEncoder`, `LinearRegression`, metrics | Equal to within rounding, including PCA signs and collinear data |
| `LogisticRegression` | Same optimum; about 1e-4 from a default Python fit, whose solver stops earlier |
| `GridSearchCV` | Same candidates, fold scores, ranks and winner on the tested grids |
| Random forests | Similar scores on average, but different trees |

Only the components listed above exist. There is no `ColumnTransformer` yet, so a
pipeline applies each step to every column; `vignette("tuning", package =
"sklearnR")` shows how to handle mixed numeric and text data meanwhile. See
`vignette("parity", package = "sklearnR")` for the details.

## Good to know

- Models need numeric, complete features. Put `SimpleImputer` or `OneHotEncoder`
  first in the pipeline if yours are not.
- Columns must be the same, and in the same order, at prediction time.
- `$fit()` changes the object it is called on. Use `$clone()` for a fresh,
  unfitted copy.
- A whole-number `cv` does not shuffle. For sorted rows, pass
  `KFold$new(5, shuffle = TRUE, random_state = 42)`.
- For time-ordered or repeated-site data, such as telecoms measurements, hold out
  later periods or whole sites so that related rows do not leak into training.

## Reporting problems

Please open an [issue](https://github.com/RProDigest/sklearnR/issues) with a
small reproducible example and, for a parity problem, the Python code and its
output.

## Licence

GPL-3. sklearnR is an independent project and is not affiliated with or endorsed
by the scikit-learn developers.
