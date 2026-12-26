# sklearnR 0.1.0 <img src="man/figures/logo.png" align="right" height="139" alt="sklearnR hex logo" />

Native R prototype for the estimator workflow. No Python required.

## Install from the downloaded source archive

```r
install.packages("randomForest")
install.packages(file.choose(), repos = NULL, type = "source")
```

Select sklearnR_0.1.0.tar.gz. The developer ZIP contains the editable project.
To build from that project run R CMD build sklearnR from the parent directory,
then R CMD check --no-manual sklearnR_0.1.0.tar.gz.

## Classify flowers

```r
library(sklearnR)
X <- iris[, 1:4]
y <- iris$Species
d <- train_test_split(X, y, test_size = 0.2, random_state = 42)
model <- Pipeline$new(list(
  StandardScaler$new(),
  PCA$new(n_components = 3),
  RandomForestClassifier$new(n_estimators = 100, random_state = 42)
))
scores <- cross_val_score(model, d$X_train, d$y_train, cv = 5, random_state = 42)
mean(scores)
model$fit(d$X_train, d$y_train)
pred <- model$predict(d$X_test)
head(model$predict_proba(d$X_test))
classification_report(d$y_test, pred)
confusion_matrix(d$y_test, pred)
accuracy_score(d$y_test, pred)
```

## Predict fuel consumption

```r
X <- mtcars[c("wt","hp")]
y <- mtcars$mpg
model <- LinearRegression$new()
model$fit(X, y)
model$predict(X[1:3, ])
cross_val_score(model, X, y, cv = 4, random_state = 7)
```

## Design and limitations

CRAN archived superml on 28 November 2025. Its public final checks show
missing R6 package anchors in KNNTrainer and LabelEncoder documentation.
The archive notice does not specify an exclusive cause.
RFTrainer takes a data frame with a target column name. This independent
implementation accepts separate X and y, with cloned pipeline steps per fold.

- https://cran.r-project.org/package=superml
- https://cran-archive.r-project.org/web/checks/2025/2025-11-28_check_results_superml.html
- https://saraswatmks.github.io/superml/

Use complete finite numeric predictors in identical column order.
Objects are mutable. Use model$clone() for a fresh unfitted model.
Class predictions use the first maximum vote. Probability columns follow
model$classes_. Factor targets return character labels. Logistic regression
is binary and unpenalized. Regression score is R squared, undefined on a single row.
Splits are shuffled and unstratified. Classifier CV is stratified and needs
at least cv examples per class. Set seeds separately for folds and forests.
For temporal or repeated-site telecom measurements use a separate chronological
or site-level holdout to avoid leakage across rows.
No grid search, categorical encoders, missing-value handling or numerical
parity with Python is promised. See help("sklearnR") and tests/smoke.R.
