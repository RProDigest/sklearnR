\name{sklearnR}
\alias{Pipeline}
\alias{StandardScaler}
\alias{PCA}
\alias{LinearRegression}
\alias{LogisticRegression}
\alias{RandomForestClassifier}
\alias{RandomForestRegressor}
\alias{train_test_split}
\alias{cross_val_score}
\alias{accuracy_score}
\alias{confusion_matrix}
\alias{classification_report}
\alias{mean_squared_error}
\alias{r2_score}
\title{Estimators, pipelines and evaluation}
\description{Use numeric matrices or numeric data frames with complete observations.}
\usage{
train_test_split(X, y, test_size = 0.25, random_state = NULL)
cross_val_score(estimator, X, y, cv = 5, random_state = NULL)
accuracy_score(y_true, y_pred)
confusion_matrix(y_true, y_pred)
classification_report(y_true, y_pred)
mean_squared_error(y_true, y_pred)
r2_score(y_true, y_pred)
}
\arguments{
\item{X}{Numeric predictors.}
\item{y}{Target vector.}
\item{test_size}{Fraction held out, rounded up.}
\item{random_state}{Optional integer seed.}
\item{estimator}{Model or pipeline instance.}
\item{cv}{Fold count, at most the smallest class count for classifiers.}
\item{y_true,y_pred}{Observed and predicted vectors.}
}
\details{Construct objects with StandardScaler$new(), PCA$new(n_components=NULL),
LinearRegression$new(), LogisticRegression$new() (binary, unpenalized),
RandomForestClassifier$new(n_estimators=100, random_state=NULL) or
RandomForestRegressor$new(n_estimators=100, random_state=NULL).
Pipeline$new(steps) takes a list ending with an estimator.
Call $fit(X,y), then $predict(X), $score(X,y) or $predict_proba(X)
for classifiers. Transformers support $fit(X), $transform(X) and $fit_transform(X).
Scaling uses population variance.}
\value{Splitting returns X_train, X_test, y_train and y_test in a list.
Cross-validation returns fold accuracies or R-squared values. Metrics return
numbers, a contingency table or a per-class data frame with zero for undefined ratios.
Constructors return mutable environments.}
\examples{
X <- iris[,1:4]
y <- iris$Species
p <- Pipeline$new(list(StandardScaler$new(), RandomForestClassifier$new(50,42)))
cross_val_score(p,X,y,cv=3,random_state=42)
}
