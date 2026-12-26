library(sklearnR)
X <- iris[,1:4]
y <- iris$Species
set.seed(7)
seed <- .Random.seed
d <- train_test_split(X,y,0.2,42)
p <- Pipeline$new(list(StandardScaler$new(),PCA$new(3),RandomForestClassifier$new(100,42)))
p$fit(d$X_train,d$y_train)
a <- p$predict(d$X_test)
print(confusion_matrix(d$y_test,a))
print(p$score(d$X_test,d$y_test))
s <- cross_val_score(p,X,y,5,42)
print(s)
stopifnot(mean(s)>.85, identical(a,p$predict(d$X_test)),identical(seed,.Random.seed),
          all(abs(rowSums(p$predict_proba(d$X_test))-1)<1e-8),
          identical(p$steps_[[1]]$model_$center,colMeans(d$X_train)),
          inherits(try(p$predict(X[,4:1]),silent=TRUE),"try-error"))
z <- StandardScaler$new()$fit_transform(cbind(1:3,1))
stopifnot(abs(mean(z[,1]^2)-1)<1e-8,all(z[,2]==0))
m <- LinearRegression$new()$fit(X,2*X[,1]+1)
stopifnot(m$score(X,2*X[,1]+1)>.99999)
b <- LogisticRegression$new()$fit(X[,2,drop=FALSE],as.integer(y=="setosa"))
stopifnot(ncol(b$predict_proba(X[,2,drop=FALSE]))==2)
r <- RandomForestRegressor$new(30,42)$fit(X,X[,1])
stopifnot(r$score(X,X[,1])>.9,mean_squared_error(1:2,2:3)==1,
          classification_report(c("a","b"),c("a","a"))[2,"f1"]==0)
