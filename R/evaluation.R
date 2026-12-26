train_test_split <- function(X,y,test_size=0.25,random_state=NULL) {
  X <- features(X)
  validate(X,y)
  n <- nrow(X)
  k <- ceiling(test_size*n)
  stopifnot(length(k)==1,k>0,k<n)
  i <- seeded(random_state,sample.int(n,k))
  list(X_train=X[-i,,drop=FALSE],X_test=X[i,,drop=FALSE],
       y_train=y[-i],y_test=y[i])
}

cross_val_score <- function(estimator,X,y,cv=5,random_state=NULL) {
  X <- features(X)
  validate(X,y)
  stopifnot(length(cv)==1,cv>=2,cv<=nrow(X),cv==floor(cv))
  groups <- if (estimator$classifier) split(seq_along(y),y,drop=TRUE) else list(seq_along(y))
  if (any(lengths(groups)<cv)) stop("Reduce cv to the smallest group size")
  fold <- seeded(random_state,{
    f <- integer(length(y))
    for (g in groups) f[g] <- sample(rep_len(seq_len(cv),length(g)))
    f
  })
  vapply(seq_len(cv),function(j) {
    test <- fold==j
    model <- estimator$clone()
    model$fit(X[!test,,drop=FALSE],y[!test])
    model$score(X[test,,drop=FALSE],y[test])
  },numeric(1))
}

paired <- function(y_true,y_pred) {
  stopifnot(length(y_true)>0,length(y_true)==length(y_pred),
            !anyNA(y_true),!anyNA(y_pred))
}
accuracy_score <- function(y_true,y_pred) {
  paired(y_true,y_pred)
  mean(as.character(y_true)==as.character(y_pred))
}
confusion_matrix <- function(y_true,y_pred) {
  paired(y_true,y_pred)
  a <- as.character(y_true)
  b <- as.character(y_pred)
  lev <- sort(unique(c(a,b)))
  table(actual=factor(a,lev),predicted=factor(b,lev))
}
classification_report <- function(y_true,y_pred) {
  cm <- confusion_matrix(y_true,y_pred)
  hit <- diag(cm)
  data.frame(precision=hit/pmax(1,colSums(cm)),recall=hit/pmax(1,rowSums(cm)),
             f1=2*hit/pmax(1,rowSums(cm)+colSums(cm)),support=rowSums(cm),
             row.names=rownames(cm))
}
mean_squared_error <- function(y_true,y_pred) {
  paired(y_true,y_pred)
  mean((y_true-y_pred)^2)
}
r2_score <- function(y_true,y_pred) {
  err <- mean_squared_error(y_true,y_pred)
  if (length(y_true)<2) return(NA_real_)
  v <- mean((y_true-mean(y_true))^2)
  if (v==0) as.numeric(err==0) else 1-err/v
}
