features <- function(X) {
  X <- as.matrix(X)
  if (!is.numeric(X) || !length(X) || any(!is.finite(X)) ||
      anyDuplicated(colnames(X))) stop("Supply complete numeric features with unique names")
  X
}

seeded <- function(seed, expr) {
  if (is.null(seed)) return(force(expr))
  old <- get0(".Random.seed", envir=.GlobalEnv, inherits=FALSE)
  on.exit(if (is.null(old)) rm(".Random.seed", envir=.GlobalEnv) else
    assign(".Random.seed", old, envir=.GlobalEnv))
  set.seed(seed)
  force(expr)
}

validate <- function(X,y) {
  if (!is.atomic(y) || !is.null(dim(y)) || length(y)!=nrow(X) || anyNA(y))
    stop("Expected one complete target per row")
}

# Each factory creates a fresh environment. Commit fitted state only on success.
make_model <- function(kind, trees=100, seed=NULL, components=NULL) {
  force(kind); force(trees); force(seed); force(components)
  obj <- new.env(parent=emptyenv())
  obj$clone <- function() make_model(kind, trees, seed, components)
  obj$classifier <- kind %in% c("rf","logit")
  obj$fit <- function(X,y=NULL) {
    X <- features(X)
    if (!kind %in% c("scale","pca")) {
      validate(X,y)
      if (obj$classifier) {
        labels <- if (is.factor(y)) levels(droplevels(y)) else sort(unique(y))
        if (length(labels)<2 || (kind=="logit" && length(labels)!=2))
          stop("Check number of target classes")
        y <- factor(y, levels=labels)
      } else if (!is.numeric(y) || any(!is.finite(y))) stop("Expected numeric response")
    }
    fit <- switch(kind,
      scale={
        center <- colMeans(X)
        spread <- sqrt(colMeans(sweep(X,2,center)^2))
        spread[spread==0] <- 1
        list(center=center, spread=spread)
      },
      pca={
        k <- if (is.null(components)) min(dim(X)) else components
        stopifnot(length(k)==1,k>=1,k<=min(dim(X)),k==floor(k))
        stats::prcomp(X,rank.=k)
      },
      linear=stats::lm.fit(cbind(1,X),y),
      logit=stats::glm.fit(cbind(1,X),as.integer(y)-1,family=stats::binomial()),
      seeded(seed,randomForest::randomForest(x=X,y=y,ntree=trees)))
    if (obj$classifier) obj$classes_ <- labels
    obj$model_ <- fit
    obj$n_features_in_ <- ncol(X)
    obj$feature_names_in_ <- colnames(X)
    invisible(obj)
  }
  check <- function(X) {
    if (is.null(obj$model_)) stop("Call fit first")
    X <- features(X)
    if (ncol(X)!=obj$n_features_in_ || !identical(colnames(X),obj$feature_names_in_))
      stop("Feature count, names or order changed")
    X
  }
  if (kind %in% c("scale","pca")) {
    obj$transform <- function(X) {
      X <- check(X)
      m <- obj$model_
      if (kind=="pca") return(stats::predict(m,X))
      sweep(sweep(X,2,m$center),2,m$spread,"/")
    }
    obj$fit_transform <- function(X,y=NULL) obj$fit(X,y)$transform(X)
    return(obj)
  }
  eta <- function(X) {
    b <- obj$model_$coefficients
    b[is.na(b)] <- 0
    drop(cbind(1,X) %*% b)
  }
  if (obj$classifier) obj$predict_proba <- function(X) {
    X <- check(X)
    if (kind=="rf") return(stats::predict(obj$model_,X,type="prob"))
    p <- stats::plogis(eta(X))
    out <- cbind(1-p,p)
    colnames(out) <- obj$classes_
    out
  }
  obj$predict <- function(X) {
    if (obj$classifier)
      return(obj$classes_[max.col(obj$predict_proba(X),ties.method="first")])
    X <- check(X)
    if (kind=="linear") eta(X) else stats::predict(obj$model_,X)
  }
  obj$score <- function(X,y) {
    pred <- obj$predict(X)
    if (obj$classifier) accuracy_score(y,pred) else r2_score(y,pred)
  }
  obj
}

StandardScaler <- list(new=function() make_model("scale"))
PCA <- list(new=function(n_components=NULL) make_model("pca",components=n_components))
LinearRegression <- list(new=function() make_model("linear"))
LogisticRegression <- list(new=function() make_model("logit"))
RandomForestClassifier <- list(new=function(n_estimators=100,random_state=NULL)
  make_model("rf",n_estimators,random_state))
RandomForestRegressor <- list(new=function(n_estimators=100,random_state=NULL)
  make_model("rfr",n_estimators,random_state))
