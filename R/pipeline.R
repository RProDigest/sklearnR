Pipeline <- list(new=function(steps) {
  n <- length(steps)
  stopifnot(n>=1,is.function(steps[[n]]$predict))
  obj <- new.env(parent=emptyenv())
  obj$classifier <- steps[[n]]$classifier
  obj$clone <- function() Pipeline$new(lapply(steps,function(s) s$clone()))
  obj$fit <- function(X,y) {
    fresh <- lapply(steps,function(s) s$clone())
    for (i in seq_len(n-1)) X <- fresh[[i]]$fit_transform(X,y)
    fresh[[n]]$fit(X,y)
    obj$steps_ <- fresh
    obj$classes_ <- fresh[[n]]$classes_
    invisible(obj)
  }
  apply_steps <- function(X) {
    if (is.null(obj$steps_)) stop("Call fit first")
    for (i in seq_len(n-1)) X <- obj$steps_[[i]]$transform(X)
    X
  }
  obj$predict <- function(X) {
    z <- apply_steps(X)
    obj$steps_[[n]]$predict(z)
  }
  if (obj$classifier) obj$predict_proba <- function(X) {
    z <- apply_steps(X)
    obj$steps_[[n]]$predict_proba(z)
  }
  obj$score <- function(X,y) {
    z <- apply_steps(X)
    obj$steps_[[n]]$score(z,y)
  }
  obj
})
