#' Multi-layer perceptrons
#'
#' Fully connected neural networks, following
#' `sklearn.neural_network.MLPClassifier` and `MLPRegressor`: Glorot-uniform
#' initial weights, an L2 penalty `alpha`, and the `"adam"`, `"sgd"` or
#' `"lbfgs"` solvers. The classifier ends in a logistic unit for two classes
#' and softmax otherwise; the regressor is linear with half squared error.
#'
#' This is a first, pure-R version. Initial weights and mini-batches come from
#' R's generator, so fits agree with scikit-learn statistically, not weight by
#' weight. Early stopping on a validation split, momentum schedules other than
#' Nesterov's, and `partial_fit()` are not provided yet.
#'
#' @section Construction:
#' `MLPClassifier$new(hidden_layer_sizes = 100, activation = "relu",
#' solver = "adam", alpha = 1e-4, batch_size = "auto",
#' learning_rate_init = 1e-3, max_iter = 200, shuffle = TRUE,
#' random_state = NULL, tol = 1e-4, momentum = 0.9, beta_1 = 0.9,
#' beta_2 = 0.999, epsilon = 1e-8, n_iter_no_change = 10, max_fun = 15000)`
#'
#' `MLPRegressor$new(...)` with the same arguments.
#'
#' * `hidden_layer_sizes`: units in each hidden layer, such as `c(50, 20)`.
#' * `activation`: `"relu"`, `"tanh"`, `"logistic"` or `"identity"`.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)`,
#' `$clone()` and, for the classifier, `$predict_proba(X)`.
#'
#' @section Fitted attributes:
#' `coefs_` and `intercepts_` (one per layer), `loss_`, `loss_curve_`
#' (stochastic solvers), `n_iter_`, `n_layers_`, `out_activation_`,
#' `n_features_in_`, `feature_names_in_` and, for the classifier, `classes_`.
#'
#' @format NULL
#' @usage NULL
#' @name mlp
#' @examples
#' net <- MLPClassifier$new(hidden_layer_sizes = 10, solver = "lbfgs",
#'                          random_state = 1)
#' net$fit(scale(iris[1:4]), iris$Species)$score(scale(iris[1:4]), iris$Species)
NULL

mlp_params <- function(hidden_layer_sizes, activation, solver, alpha,
                       batch_size, learning_rate_init, max_iter, shuffle,
                       random_state, tol, momentum, beta_1, beta_2, epsilon,
                       n_iter_no_change, max_fun) {
  list(hidden_layer_sizes = hidden_layer_sizes, activation = activation,
       solver = solver, alpha = alpha, batch_size = batch_size,
       learning_rate_init = learning_rate_init, max_iter = max_iter,
       shuffle = shuffle, random_state = random_state, tol = tol,
       momentum = momentum, beta_1 = beta_1, beta_2 = beta_2,
       epsilon = epsilon, n_iter_no_change = n_iter_no_change,
       max_fun = max_fun)
}

activations <- list(
  identity = list(f = function(z) z, d = function(a) 1),
  relu = list(f = function(z) pmax(z, 0), d = function(a) (a > 0) * 1),
  tanh = list(f = tanh, d = function(a) 1 - a^2),
  logistic = list(f = stats::plogis, d = function(a) a * (1 - a))
)

mlp_forward <- function(W, b, X, hidden, out) {
  a <- list(X)
  L <- length(W)
  for (l in seq_len(L)) {
    z <- sweep(a[[l]] %*% W[[l]], 2, b[[l]], "+")
    a[[l + 1]] <- if (l < L) hidden$f(z) else switch(out,
      identity = z, logistic = stats::plogis(z), softmax = softmax(z))
  }
  a
}

mlp_fit <- function(X, y, params, classify) {
  act <- activations[[params$activation]]
  if (is.null(act)) {
    stop("activation must be \"relu\", \"tanh\", \"logistic\" or ",
         "\"identity\"", call. = FALSE)
  }
  stopifnot(params$solver %in% c("adam", "sgd", "lbfgs"),
            is_count(params$max_iter), all(params$hidden_layer_sizes >= 1))
  if (classify) {
    k <- nlevels(y)
    Y <- stats::model.matrix(~ y - 1)
    if (k == 2) Y <- Y[, 2, drop = FALSE]
    out <- if (k == 2) "logistic" else "softmax"
  } else {
    Y <- as.matrix(y)
    out <- "identity"
  }
  sizes <- c(ncol(X), params$hidden_layer_sizes, ncol(Y))
  L <- length(sizes) - 1
  init <- function() {
    factor <- if (params$activation == "logistic") 2 else 6
    lapply(seq_len(L), function(l) {
      bound <- sqrt(factor / (sizes[l] + sizes[l + 1]))
      list(W = matrix(stats::runif(sizes[l] * sizes[l + 1], -bound, bound),
                      sizes[l]),
           b = stats::runif(sizes[l + 1], -bound, bound))
    })
  }
  loss_grad <- function(W, b, Xb, Yb) {
    n <- nrow(Xb)
    a <- mlp_forward(W, b, Xb, act, out)
    p <- a[[L + 1]]
    loss <- if (out == "identity") mean((Yb - p)^2) / 2 else {
      p <- pmin(pmax(p, 1e-10), 1 - 1e-10)
      if (out == "logistic") -mean(Yb * log(p) + (1 - Yb) * log(1 - p)) else
        -sum(Yb * log(p)) / n
    }
    loss <- loss + 0.5 * params$alpha * sum(vapply(W, function(w) sum(w^2), 0)) / n
    delta <- a[[L + 1]] - Yb
    gW <- gb <- vector("list", L)
    for (l in L:1) {
      gW[[l]] <- (crossprod(a[[l]], delta) + params$alpha * W[[l]]) / n
      gb[[l]] <- colMeans(delta)
      if (l > 1) delta <- (delta %*% t(W[[l]])) * act$d(a[[l]])
    }
    list(loss = loss, gW = gW, gb = gb)
  }
  layers <- init()
  W <- lapply(layers, `[[`, "W")
  b <- lapply(layers, `[[`, "b")
  n <- nrow(X)
  curve <- numeric()
  it <- 0
  if (params$solver == "lbfgs") {
    shapes <- lapply(W, dim)
    pack <- function(W, b) c(unlist(lapply(W, as.vector)), unlist(b))
    unpack <- function(theta) {
      pos <- 0
      Wn <- lapply(shapes, function(s) {
        m <- matrix(theta[pos + seq_len(prod(s))], s[1], s[2])
        pos <<- pos + prod(s)
        m
      })
      bn <- lapply(shapes, function(s) {
        v <- theta[pos + seq_len(s[2])]
        pos <<- pos + s[2]
        v
      })
      list(W = Wn, b = bn)
    }
    cache <- new.env()
    evaluate <- function(theta) {
      if (!identical(cache$theta, theta)) {
        u <- unpack(theta)
        cache$theta <- theta
        cache$res <- loss_grad(u$W, u$b, X, Y)
      }
      cache$res
    }
    opt <- stats::optim(pack(W, b), function(t) evaluate(t)$loss,
                        function(t) {
                          r <- evaluate(t)
                          pack(r$gW, r$gb)
                        },
                        method = "L-BFGS-B",
                        control = list(maxit = params$max_iter,
                                       pgtol = params$tol))
    u <- unpack(opt$par)
    W <- u$W
    b <- u$b
    it <- unname(opt$counts[2])
    loss <- opt$value
    if (opt$convergence == 1) {
      warning("The network did not converge in max_iter iterations",
              call. = FALSE)
    }
  } else {
    batch <- if (identical(params$batch_size, "auto")) min(200, n) else
      min(params$batch_size, n)
    lr <- params$learning_rate_init
    mW <- lapply(W, function(w) w * 0)
    mb <- lapply(b, function(v) v * 0)
    vW <- mW
    vb <- mb
    step <- 0
    best <- Inf
    stale <- 0
    converged <- FALSE
    for (it in seq_len(params$max_iter)) {
      order <- if (params$shuffle) sample.int(n) else seq_len(n)
      total <- 0
      for (start in seq(1, n, by = batch)) {
        rows <- order[start:min(start + batch - 1, n)]
        r <- loss_grad(W, b, X[rows, , drop = FALSE], Y[rows, , drop = FALSE])
        total <- total + r$loss * length(rows)
        step <- step + 1
        for (l in seq_len(L)) {
          if (params$solver == "adam") {
            b1 <- params$beta_1
            b2 <- params$beta_2
            mW[[l]] <- b1 * mW[[l]] + (1 - b1) * r$gW[[l]]
            mb[[l]] <- b1 * mb[[l]] + (1 - b1) * r$gb[[l]]
            vW[[l]] <- b2 * vW[[l]] + (1 - b2) * r$gW[[l]]^2
            vb[[l]] <- b2 * vb[[l]] + (1 - b2) * r$gb[[l]]^2
            rate <- lr * sqrt(1 - b2^step) / (1 - b1^step)
            W[[l]] <- W[[l]] - rate * mW[[l]] / (sqrt(vW[[l]]) + params$epsilon)
            b[[l]] <- b[[l]] - rate * mb[[l]] / (sqrt(vb[[l]]) + params$epsilon)
          } else {
            mu <- params$momentum
            mW[[l]] <- mu * mW[[l]] - lr * r$gW[[l]]
            mb[[l]] <- mu * mb[[l]] - lr * r$gb[[l]]
            W[[l]] <- W[[l]] + mW[[l]]
            b[[l]] <- b[[l]] + mb[[l]]
          }
        }
      }
      loss <- total / n
      curve <- c(curve, loss)
      if (loss > best - params$tol) stale <- stale + 1 else stale <- 0
      if (loss < best) best <- loss
      if (stale > params$n_iter_no_change) {
        converged <- TRUE
        break
      }
    }
    if (!converged) {
      warning("The network did not converge in max_iter iterations",
              call. = FALSE)
    }
  }
  list(coefs_ = W, intercepts_ = b, loss_ = loss,
       loss_curve_ = if (length(curve)) curve, n_iter_ = it,
       n_layers_ = L + 1, out_activation_ = out)
}

mlp_output <- function(self, X) {
  act <- activations[[self$params$activation]]
  a <- mlp_forward(self$coefs_, self$intercepts_, X, act,
                   self$out_activation_)
  a[[length(a)]]
}

#' @rdname mlp
#' @format NULL
#' @usage NULL
#' @export
MLPClassifier <- list(new = function(hidden_layer_sizes = 100,
                                     activation = "relu", solver = "adam",
                                     alpha = 1e-4, batch_size = "auto",
                                     learning_rate_init = 1e-3, max_iter = 200,
                                     shuffle = TRUE, random_state = NULL,
                                     tol = 1e-4, momentum = 0.9, beta_1 = 0.9,
                                     beta_2 = 0.999, epsilon = 1e-8,
                                     n_iter_no_change = 10, max_fun = 15000) {
  new_estimator(
    "MLPClassifier", "classifier",
    mlp_params(hidden_layer_sizes, activation, solver, alpha, batch_size,
               learning_rate_init, max_iter, shuffle, random_state, tol,
               momentum, beta_1, beta_2, epsilon, n_iter_no_change, max_fun),
    fit = function(X, y, params) {
      with_seed(params$random_state, mlp_fit(X, y, params, TRUE))
    },
    predict_proba = function(self, X) {
      p <- mlp_output(self, X)
      if (ncol(p) == 1) cbind(1 - p[, 1], p[, 1]) else p
    }
  )
})

#' @rdname mlp
#' @format NULL
#' @usage NULL
#' @export
MLPRegressor <- list(new = function(hidden_layer_sizes = 100,
                                    activation = "relu", solver = "adam",
                                    alpha = 1e-4, batch_size = "auto",
                                    learning_rate_init = 1e-3, max_iter = 200,
                                    shuffle = TRUE, random_state = NULL,
                                    tol = 1e-4, momentum = 0.9, beta_1 = 0.9,
                                    beta_2 = 0.999, epsilon = 1e-8,
                                    n_iter_no_change = 10, max_fun = 15000) {
  new_estimator(
    "MLPRegressor", "regressor",
    mlp_params(hidden_layer_sizes, activation, solver, alpha, batch_size,
               learning_rate_init, max_iter, shuffle, random_state, tol,
               momentum, beta_1, beta_2, epsilon, n_iter_no_change, max_fun),
    fit = function(X, y, params) {
      with_seed(params$random_state, mlp_fit(X, y, params, FALSE))
    },
    predict = function(self, X) {
      p <- mlp_output(self, X)
      if (ncol(p) == 1) p[, 1] else p
    },
    targets = "multi"
  )
})
