#' Multi-layer perceptrons
#'
#' Fully connected neural networks, following
#' `sklearn.neural_network.MLPClassifier` and `MLPRegressor` (scikit-learn
#' 1.10): Glorot-uniform initial weights, an L2 penalty `alpha` divided by the
#' sample size, and the `"adam"`, `"sgd"` or `"lbfgs"` solvers. The classifier
#' ends in a logistic unit for two classes and softmax otherwise and minimises
#' the log loss; the regressor is linear with half squared error, or uses an
#' exponential output with half Poisson deviance when `loss = "poisson"`.
#'
#' A whole-number `random_state` draws from NumPy's `RandomState(random_state)`
#' stream, as scikit-learn does, so the initial weights, the early-stopping
#' split and the order of the mini-batches are those of scikit-learn and the
#' stochastic solvers reach the same weights up to rounding. With
#' `random_state = NULL` R's own generator is used (so `set.seed()` applies).
#' The `"lbfgs"` solver is an R version of the unconstrained L-BFGS-B method
#' that scikit-learn calls through SciPy (10 correction pairs, the same line
#' search and the same stopping rules); it follows SciPy's path closely but not
#' to the last bit.
#'
#' Early stopping holds back `validation_fraction` of the rows, stratified for
#' a two-class classifier and drawn at random otherwise, exactly as
#' scikit-learn; training stops when the validation score (accuracy, or
#' \eqn{R^2} for the regressor) fails to improve by `tol` for more than
#' `n_iter_no_change` epochs, and the weights with the best score are kept.
#' Without early stopping the same rule is applied to the training loss. With
#' `learning_rate = "adaptive"` (solver `"sgd"`) such a stall divides the
#' learning rate by 5 instead, until it falls to 1e-6. As in scikit-learn, a
#' later warm-started fit that finds no better validation score ends with its
#' last weights rather than the earlier best ones.
#'
#' Sample weights and multilabel targets are not supported, and `verbose`
#' prints progress for the stochastic solvers only.
#'
#' @section Construction:
#' `MLPClassifier$new(hidden_layer_sizes = 100, activation = "relu",
#' solver = "adam", alpha = 1e-4, batch_size = "auto",
#' learning_rate = "constant", learning_rate_init = 1e-3, power_t = 0.5,
#' max_iter = 200, shuffle = TRUE, random_state = NULL, tol = 1e-4,
#' verbose = FALSE, warm_start = FALSE, momentum = 0.9,
#' nesterovs_momentum = TRUE, early_stopping = FALSE,
#' validation_fraction = 0.1, beta_1 = 0.9, beta_2 = 0.999, epsilon = 1e-8,
#' n_iter_no_change = 10, max_fun = 15000)`
#'
#' `MLPRegressor$new(loss = "squared_error", hidden_layer_sizes = 100, ...)`
#' with the same arguments after `loss`, in scikit-learn's order.
#'
#' * `loss`: `"squared_error"` or `"poisson"` (regressor only; Poisson needs
#'   non-negative targets).
#' * `hidden_layer_sizes`: units in each hidden layer, such as `c(50, 20)`;
#'   `integer(0)` gives a network without hidden layers.
#' * `activation`: `"relu"`, `"tanh"`, `"logistic"` or `"identity"`.
#' * `solver`: `"adam"`, `"sgd"` or `"lbfgs"`.
#' * `alpha`: strength of the L2 penalty.
#' * `batch_size`: rows per mini-batch, or `"auto"` for `min(200, n)`.
#' * `learning_rate`: schedule for `"sgd"`: `"constant"`, `"invscaling"`
#'   (`learning_rate_init / (t + 1)^power_t` after each epoch, `t` counting
#'   the rows seen) or `"adaptive"`.
#' * `learning_rate_init`, `power_t`: step size and the inverse-scaling power.
#' * `max_iter`: epochs for the stochastic solvers, iterations for `"lbfgs"`.
#' * `shuffle`: shuffle the rows before each epoch.
#' * `random_state`: `NULL` or a whole number from 0 to 2^32 - 1.
#' * `tol`, `n_iter_no_change`: the stopping rule above (`n_iter_no_change`
#'   may be `Inf`); `tol` is also the gradient tolerance of `"lbfgs"`.
#' * `verbose`: print the loss (and validation score) after each epoch.
#' * `warm_start`: `fit()` continues from the current weights instead of
#'   starting again, with a new optimiser as in scikit-learn; the classes,
#'   features and layer sizes must stay the same. Weights assigned to `coefs_`
#'   and `intercepts_` of an unfitted model (a list of matrices and a list of
#'   vectors of the right sizes) are the starting point of its first
#'   `partial_fit()`, and of its first `fit()` when `warm_start = TRUE`.
#' * `momentum`, `nesterovs_momentum`: momentum for `"sgd"`, with or without
#'   Nesterov's correction.
#' * `early_stopping`, `validation_fraction`: hold out rows and stop on their
#'   score (stochastic solvers only).
#' * `beta_1`, `beta_2`, `epsilon`: Adam's parameters.
#' * `max_fun`: largest number of loss evaluations for `"lbfgs"`; as in SciPy
#'   it is checked after each iteration.
#'
#' @section Methods:
#' `$fit(X, y)`, `$partial_fit(X, y)`, `$predict(X)`, `$score(X, y)`,
#' `$set_params(...)`, `$clone()` and, for the classifier,
#' `$predict_proba(X)` and `$partial_fit(X, y, classes = NULL)`.
#'
#' `$partial_fit()` runs one epoch over `X` for the `"sgd"` and `"adam"`
#' solvers, keeping the optimiser's state between calls; the classifier needs
#' every class in `classes` on the first call. It is not available for
#' `"lbfgs"` or with `early_stopping = TRUE`. As in scikit-learn, each call
#' starts the random stream from `random_state` again and sets `n_iter_` to 1.
#'
#' @section Fitted attributes:
#' `coefs_` and `intercepts_` (one per layer), `loss_`, `n_iter_`,
#' `n_layers_`, `n_outputs_`, `out_activation_` (`"identity"`, `"exp"`,
#' `"logistic"` or `"softmax"`), `t_` (rows seen by the stochastic solvers),
#' `n_features_in_`, `feature_names_in_` and, for the classifier, `classes_`.
#' The stochastic solvers also give `loss_curve_` (the training loss of each
#' epoch), `best_loss_` (`NULL` with early stopping) and, with early stopping,
#' `validation_scores_` and `best_validation_score_`.
#'
#' @format NULL
#' @usage NULL
#' @name mlp
#' @examples
#' x <- scale(iris[1:4])
#' net <- MLPClassifier$new(hidden_layer_sizes = 10, solver = "lbfgs",
#'                          random_state = 1)
#' net$fit(x, iris$Species)$score(x, iris$Species)
#'
#' # one epoch at a time
#' online <- MLPClassifier$new(hidden_layer_sizes = 5, random_state = 0)
#' for (epoch in 1:3) {
#'   online$partial_fit(x, iris$Species, classes = levels(iris$Species))
#' }
#' online$t_
NULL

# Random numbers ---------------------------------------------------------------

# A whole-number seed gives numpy.random.RandomState(seed): uniform() as
# random_sample() and shuffle() as RandomState.shuffle(), which also gives
# permutation() and choice(replace = False). Without a seed R's generator is
# used.
mlp_rng <- function(seed) {
  if (is.null(seed)) {
    return(list(uniform = function(n) stats::runif(n),
                shuffle = function(x) x[sample.int(length(x))]))
  }
  state <- numpy_state(seed)
  buffer <- numeric()
  used <- 0
  refill <- function(n) {
    old <- get_seed()
    on.exit(restore_seed(old))
    assign(".Random.seed", state, envir = globalenv())
    buffer <<- floor(stats::runif(n) * 2^32)
    state <<- get_seed()
    used <<- 0
  }
  draw <- function(k) {
    out <- numeric(k)
    got <- 0
    while (got < k) {
      if (used == length(buffer)) refill(max(1024, k - got))
      take <- min(k - got, length(buffer) - used)
      out[got + seq_len(take)] <- buffer[used + seq_len(take)]
      got <- got + take
      used <<- used + take
    }
    out
  }
  uniform <- function(n) {
    u <- draw(2 * n)
    a <- u[c(TRUE, FALSE)] %/% 32
    b <- u[c(FALSE, TRUE)] %/% 64
    (a * 67108864 + b) / 9007199254740992
  }
  shuffle <- function(x) {
    n <- length(x)
    for (i in rev(seq_len(max(n - 1, 0)))) {
      size <- 2^(floor(log2(i)) + 1)
      repeat {                       # masked rejection sampling on 0..i
        if (used == length(buffer)) refill(max(1024, n))
        used <<- used + 1
        j <- buffer[used] %% size
        if (j <= i) break
      }
      swap <- x[i + 1]
      x[i + 1] <- x[j + 1]
      x[j + 1] <- swap
    }
    x
  }
  list(uniform = uniform, shuffle = shuffle)
}

# Glorot-uniform weights in scikit-learn's order: each layer's matrix row by
# row, then its intercepts
mlp_init <- function(units, activation, rng) {
  factor <- if (activation == "logistic") 2 else 6
  L <- length(units) - 1
  W <- b <- vector("list", L)
  for (l in seq_len(L)) {
    bound <- sqrt(factor / (units[l] + units[l + 1]))
    W[[l]] <- matrix(-bound + 2 * bound * rng$uniform(units[l] * units[l + 1]),
                     units[l], units[l + 1], byrow = TRUE)
    b[[l]] <- -bound + 2 * bound * rng$uniform(units[l + 1])
  }
  list(W = W, b = b)
}

# sklearn.utils.extmath._approximate_mode
mlp_approximate_mode <- function(counts, draws, rng) {
  continuous <- counts / sum(counts) * draws
  floored <- floor(continuous)
  need <- as.integer(draws - sum(floored))
  if (need > 0) {
    remainder <- continuous - floored
    for (value in sort(unique(remainder), decreasing = TRUE)) {
      inds <- which(remainder == value)
      add <- min(length(inds), need)
      inds <- inds[rng$shuffle(seq_along(inds))[seq_len(add)]]
      floored[inds] <- floored[inds] + 1
      need <- need - add
      if (need == 0) break
    }
  }
  floored
}

# Rows of train_test_split(test_size = fraction, stratify = strata), 1-based
mlp_split <- function(n, fraction, rng, strata = NULL) {
  n_test <- ceiling(fraction * n)
  n_train <- n - n_test
  if (!(fraction > 0) || n_train == 0) {
    stop("validation_fraction leaves no rows for training or validation",
         call. = FALSE)
  }
  if (is.null(strata)) {
    perm <- rng$shuffle(seq_len(n))
    return(list(train = perm[n_test + seq_len(n_train)],
                test = perm[seq_len(n_test)]))
  }
  groups <- sort(unique(strata))
  counts <- vapply(groups, function(g) sum(strata == g), 0)
  if (min(counts) < 2) {
    stop("The least populated class has only 1 member, too few for a ",
         "stratified validation split", call. = FALSE)
  }
  if (n_train < length(groups) || n_test < length(groups)) {
    stop("The training and validation sets need at least one row per class",
         call. = FALSE)
  }
  n_i <- mlp_approximate_mode(counts, n_train, rng)
  t_i <- mlp_approximate_mode(counts - n_i, n_test, rng)
  train <- test <- integer()
  for (k in seq_along(groups)) {
    rows <- which(strata == groups[k])
    rows <- rows[rng$shuffle(seq_along(rows))]
    train <- c(train, rows[seq_len(n_i[k])])
    test <- c(test, rows[n_i[k] + seq_len(t_i[k])])
  }
  list(train = rng$shuffle(train), test = rng$shuffle(test))
}

# The network ----------------------------------------------------------------

mlp_hidden <- list(
  identity = function(z) z,
  relu = function(z) pmax(z, 0),
  tanh = tanh,
  logistic = stats::plogis
)

mlp_derivative <- function(activation, a, delta) {
  switch(activation,
         identity = delta,
         relu = {
           delta[a == 0] <- 0
           delta
         },
         tanh = delta * (1 - a^2),
         logistic = delta * a * (1 - a))
}

mlp_out <- function(z, out) {
  switch(out, identity = z, exp = exp(z), logistic = stats::plogis(z),
         softmax = softmax(z))
}

mlp_forward <- function(W, b, X, activation, out) {
  a <- list(X)
  L <- length(W)
  for (l in seq_len(L)) {
    z <- a[[l]] %*% W[[l]] + rep(b[[l]], each = nrow(a[[l]]))
    a[[l + 1]] <- if (l < L) mlp_hidden[[activation]](z) else mlp_out(z, out)
  }
  a
}

mlp_predict_raw <- function(W, b, X, activation, out) {
  a <- mlp_forward(W, b, X, activation, out)
  a[[length(a)]]
}

mlp_xlogy <- function(x, y) ifelse(x == 0, 0, x * log(y))

# The losses of sklearn.neural_network._base plus alpha / (2 n) * sum(W^2),
# and the gradient scikit-learn uses
mlp_loss_grad <- function(W, b, X, Y, alpha, activation, out) {
  n <- nrow(X)
  L <- length(W)
  a <- mlp_forward(W, b, X, activation, out)
  p <- a[[L + 1]]
  clip <- function(p) pmin(pmax(p, .Machine$double.eps),
                           1 - .Machine$double.eps)
  loss <- switch(out,
    identity = 0.5 * mean(colMeans((Y - p)^2)),
    exp = sum(colMeans(mlp_xlogy(Y, Y / p) - Y + p)),
    logistic = -sum(colMeans(mlp_xlogy(Y, clip(p)) +
                               mlp_xlogy(1 - Y, 1 - clip(p)))),
    softmax = -sum(colMeans(mlp_xlogy(Y, clip(p)))))
  loss <- loss + 0.5 * alpha * sum(vapply(W, function(w) sum(w^2), 0)) / n
  delta <- p - Y
  gW <- gb <- vector("list", L)
  for (l in L:1) {
    gW[[l]] <- (crossprod(a[[l]], delta) + alpha * W[[l]]) / n
    gb[[l]] <- colSums(delta) / n
    if (l > 1) {
      delta <- mlp_derivative(activation, a[[l]], tcrossprod(delta, W[[l]]))
    }
  }
  list(loss = loss, gW = gW, gb = gb)
}

# Accuracy (target holds class indices) or mean R^2 on held-out rows
mlp_score <- function(W, b, X, target, activation, out, classify) {
  p <- mlp_predict_raw(W, b, X, activation, out)
  if (any(!is.finite(p))) return(NaN)
  if (classify) {
    guess <- if (ncol(p) == 1) (p[, 1] > 0.5) + 1L else
      max.col(p, ties.method = "first")
    return(mean(guess == target))
  }
  mean(vapply(seq_len(ncol(target)), function(j) {
    resid <- sum((target[, j] - p[, j])^2)
    total <- sum((target[, j] - mean(target[, j]))^2)
    if (total == 0) as.numeric(resid == 0) else 1 - resid / total
  }, 0))
}

# Stochastic optimisers (sklearn.neural_network._stochastic_optimizers). As
# there, the settings are fixed when the optimiser is made.
mlp_optimizer <- function(params, theta) {
  zero <- lapply(theta, function(p) p * 0)
  opt <- list(solver = params$solver,
              learning_rate_init = params$learning_rate_init,
              learning_rate = params$learning_rate_init)
  if (params$solver == "sgd") {
    c(opt, list(lr_schedule = params$learning_rate,
                momentum = params$momentum,
                nesterov = params$nesterovs_momentum,
                power_t = params$power_t, velocities = zero))
  } else {
    c(opt, list(beta_1 = params$beta_1, beta_2 = params$beta_2,
                epsilon = params$epsilon, t = 0, ms = zero, vs = zero))
  }
}

# One update: returns list(opt, theta)
mlp_step <- function(opt, theta, grads) {
  lr <- opt$learning_rate
  if (opt$solver == "sgd") {
    mu <- opt$momentum
    updates <- Map(function(v, g) mu * v - lr * g, opt$velocities, grads)
    opt$velocities <- updates
    if (opt$nesterov) {
      updates <- Map(function(v, g) mu * v - lr * g, opt$velocities, grads)
    }
  } else {
    b1 <- opt$beta_1
    b2 <- opt$beta_2
    opt$t <- opt$t + 1
    opt$ms <- Map(function(m, g) b1 * m + (1 - b1) * g, opt$ms, grads)
    opt$vs <- Map(function(v, g) b2 * v + (1 - b2) * g^2, opt$vs, grads)
    opt$learning_rate <- opt$learning_rate_init * sqrt(1 - b2^opt$t) /
      (1 - b1^opt$t)
    lr <- opt$learning_rate
    updates <- Map(function(m, v) -lr * m / (sqrt(v) + opt$epsilon),
                   opt$ms, opt$vs)
  }
  list(opt = opt, theta = Map(`+`, theta, updates))
}

# L-BFGS (SciPy's L-BFGS-B without bounds) -------------------------------------

# MINPACK-2's dcstep: a safeguarded step for the More-Thuente line search
mlp_dcstep <- function(stx, fx, dx, sty, fy, dy, stp, fp, dp, brackt,
                       stpmin, stpmax) {
  sgnd <- dp * (dx / abs(dx))
  if (fp > fx) {
    theta <- 3 * (fx - fp) / (stp - stx) + dx + dp
    s <- max(abs(theta), abs(dx), abs(dp))
    gamma <- s * sqrt((theta / s)^2 - (dx / s) * (dp / s))
    if (stp < stx) gamma <- -gamma
    p <- (gamma - dx) + theta
    q <- ((gamma - dx) + gamma) + dp
    r <- p / q
    stpc <- stx + r * (stp - stx)
    stpq <- stx + ((dx / ((fx - fp) / (stp - stx) + dx)) / 2) * (stp - stx)
    stpf <- if (abs(stpc - stx) < abs(stpq - stx)) stpc else
      stpc + (stpq - stpc) / 2
    brackt <- TRUE
  } else if (sgnd < 0) {
    theta <- 3 * (fx - fp) / (stp - stx) + dx + dp
    s <- max(abs(theta), abs(dx), abs(dp))
    gamma <- s * sqrt((theta / s)^2 - (dx / s) * (dp / s))
    if (stp > stx) gamma <- -gamma
    p <- (gamma - dp) + theta
    q <- ((gamma - dp) + gamma) + dx
    r <- p / q
    stpc <- stp + r * (stx - stp)
    stpq <- stp + (dp / (dp - dx)) * (stx - stp)
    stpf <- if (abs(stpc - stp) > abs(stpq - stp)) stpc else stpq
    brackt <- TRUE
  } else if (abs(dp) < abs(dx)) {
    theta <- 3 * (fx - fp) / (stp - stx) + dx + dp
    s <- max(abs(theta), abs(dx), abs(dp))
    gamma <- s * sqrt(max(0, (theta / s)^2 - (dx / s) * (dp / s)))
    if (stp > stx) gamma <- -gamma
    p <- (gamma - dp) + theta
    q <- (gamma + (dx - dp)) + gamma
    r <- p / q
    stpc <- if (r < 0 && gamma != 0) stp + r * (stx - stp) else
      if (stp > stx) stpmax else stpmin
    stpq <- stp + (dp / (dp - dx)) * (stx - stp)
    if (brackt) {
      stpf <- if (abs(stpc - stp) < abs(stpq - stp)) stpc else stpq
      stpf <- if (stp > stx) min(stp + 0.66 * (sty - stp), stpf) else
        max(stp + 0.66 * (sty - stp), stpf)
    } else {
      stpf <- if (abs(stpc - stp) > abs(stpq - stp)) stpc else stpq
      stpf <- max(stpmin, min(stpmax, stpf))
    }
  } else if (brackt) {
    theta <- 3 * (fp - fy) / (sty - stp) + dy + dp
    s <- max(abs(theta), abs(dy), abs(dp))
    gamma <- s * sqrt((theta / s)^2 - (dy / s) * (dp / s))
    if (stp > sty) gamma <- -gamma
    p <- (gamma - dp) + theta
    q <- ((gamma - dp) + gamma) + dy
    r <- p / q
    stpf <- stp + r * (sty - stp)
  } else {
    stpf <- if (stp > stx) stpmax else stpmin
  }
  if (fp > fx) {
    sty <- stp
    fy <- fp
    dy <- dp
  } else {
    if (sgnd < 0) {
      sty <- stx
      fy <- fx
      dy <- dx
    }
    stx <- stp
    fx <- fp
    dx <- dp
  }
  list(stx = stx, fx = fx, dx = dx, sty = sty, fy = fy, dy = dy, stp = stpf,
       brackt = brackt)
}

# MINPACK-2's dcsrch with L-BFGS-B's constants. Pass s = NULL to start.
# Returns list(task = "FG" (evaluate at stp) or "DONE", stp, s).
mlp_dcsrch <- function(f, g, stp, s, stpmax, ftol = 1e-3, gtol = 0.9,
                       xtol = 0.1) {
  stpmin <- 0
  if (is.null(s)) {
    s <- list(brackt = FALSE, stage = 1, finit = f, ginit = g,
              gtest = ftol * g, width = stpmax - stpmin,
              width1 = (stpmax - stpmin) / 0.5, stx = 0, fx = f, gx = g,
              sty = 0, fy = f, gy = g, stmin = 0, stmax = stp + 4 * stp)
    return(list(task = "FG", stp = stp, s = s))
  }
  ftest <- s$finit + stp * s$gtest
  if (s$stage == 1 && f <= ftest && g >= 0) s$stage <- 2
  done <- (s$brackt && (stp <= s$stmin || stp >= s$stmax)) ||
    (s$brackt && s$stmax - s$stmin <= xtol * s$stmax) ||
    (stp == stpmax && f <= ftest && g <= s$gtest) ||
    (stp == stpmin && (f > ftest || g >= s$gtest)) ||
    (f <= ftest && abs(g) <= gtol * (-s$ginit))
  if (done) return(list(task = "DONE", stp = stp, s = s))
  if (s$stage == 1 && f <= s$fx && f > ftest) {
    st <- mlp_dcstep(s$stx, s$fx - s$stx * s$gtest, s$gx - s$gtest,
                     s$sty, s$fy - s$sty * s$gtest, s$gy - s$gtest,
                     stp, f - stp * s$gtest, g - s$gtest, s$brackt,
                     s$stmin, s$stmax)
    st$fx <- st$fx + st$stx * s$gtest
    st$fy <- st$fy + st$sty * s$gtest
    st$dx <- st$dx + s$gtest
    st$dy <- st$dy + s$gtest
  } else {
    st <- mlp_dcstep(s$stx, s$fx, s$gx, s$sty, s$fy, s$gy, stp, f, g,
                     s$brackt, s$stmin, s$stmax)
  }
  s$stx <- st$stx
  s$fx <- st$fx
  s$gx <- st$dx
  s$sty <- st$sty
  s$fy <- st$fy
  s$gy <- st$dy
  s$brackt <- st$brackt
  stp <- st$stp
  if (s$brackt) {
    if (abs(s$sty - s$stx) >= 0.66 * s$width1) {
      stp <- s$stx + 0.5 * (s$sty - s$stx)
    }
    s$width1 <- s$width
    s$width <- abs(s$sty - s$stx)
    s$stmin <- min(s$stx, s$sty)
    s$stmax <- max(s$stx, s$sty)
  } else {
    s$stmin <- stp + 1.1 * (stp - s$stx)
    s$stmax <- stp + 4 * (stp - s$stx)
  }
  stp <- min(max(stp, stpmin), stpmax)
  if ((s$brackt && (stp <= s$stmin || stp >= s$stmax)) ||
      (s$brackt && s$stmax - s$stmin <= xtol * s$stmax)) {
    stp <- s$stx
  }
  list(task = "FG", stp = stp, s = s)
}

# Minimise fg(x)$f, where fg returns list(f, g). Returns x, f, nit, nfev and
# status: 0 converged, 1 iteration or evaluation limit, 2 line search failed.
mlp_lbfgs <- function(fg, x, maxiter, maxfun, pgtol, m = 10,
                      ftol = 2.220446049250313e-09, maxls = 20) {
  eps <- .Machine$double.eps
  r <- fg(x)
  f <- r$f
  g <- r$g
  nfev <- 1
  nit <- 0
  S <- Y <- list()
  rho <- numeric()
  theta <- 1
  first <- TRUE
  if (max(abs(g)) <= pgtol) {
    return(list(x = x, f = f, nit = 0, nfev = nfev, status = 0))
  }
  repeat {
    if (!length(S)) {
      # generalised Cauchy point without bounds
      f1 <- -sum(g * g)
      dtm <- max(-f1 / (-theta * f1), 0)
      z <- x + dtm * (-g)
    } else {
      # two-loop recursion with H0 = I / theta
      q <- -g
      k <- length(S)
      alpha <- numeric(k)
      for (i in k:1) {
        alpha[i] <- rho[i] * sum(S[[i]] * q)
        q <- q - alpha[i] * Y[[i]]
      }
      q <- q / theta
      for (i in seq_len(k)) {
        beta <- rho[i] * sum(Y[[i]] * q)
        q <- q + (alpha[i] - beta) * S[[i]]
      }
      z <- x + q
    }
    d <- z - x
    stp <- if (first) min(1 / sqrt(sum(d * d)), 1e10) else 1
    x_old <- x
    g_old <- g
    f_old <- f
    gd <- sum(g * d)
    gd_old <- gd
    failed <- gd >= 0
    if (!failed) {
      ls <- mlp_dcsrch(f, gd, stp, NULL, 1e10)
      evaluations <- 0
      while (ls$task == "FG") {
        evaluations <- evaluations + 1
        if (evaluations > maxls) {
          failed <- TRUE
          break
        }
        stp <- ls$stp
        x <- if (stp == 1) z else stp * d + x_old
        r <- fg(x)
        f <- r$f
        g <- r$g
        nfev <- nfev + 1
        gd <- sum(g * d)
        ls <- mlp_dcsrch(f, gd, stp, ls$s, 1e10)
      }
      stp <- ls$stp
    }
    if (failed) {
      x <- x_old
      g <- g_old
      f <- f_old
      if (!length(S)) {
        return(list(x = x, f = f, nit = nit, nfev = nfev, status = 2))
      }
      S <- Y <- list()
      rho <- numeric()
      theta <- 1
      next
    }
    first <- FALSE
    nit <- nit + 1
    if (nit >= maxiter || nfev > maxfun) {
      return(list(x = x, f = f, nit = nit, nfev = nfev, status = 1))
    }
    if (max(abs(g)) <= pgtol ||
        (f_old - f) <= ftol * max(abs(f_old), abs(f), 1)) {
      return(list(x = x, f = f, nit = nit, nfev = nfev, status = 0))
    }
    yv <- g - g_old
    if (stp == 1) {
      dr <- gd - gd_old
      ddum <- -gd_old
      sv <- d
    } else {
      dr <- (gd - gd_old) * stp
      ddum <- -gd_old * stp
      sv <- stp * d
    }
    if (dr > eps * ddum) {          # otherwise the update is skipped
      if (length(S) == m) {
        S <- S[-1]
        Y <- Y[-1]
        rho <- rho[-1]
      }
      S[[length(S) + 1]] <- sv
      Y[[length(Y) + 1]] <- yv
      rho <- c(rho, 1 / dr)
      theta <- sum(yv * yv) / dr
    }
  }
}

# Training -------------------------------------------------------------------

mlp_params <- function(loss = NULL, hidden_layer_sizes, activation, solver,
                       alpha, batch_size, learning_rate, learning_rate_init,
                       power_t, max_iter, shuffle, random_state, tol, verbose,
                       warm_start, momentum, nesterovs_momentum,
                       early_stopping, validation_fraction, beta_1, beta_2,
                       epsilon, n_iter_no_change, max_fun) {
  c(if (!is.null(loss)) list(loss = loss),
    list(hidden_layer_sizes = hidden_layer_sizes, activation = activation,
         solver = solver, alpha = alpha, batch_size = batch_size,
         learning_rate = learning_rate,
         learning_rate_init = learning_rate_init, power_t = power_t,
         max_iter = max_iter, shuffle = shuffle, random_state = random_state,
         tol = tol, verbose = verbose, warm_start = warm_start,
         momentum = momentum, nesterovs_momentum = nesterovs_momentum,
         early_stopping = early_stopping,
         validation_fraction = validation_fraction, beta_1 = beta_1,
         beta_2 = beta_2, epsilon = epsilon,
         n_iter_no_change = n_iter_no_change, max_fun = max_fun))
}

mlp_check_params <- function(p, classify) {
  bad <- function(...) stop(..., call. = FALSE)
  one_of <- function(x, options) {
    is.character(x) && length(x) == 1 && x %in% options
  }
  number <- function(x) is.numeric(x) && length(x) == 1 && !is.na(x)
  h <- p$hidden_layer_sizes
  if (!is.numeric(h) || any(!is.finite(h)) || any(h < 1) ||
      any(h != floor(h))) {
    bad("hidden_layer_sizes must be whole numbers of at least 1")
  }
  if (!one_of(p$activation, c("identity", "logistic", "tanh", "relu"))) {
    bad("activation must be \"relu\", \"tanh\", \"logistic\" or \"identity\"")
  }
  if (!one_of(p$solver, c("lbfgs", "sgd", "adam"))) {
    bad("solver must be \"adam\", \"sgd\" or \"lbfgs\"")
  }
  if (!classify && !one_of(p$loss, c("squared_error", "poisson"))) {
    bad("loss must be \"squared_error\" or \"poisson\"")
  }
  if (!number(p$alpha) || p$alpha < 0) bad("alpha must be at least 0")
  if (!identical(p$batch_size, "auto") && !is_count(p$batch_size)) {
    bad("batch_size must be \"auto\" or a whole number of at least 1")
  }
  if (!one_of(p$learning_rate, c("constant", "invscaling", "adaptive"))) {
    bad("learning_rate must be \"constant\", \"invscaling\" or \"adaptive\"")
  }
  if (!number(p$learning_rate_init) || p$learning_rate_init <= 0) {
    bad("learning_rate_init must be above 0")
  }
  if (!number(p$power_t) || p$power_t < 0) bad("power_t must be at least 0")
  if (!is_count(p$max_iter)) {
    bad("max_iter must be a whole number of at least 1")
  }
  if (!is_flag(p$shuffle)) bad("shuffle must be TRUE or FALSE")
  if (!number(p$tol) || p$tol < 0) bad("tol must be at least 0")
  if (!(is_flag(p$verbose) || number(p$verbose))) {
    bad("verbose must be TRUE, FALSE or a number")
  }
  if (!is_flag(p$warm_start)) bad("warm_start must be TRUE or FALSE")
  if (!number(p$momentum) || p$momentum < 0 || p$momentum > 1) {
    bad("momentum must be between 0 and 1")
  }
  if (!is_flag(p$nesterovs_momentum)) {
    bad("nesterovs_momentum must be TRUE or FALSE")
  }
  if (!is_flag(p$early_stopping)) bad("early_stopping must be TRUE or FALSE")
  if (!number(p$validation_fraction) || p$validation_fraction < 0 ||
      p$validation_fraction >= 1) {
    bad("validation_fraction must be at least 0 and below 1")
  }
  for (b in c("beta_1", "beta_2")) {
    if (!number(p[[b]]) || p[[b]] < 0 || p[[b]] >= 1) {
      bad(b, " must be at least 0 and below 1")
    }
  }
  if (!number(p$epsilon) || p$epsilon <= 0) bad("epsilon must be above 0")
  if (!(is_count(p$n_iter_no_change) || identical(p$n_iter_no_change, Inf))) {
    bad("n_iter_no_change must be a whole number of at least 1, or Inf")
  }
  if (!is_count(p$max_fun)) {
    bad("max_fun must be a whole number of at least 1")
  }
  if (!is.null(p$random_state)) numpy_state(p$random_state)
  invisible(p)
}

# What training continues from (warm_start, partial_fit, or weights assigned
# by the user); NULL when the estimator holds no weights
mlp_previous <- function(obj) {
  if (is.null(obj) || is.null(obj$coefs_)) return(NULL)
  keep <- c("coefs_", "intercepts_", "n_iter_", "t_", "loss_curve_",
            "best_loss_", "validation_scores_", "best_validation_score_",
            "n_features_in_", "feature_names_in_", "classes_", ".mlp_state")
  mget(keep, envir = obj, ifnotfound = list(NULL))
}

# One fit (incremental = FALSE) or partial_fit. Y is the 0/1 class indicator
# matrix (one column for two classes) or the numeric targets; `target` holds
# the class index of each row for scoring.
mlp_train <- function(X, Y, target, params, classify, prev, incremental) {
  mlp_check_params(params, classify)
  stochastic <- params$solver %in% c("sgd", "adam")
  units <- c(ncol(X), params$hidden_layer_sizes, ncol(Y))
  out <- if (!classify) {
    if (params$loss == "poisson") "exp" else "identity"
  } else if (ncol(Y) == 1) "logistic" else "softmax"
  if (out == "exp" && any(Y < 0)) {
    stop("The Poisson loss needs non-negative targets", call. = FALSE)
  }
  rng <- mlp_rng(params$random_state)
  fit <- list(n_outputs_ = ncol(Y), n_layers_ = length(units),
              out_activation_ = out)
  if (is.null(prev) || (!params$warm_start && !incremental)) {
    w <- mlp_init(units, params$activation, rng)
    fit$n_iter_ <- 0
    fit$t_ <- 0
    state <- list(no_improvement = 0, optimizer = NULL, best = w,
                  alias = FALSE)
    if (stochastic) {
      fit$loss_curve_ <- numeric()
      if (params$early_stopping) {
        fit$validation_scores_ <- numeric()
        fit$best_validation_score_ <- -Inf
      } else {
        fit$best_loss_ <- Inf
      }
    }
  } else {
    w <- mlp_start(prev, units)
    for (k in c("n_iter_", "t_", "loss_curve_", "best_loss_",
                "validation_scores_", "best_validation_score_")) {
      fit[k] <- list(prev[[k]])
    }
    if (is.null(fit$n_iter_)) fit$n_iter_ <- 0
    if (is.null(fit$t_)) fit$t_ <- 0
    state <- prev$.mlp_state
    if (is.null(state)) {
      state <- list(no_improvement = 0, optimizer = NULL, best = w,
                    alias = FALSE)
    }
    if (stochastic) {
      if (is.null(fit$loss_curve_)) fit$loss_curve_ <- numeric()
      if (!params$early_stopping && is.null(fit$best_loss_)) {
        fit$best_loss_ <- Inf
      }
      if (params$early_stopping && is.null(fit$best_validation_score_)) {
        fit$validation_scores_ <- c(fit$validation_scores_, numeric())
        fit$best_validation_score_ <- -Inf
      }
    }
  }
  trained <- if (stochastic) {
    mlp_stochastic(X, Y, target, w, params, classify, out, rng, fit, state,
                   incremental)
  } else {
    mlp_fit_lbfgs(X, Y, w, params, out, fit, state)
  }
  finite <- vapply(c(trained$coefs_, trained$intercepts_),
                   function(v) all(is.finite(v)), TRUE)
  if (!all(finite)) {
    stop("Solver produced non-finite parameter weights. The input data may ",
         "contain large values and need to be preprocessed.", call. = FALSE)
  }
  trained
}

# Check and tidy weights to continue from
mlp_start <- function(prev, units) {
  W <- prev$coefs_
  b <- prev$intercepts_
  L <- length(units) - 1
  fits <- is.list(W) && is.list(b) && length(W) == L && length(b) == L &&
    all(vapply(seq_len(L), function(l) {
      is.numeric(W[[l]]) &&
        identical(dim(W[[l]]), as.integer(units[l + 0:1])) &&
        is.numeric(b[[l]]) && length(b[[l]]) == units[l + 1]
    }, TRUE))
  if (!fits) {
    stop("coefs_ and intercepts_ do not fit this network and data; ",
         "refit with warm_start = FALSE", call. = FALSE)
  }
  list(W = lapply(W, function(w) matrix(as.numeric(w), nrow(w))),
       b = lapply(b, as.numeric))
}

mlp_fit_lbfgs <- function(X, Y, w, params, out, fit, state) {
  shapes <- lapply(w$W, dim)
  # scikit-learn's packing: each matrix row by row, then the intercepts
  pack <- function(W, b) {
    c(unlist(lapply(W, function(m) as.vector(t(m)))), unlist(b))
  }
  unpack <- function(theta) {
    pos <- 0
    W <- lapply(shapes, function(s) {
      m <- matrix(theta[pos + seq_len(prod(s))], s[1], s[2], byrow = TRUE)
      pos <<- pos + prod(s)
      m
    })
    b <- lapply(shapes, function(s) {
      v <- theta[pos + seq_len(s[2])]
      pos <<- pos + s[2]
      v
    })
    list(W = W, b = b)
  }
  fg <- function(theta) {
    u <- unpack(theta)
    r <- mlp_loss_grad(u$W, u$b, X, Y, params$alpha, params$activation, out)
    list(f = r$loss, g = pack(r$gW, r$gb))
  }
  res <- mlp_lbfgs(fg, pack(w$W, w$b), params$max_iter, params$max_fun,
                   params$tol)
  u <- unpack(res$x)
  if (res$status != 0) {
    warning("lbfgs failed to converge after ", res$nit, " iteration(s) (",
            if (res$status == 1) "the iteration or evaluation limit was reached"
            else "the line search failed",
            "); increase max_iter or max_fun, or scale the data",
            call. = FALSE)
  }
  if (state$alias) state$best <- u
  fit$coefs_ <- u$W
  fit$intercepts_ <- u$b
  fit$loss_ <- res$f
  fit$n_iter_ <- min(res$nit, params$max_iter)
  fit$.mlp_state <- state
  fit
}

mlp_stochastic <- function(X, Y, target, w, params, classify, out, rng, fit,
                           state, incremental) {
  L <- length(w$W)
  if (!incremental || is.null(state$optimizer)) {
    state$optimizer <- mlp_optimizer(params, c(w$W, w$b))
  }
  opt <- state$optimizer
  early <- params$early_stopping
  if (early && incremental) {
    stop("partial_fit does not support early_stopping = TRUE", call. = FALSE)
  }
  if (early) {
    strata <- if (classify && ncol(Y) == 1) Y[, 1] else NULL
    rows <- mlp_split(nrow(X), params$validation_fraction, rng, strata)
    if (length(rows$test) < 2) {
      stop("The validation set is too small. Increase validation_fraction ",
           "or the size of your dataset.", call. = FALSE)
    }
    X_val <- X[rows$test, , drop = FALSE]
    val_target <- if (classify) target[rows$test] else
      Y[rows$test, , drop = FALSE]
    X <- X[rows$train, , drop = FALSE]
    Y <- Y[rows$train, , drop = FALSE]
  }
  n <- nrow(X)
  if (identical(params$batch_size, "auto")) {
    batch <- min(200, n)
  } else {
    if (params$batch_size > n) {
      warning("Got `batch_size` less than 1 or larger than sample size. ",
              "It is going to be clipped", call. = FALSE)
    }
    batch <- min(params$batch_size, n)
  }
  starts <- seq(1, n, by = batch)
  idx <- seq_len(n)
  theta <- c(w$W, w$b)
  live <- function() list(W = theta[seq_len(L)], b = theta[L + seq_len(L)])
  verbose <- isTRUE(params$verbose) ||
    (is.numeric(params$verbose) && params$verbose >= 1)
  fit$n_iter_ <- 0
  for (it in seq_len(params$max_iter)) {
    if (params$shuffle) idx <- rng$shuffle(idx)
    total <- 0
    for (s in starts) {
      rows <- idx[s:min(s + batch - 1, n)]
      r <- mlp_loss_grad(theta[seq_len(L)], theta[L + seq_len(L)],
                         X[rows, , drop = FALSE], Y[rows, , drop = FALSE],
                         params$alpha, params$activation, out)
      total <- total + r$loss * length(rows)
      step <- mlp_step(opt, theta, c(r$gW, r$gb))
      opt <- step$opt
      theta <- step$theta
    }
    # after early stopping scikit-learn's record of the best weights shares
    # memory with the weights, so it moves with them until a new best
    if (state$alias) state$best <- live()
    fit$n_iter_ <- fit$n_iter_ + 1
    fit$loss_ <- total / n
    fit$t_ <- fit$t_ + n
    fit$loss_curve_ <- c(fit$loss_curve_, fit$loss_)
    if (verbose) {
      cat(sprintf("Iteration %d, loss = %.8f\n", fit$n_iter_, fit$loss_))
    }
    if (early) {
      current <- live()
      score <- mlp_score(current$W, current$b, X_val, val_target,
                         params$activation, out, classify)
      fit$validation_scores_ <- c(fit$validation_scores_, score)
      if (verbose) cat(sprintf("Validation score: %f\n", score))
      if (isTRUE(score < fit$best_validation_score_ + params$tol)) {
        state$no_improvement <- state$no_improvement + 1
      } else {
        state$no_improvement <- 0
      }
      if (isTRUE(score > fit$best_validation_score_)) {
        fit$best_validation_score_ <- score
        state$best <- current
        state$alias <- FALSE
      }
    } else {
      if (isTRUE(fit$loss_ > fit$best_loss_ - params$tol)) {
        state$no_improvement <- state$no_improvement + 1
      } else {
        state$no_improvement <- 0
      }
      if (isTRUE(fit$loss_ < fit$best_loss_)) fit$best_loss_ <- fit$loss_
    }
    adaptive <- opt$solver == "sgd" && opt$lr_schedule == "adaptive"
    if (opt$solver == "sgd" && opt$lr_schedule == "invscaling") {
      opt$learning_rate <- opt$learning_rate_init / (fit$t_ + 1)^opt$power_t
    }
    if (state$no_improvement > params$n_iter_no_change) {
      msg <- sprintf(paste("%s did not improve more than tol=%f for %s",
                           "consecutive epochs."),
                     if (early) "Validation score" else "Training loss",
                     params$tol, format(params$n_iter_no_change))
      if (adaptive && opt$learning_rate > 1e-6) {
        opt$learning_rate <- opt$learning_rate / 5
        if (verbose) {
          cat(msg, sprintf(" Setting learning rate to %f\n",
                           opt$learning_rate), sep = "")
        }
        state$no_improvement <- 0
      } else {
        if (verbose) {
          cat(msg, if (adaptive) " Learning rate too small.", " Stopping.\n",
              sep = "")
        }
        break
      }
    }
    if (incremental) break
    if (fit$n_iter_ == params$max_iter) {
      warning("Stochastic Optimizer: Maximum iterations (", params$max_iter,
              ") reached and the optimization hasn't converged yet.",
              call. = FALSE)
    }
  }
  final <- live()
  if (early) {
    final <- state$best
    state$alias <- TRUE
  }
  state$optimizer <- opt
  fit$coefs_ <- final$W
  fit$intercepts_ <- final$b
  fit$.mlp_state <- state
  fit
}

# Estimators -----------------------------------------------------------------

# The estimator whose fit() is running, so that the shared fit function can
# continue from its weights
mlp_current <- new.env(parent = emptyenv())

mlp_class_matrix <- function(y, classes) {
  y <- as.character(y)
  classes <- as.character(classes)
  if (length(classes) == 2) return(matrix((y == classes[2]) * 1, ncol = 1))
  matrix(vapply(classes, function(k) (y == k) * 1, numeric(length(y))),
         length(y))
}

mlp_estimator <- function(name, kind, params) {
  classify <- kind == "classifier"
  fit <- function(X, y, params) {
    prev <- mlp_previous(mlp_current$obj)
    continuing <- !is.null(prev) && params$warm_start
    if (continuing && !is.null(prev$n_features_in_) &&
        (ncol(X) != prev$n_features_in_ ||
         !identical(colnames(X), prev$feature_names_in_))) {
      stop("Feature count, names or order changed", call. = FALSE)
    }
    if (classify) {
      classes <- levels(y)
      if (continuing && !is.null(prev$classes_) &&
          !setequal(as.character(prev$classes_), classes)) {
        stop("warm_start can only be used where `y` has the same classes as ",
             "in the previous call to fit", call. = FALSE)
      }
      mlp_train(X, mlp_class_matrix(y, classes), as.integer(y), params,
                TRUE, prev, incremental = FALSE)
    } else {
      mlp_train(X, as.matrix(y), NULL, params, FALSE, prev,
                incremental = FALSE)
    }
  }
  output <- function(self, X) {
    mlp_predict_raw(self$coefs_, self$intercepts_, X, self$params$activation,
                    self$out_activation_)
  }
  new_estimator(
    name, kind, params, fit = fit,
    predict_proba = if (classify) function(self, X) {
      p <- output(self, X)
      if (ncol(p) == 1) cbind(1 - p[, 1], p[, 1]) else p
    },
    predict = if (!classify) function(self, X) {
      p <- output(self, X)
      if (ncol(p) == 1) p[, 1] else p
    },
    targets = if (classify) "single" else "multi",
    extra = function(obj, check) {
      base_fit <- obj$fit
      obj$fit <- function(X, y = NULL) {
        old <- mlp_current$obj
        on.exit(mlp_current$obj <- old)
        mlp_current$obj <- obj
        base_fit(X, y)
      }
      partial <- function(X, y, classes = NULL) {
        mlp_partial_fit(obj, check, X, y, classes, classify)
      }
      obj$partial_fit <- if (classify) partial else
        function(X, y) partial(X, y)
    }
  )
}

mlp_partial_fit <- function(obj, check, X, y, classes, classify) {
  params <- obj$params
  if (!identical(params$solver, "sgd") && !identical(params$solver, "adam")) {
    stop("partial_fit is only available for the stochastic solvers ",
         "\"sgd\" and \"adam\"; ", params$solver, " is not stochastic",
         call. = FALSE)
  }
  prev <- mlp_previous(obj)
  X <- if (!is.null(obj$n_features_in_)) check(X) else features(X)
  if (classify) {
    check_target(X, y)
    if (!is.null(classes)) {
      classes <- class_labels(classes)
      if (!is.null(obj$classes_) &&
          !identical(as.character(classes), as.character(obj$classes_))) {
        stop("`classes` is not the same as on the last call to partial_fit",
             call. = FALSE)
      }
    } else if (is.null(obj$classes_)) {
      stop("classes must be passed on the first call to partial_fit",
           call. = FALSE)
    } else {
      classes <- obj$classes_
    }
    if (length(classes) < 2) {
      stop("A classifier needs at least two classes", call. = FALSE)
    }
    seen <- unique(as.character(y))
    if (params$warm_start && !is.null(obj$classes_)) {
      if (!setequal(seen, as.character(classes))) {
        stop("warm_start can only be used where `y` has the same classes as ",
             "in the previous call to fit", call. = FALSE)
      }
    } else if (!all(seen %in% as.character(classes))) {
      stop("`y` has classes not in `classes_`", call. = FALSE)
    }
    trained <- mlp_train(X, mlp_class_matrix(y, classes),
                         match(as.character(y), as.character(classes)),
                         params, TRUE, prev, incremental = TRUE)
  } else {
    if (is.matrix(y)) {
      if (nrow(y) != nrow(X) || !is.numeric(y) || any(!is.finite(y))) {
        stop("Expected one complete numeric target row per row",
             call. = FALSE)
      }
    } else {
      check_target(X, y)
      check_numeric_target(y)
    }
    trained <- mlp_train(X, as.matrix(y), NULL, params, FALSE, prev,
                         incremental = TRUE)
  }
  rm(list = grep("_$", ls(obj), value = TRUE), envir = obj)
  list2env(trained, envir = obj)
  if (classify) obj$classes_ <- classes
  obj$n_features_in_ <- ncol(X)
  obj$feature_names_in_ <- colnames(X)
  invisible(obj)
}

#' @rdname mlp
#' @format NULL
#' @usage NULL
#' @export
MLPClassifier <- list(new = function(hidden_layer_sizes = 100,
                                     activation = "relu", solver = "adam",
                                     alpha = 1e-4, batch_size = "auto",
                                     learning_rate = "constant",
                                     learning_rate_init = 1e-3, power_t = 0.5,
                                     max_iter = 200, shuffle = TRUE,
                                     random_state = NULL, tol = 1e-4,
                                     verbose = FALSE, warm_start = FALSE,
                                     momentum = 0.9, nesterovs_momentum = TRUE,
                                     early_stopping = FALSE,
                                     validation_fraction = 0.1, beta_1 = 0.9,
                                     beta_2 = 0.999, epsilon = 1e-8,
                                     n_iter_no_change = 10, max_fun = 15000) {
  mlp_estimator("MLPClassifier", "classifier", mlp_params(
    NULL, hidden_layer_sizes, activation, solver, alpha, batch_size,
    learning_rate, learning_rate_init, power_t, max_iter, shuffle,
    random_state, tol, verbose, warm_start, momentum, nesterovs_momentum,
    early_stopping, validation_fraction, beta_1, beta_2, epsilon,
    n_iter_no_change, max_fun))
})

#' @rdname mlp
#' @format NULL
#' @usage NULL
#' @export
MLPRegressor <- list(new = function(loss = "squared_error",
                                    hidden_layer_sizes = 100,
                                    activation = "relu", solver = "adam",
                                    alpha = 1e-4, batch_size = "auto",
                                    learning_rate = "constant",
                                    learning_rate_init = 1e-3, power_t = 0.5,
                                    max_iter = 200, shuffle = TRUE,
                                    random_state = NULL, tol = 1e-4,
                                    verbose = FALSE, warm_start = FALSE,
                                    momentum = 0.9, nesterovs_momentum = TRUE,
                                    early_stopping = FALSE,
                                    validation_fraction = 0.1, beta_1 = 0.9,
                                    beta_2 = 0.999, epsilon = 1e-8,
                                    n_iter_no_change = 10, max_fun = 15000) {
  mlp_estimator("MLPRegressor", "regressor", mlp_params(
    loss, hidden_layer_sizes, activation, solver, alpha, batch_size,
    learning_rate, learning_rate_init, power_t, max_iter, shuffle,
    random_state, tol, verbose, warm_start, momentum, nesterovs_momentum,
    early_stopping, validation_fraction, beta_1, beta_2, epsilon,
    n_iter_no_change, max_fun))
})
