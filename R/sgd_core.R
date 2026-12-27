# The stochastic gradient descent loop of scikit-learn's _plain_sgd, step for
# step. The weights are kept, as in scikit-learn's WeightVector, as a scale
# times a stored vector, with averaged weights tracked by Bottou's sparse
# trick, so the arithmetic follows the same path.

sgd_learning_rates <- c(constant = 1, optimal = 2, invscaling = 3,
                        adaptive = 4, pa1 = 5, pa2 = 6)

sgd_log1pexp <- function(x) {
  if (x <= -37) exp(x) else if (x <= -2) log1p(exp(x)) else
    if (x <= 18) log(1 + exp(x)) else if (x <= 33.3) x + exp(-x) else x
}

# Loss and derivative with respect to the prediction p, for a target y
sgd_loss <- function(name, epsilon = 0.1) {
  hinge <- function(threshold) {
    list(loss = function(y, p) {
      z <- p * y
      if (z <= threshold) threshold - z else 0
    }, grad = function(y, p) if (p * y <= threshold) -y else 0)
  }
  out <- switch(
    name,
    hinge = hinge(1),
    perceptron = hinge(0),
    squared_hinge = list(
      loss = function(y, p) {
        z <- 1 - p * y
        if (z > 0) z * z else 0
      },
      grad = function(y, p) {
        z <- 1 - p * y
        if (z > 0) -2 * y * z else 0
      }),
    log_loss = list(
      loss = function(y, p) sgd_log1pexp(p) - y * p,
      grad = function(y, p) {
        if (p > -37) {
          e <- exp(-p)
          ((1 - y) - y * e) / (1 + e)
        } else exp(p) - y
      }),
    modified_huber = list(
      loss = function(y, p) {
        z <- p * y
        if (z >= 1) 0 else if (z >= -1) (1 - z) * (1 - z) else -4 * z
      },
      grad = function(y, p) {
        z <- p * y
        if (z >= 1) 0 else if (z >= -1) 2 * (1 - z) * -y else -4 * y
      }),
    squared_error = list(
      loss = function(y, p) 0.5 * (p - y) * (p - y),
      grad = function(y, p) p - y),
    huber = list(
      loss = function(y, p) {
        a <- abs(y - p)
        if (a <= epsilon) 0.5 * a^2 else epsilon * (a - 0.5 * epsilon)
      },
      grad = function(y, p) {
        r <- p - y
        if (abs(r) <= epsilon) r else if (r >= 0) epsilon else -epsilon
      }),
    epsilon_insensitive = list(
      loss = function(y, p) max(abs(y - p) - epsilon, 0),
      grad = function(y, p) {
        if (y - p > epsilon) -1 else if (p - y > epsilon) 1 else 0
      }),
    squared_epsilon_insensitive = list(
      loss = function(y, p) {
        r <- abs(y - p) - epsilon
        if (r > 0) r * r else 0
      },
      grad = function(y, p) {
        z <- y - p
        if (z > epsilon) -2 * (z - epsilon) else
          if (z < -epsilon) 2 * (-z - epsilon) else 0
      }),
    stop("Unknown loss '", name, "'", call. = FALSE)
  )
  out$is_hinge <- name %in% c("hinge", "perceptron")
  out
}

# scikit-learn adds the products of a dot product one after another, while
# sum() accumulates in extended precision. For up to 200 features this returns
# a function that adds them in scikit-learn's order.
sgd_dot <- function(p) {
  if (p > 200) return(sum)
  terms <- lapply(seq_len(p), function(j) call("[", quote(v), j))
  f <- function(v) NULL
  body(f) <- Reduce(function(a, b) call("+", a, b), terms)
  environment(f) <- baseenv()
  f
}

# One call of _plain_sgd.
#
# Xt holds the rows of X as columns. `fit` is a list with w, b and, when
# averaging, aw and ab. `order` is the row permutation applied every epoch
# when shuffling. `score` (early stopping) receives the stored weights, which
# scikit-learn passes without their scale, and the intercept.
sgd_plain <- function(fit, loss, penalty, alpha, l1_ratio, Xt, y, valid,
                      score, n_iter_no_change, max_iter, tol, fit_intercept,
                      order, weight_pos, weight_neg, learning_rate, eta0,
                      power_t, one_class, t, average) {
  n <- ncol(Xt)
  p <- nrow(Xt)
  early_stopping <- !is.null(score)
  w <- fit$w
  b <- fit$b
  averaging <- average > 0
  aw <- if (averaging) fit$aw else NULL
  ab <- if (averaging) fit$ab else 0
  wscale <- 1
  sq_norm <- sum(w * w)
  l1_norm <- sum(abs(w))
  avg_a <- 0
  avg_b <- 1
  reset <- function() {
    if (averaging) {
      aw <<- (aw + avg_a * w) * (1 / avg_b)
      avg_a <<- 0
      avg_b <<- 1
    }
    w <<- w * wscale
    wscale <<- 1
  }
  penalty_type <- c(none = 0, l1 = 1, l2 = 2, elasticnet = 3)[[penalty]]
  if (penalty_type == 2) l1_ratio <- 0
  if (penalty_type == 1) l1_ratio <- 1
  use_l1 <- penalty_type %in% c(1, 3)
  q <- if (use_l1) numeric(p) else NULL
  u <- 0
  rate <- sgd_learning_rates[[learning_rate]]
  is_pa <- rate >= 5
  eta <- eta0
  optimal_init <- 0
  if (rate == 2) {
    typw <- sqrt(1 / sqrt(alpha))
    optimal_init <- 1 / ((typw / max(1, loss$grad(1, -typw))) * alpha)
  }
  lossf <- loss$loss
  gradf <- loss$grad
  sqnorms <- if (is_pa) colSums(Xt * Xt) else NULL
  train_count <- n - sum(valid)
  dot <- sgd_dot(p)
  rows <- seq_len(n)
  no_improvement <- 0
  best_objective <- Inf
  best_score <- -Inf
  epoch <- 0
  for (epoch in seq_len(max_iter)) {
    sumloss <- 0
    objective <- 0
    if (!is.null(order)) rows <- rows[order]
    for (i in rows) {
      if (valid[i]) next
      x <- Xt[, i]
      yi <- y[i]
      pred <- dot(w * x) * wscale + b
      if (rate == 2) {
        eta <- 1 / (alpha * (optimal_init + t - 1))
      } else if (rate == 3) {
        eta <- eta0 / t^power_t
      }
      if (!early_stopping) {
        value <- lossf(yi, pred)
        objective <- objective + value
        if (!is_pa) {
          if (penalty_type > 0) {
            objective <- objective + alpha * ((1 - l1_ratio) * 0.5 *
                                                sqrt(sq_norm)^2 +
                                                l1_ratio * l1_norm)
          }
          if (one_class) objective <- objective + b * alpha
        }
      }
      class_weight <- if (yi > 0) weight_pos else weight_neg
      if (rate == 5) {
        update <- sqnorms[i]
        if (update == 0) next
        update <- min(eta0, lossf(yi, pred) / update)
      } else if (rate == 6) {
        update <- lossf(yi, pred) / (sqnorms[i] + 0.5 / eta0)
      } else {
        dloss <- min(max(gradf(yi, pred), -1e12), 1e12)
        update <- -eta * dloss
      }
      if (is_pa) {
        if (loss$is_hinge) update <- update * yi else
          if (yi - pred < 0) update <- -update
      }
      update <- update * class_weight
      if (penalty_type >= 2) {
        c0 <- max(0, 1 - ((1 - l1_ratio) * eta * alpha))
        wscale <- wscale * c0
        sq_norm <- sq_norm * (c0 * c0)
        l1_norm <- l1_norm * abs(c0)
        if (wscale < 1e-9) reset()
      }
      if (update != 0) {
        w <- w + x * (update / wscale)
        sq_norm <- sum(w * w) * (wscale * wscale)
        l1_norm <- sum(abs(w)) * wscale
      }
      if (fit_intercept) {
        intercept_update <- update
        if (one_class) intercept_update <- intercept_update - eta * alpha
        if (intercept_update != 0) b <- b + intercept_update
      }
      if (averaging && average <= t) {
        num_iter <- t - average + 1
        aw <- aw + (avg_a * x) * (-update / wscale)
        if (num_iter > 1) avg_b <- avg_b / (1 - 1 / num_iter)
        avg_a <- avg_a + (1 / num_iter) * avg_b * wscale
        ab <- ab + (b - ab) / num_iter
      }
      if (use_l1) {
        u <- u + (l1_ratio * eta * alpha)
        z <- w
        s <- wscale * z
        pos <- s > 0
        neg <- s < 0
        w[pos] <- pmax(0, w[pos] - ((u + q[pos]) / wscale))
        w[neg] <- pmin(0, w[neg] + ((u - q[neg]) / wscale))
        q <- q + wscale * (w - z)
      }
      t <- t + 1
    }
    if (!is.finite(b) || any(!is.finite(w))) {
      stop("Floating-point under- or overflow at epoch ", epoch,
           ". Scaling the features may help.", call. = FALSE)
    }
    if (early_stopping) {
      current <- score(w, b)
      if (tol > -Inf && current < best_score + tol) {
        no_improvement <- no_improvement + 1
      } else {
        no_improvement <- 0
      }
      if (current > best_score) best_score <- current
    } else {
      mean_objective <- objective / train_count
      if (tol > -Inf && mean_objective > best_objective - tol) {
        no_improvement <- no_improvement + 1
      } else {
        no_improvement <- 0
      }
      if (mean_objective < best_objective) best_objective <- mean_objective
    }
    if (no_improvement >= n_iter_no_change) {
      if (rate == 4 && eta > 1e-6) {
        eta <- eta / 5
        no_improvement <- 0
      } else {
        break
      }
    }
  }
  reset()
  list(w = w, b = b, aw = aw, ab = ab, n_iter = epoch)
}
