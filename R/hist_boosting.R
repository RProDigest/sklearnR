# Histogram-based gradient boosting in the manner of
# sklearn.ensemble.HistGradientBoostingRegressor and ...Classifier -----------
#
# Each feature is cut into at most `max_bins` bins at scikit-learn's quantile
# thresholds, plus one bin for missing values. Trees are grown best first on
# per-bin sums of gradients and hessians, which scikit-learn keeps in single
# precision; they are rounded the same way here (hgb_float32), so the trees,
# and therefore the predictions, are the same.

hgb_float32 <- function(x) {
  out <- readBin(writeBin(as.double(x), raw(), size = 4), "double",
                 n = length(x), size = 4)
  dim(out) <- dim(x)
  out
}

# Input: a numeric matrix, or a data frame with numeric, logical or factor
# columns. Missing values are allowed.
hgb_input <- function(X) {
  if (is.data.frame(X)) {
    X <- check_names(as.data.frame(X))
    ok <- vapply(X, function(v) is.numeric(v) || is.logical(v) || is.factor(v),
                 NA)
    if (!all(ok)) {
      stop("Columns must be numeric, logical or factors; convert text ",
           "columns to factors", call. = FALSE)
    }
    if (!any(vapply(X, is.factor, NA))) {
      X <- as.matrix(X)
      storage.mode(X) <- "double"
    }
    return(X)
  }
  X <- as.matrix(X)
  if (is.logical(X)) storage.mode(X) <- "double"
  if (!is.numeric(X) || !length(X) || anyDuplicated(colnames(X))) {
    stop("Supply numeric features (missing values allowed) with unique names",
         call. = FALSE)
  }
  X
}

hgb_column <- function(X, j) if (is.data.frame(X)) X[[j]] else X[, j]

# Which input columns are categorical, as a logical vector
hgb_categorical <- function(X, spec) {
  p <- ncol(X)
  factors <- if (is.data.frame(X)) unname(vapply(X, is.factor, NA)) else
    logical(p)
  names <- colnames(X)
  is_cat <- if (is.null(spec)) {
    logical(p)
  } else if (identical(spec, "from_dtype")) {
    factors
  } else if (is.logical(spec)) {
    if (length(spec) != p || anyNA(spec)) {
      stop("A logical categorical_features needs one value per feature",
           call. = FALSE)
    }
    spec
  } else if (is.character(spec)) {
    if (is.null(names) || !all(spec %in% names)) {
      stop("categorical_features names must be column names of X",
           call. = FALSE)
    }
    names %in% spec
  } else if (is.numeric(spec)) {
    if (anyNA(spec) || any(spec != floor(spec)) || any(spec < 1 | spec > p)) {
      stop("categorical_features positions must be whole numbers from 1 to ",
           p, call. = FALSE)
    }
    seq_len(p) %in% spec
  } else {
    stop("categorical_features must be NULL, \"from_dtype\", a logical ",
         "vector, column names or column positions", call. = FALSE)
  }
  if (any(factors & !is_cat)) {
    stop("Factor column '", names[which(factors & !is_cat)[1]],
         "' must be marked in categorical_features", call. = FALSE)
  }
  is_cat
}

# Encode X into the numeric matrix the trees see: categorical columns first
# (as scikit-learn's column transformer places them), each as codes 0, 1, ...
# for its categories in sorted order, NA for missing or unseen ones.
hgb_encode <- function(X, mapper) {
  out <- matrix(NA_real_, nrow(X), length(mapper$order))
  for (i in seq_along(mapper$order)) {
    j <- mapper$order[i]
    v <- hgb_column(X, j)
    cats <- mapper$categories[[j]]
    if (is.null(cats)) {
      if (is.factor(v)) {
        stop("Column ", j, " was numeric when fitted", call. = FALSE)
      }
      out[, i] <- as.double(v)
    } else {
      v <- if (is.factor(v) || is.character(cats)) as.character(v) else
        as.double(v)
      out[, i] <- match(v, cats) - 1
    }
  }
  out
}

hgb_categories <- function(v, max_bins, name) {
  v <- if (is.factor(v)) as.character(v) else as.double(v)
  cats <- sort(unique(v[!is.na(v)]), method = "radix")
  if (length(cats) > max_bins) {
    stop("Categorical feature '", name, "' is expected to have a cardinality ",
         "<= ", max_bins, " but actually has a cardinality of ", length(cats),
         call. = FALSE)
  }
  cats
}

# numpy.percentile(x, q, method = "averaged_inverted_cdf") of sorted x
hgb_percentile_aicdf <- function(x, q) {
  n <- length(x)
  v <- n * q - 1
  prev <- floor(v)
  gamma <- v - prev
  gamma <- ifelse(gamma == 0, 0.5, 1)
  lo <- pmin(pmax(prev, 0), n - 1) + 1
  hi <- pmin(pmax(prev + 1, 0), n - 1) + 1
  a <- x[lo]
  b <- x[hi]
  b - (b - a) * (1 - gamma)
}

# numpy.percentile(x, 100 * q) with the default linear method
hgb_percentile_linear <- function(x, q) {
  x <- sort(x)
  n <- length(x)
  q <- (100 * q) / 100
  v <- (n - 1) * q
  prev <- floor(v)
  gamma <- v - prev
  a <- x[min(prev, n - 1) + 1]
  b <- x[min(prev + 1, n - 1) + 1]
  d <- b - a
  if (gamma >= 0.5) b - d * (1 - gamma) else a + d * gamma
}

hgb_median <- function(x) {
  x <- sort(x)
  n <- length(x)
  h <- n %/% 2
  if (n %% 2) x[h + 1] else (x[h] + x[h + 1]) / 2
}

# Bin thresholds of one continuous feature, as scikit-learn's
# _find_binning_thresholds: midpoints between distinct values when there are
# at most max_bins of them, quantiles otherwise.
hgb_thresholds <- function(x, max_bins) {
  x <- sort(x)                           # drops missing values
  if (!length(x)) return(numeric())
  distinct <- x[c(TRUE, x[-1] != x[-length(x)])]
  k <- length(distinct)
  if (k <= 1) return(numeric())
  thr <- if (k <= max_bins) {
    (distinct[-k] + distinct[-1]) / 2
  } else {
    q <- ((0:max_bins) * (100 / max_bins))[-c(1, max_bins + 1)] / 100
    hgb_percentile_aicdf(x, q)
  }
  pmin(unique(thr), 1e300)
}

# Losses ---------------------------------------------------------------------
#
# Each gives scikit-learn's baseline (fit_intercept_only), gradients and
# hessians (h = NULL when constant), the mean loss used for early stopping and
# the inverse link.

hgb_log1pexp <- function(x) {
  ifelse(x <= -37, exp(x), ifelse(x <= -2, log1p(exp(x)),
                                  ifelse(x <= 18, x + log1p(exp(-x)),
                                         x + exp(-x))))
}

hgb_seq_sum <- function(M) {
  s <- M[, 1]
  for (k in seq_len(ncol(M))[-1]) s <- s + M[, k]
  s
}

hgb_softmax <- function(raw) {
  m <- raw[, 1]
  for (k in seq_len(ncol(raw))[-1]) m <- pmax(m, raw[, k])
  e <- exp(raw - m)
  e / hgb_seq_sum(e)
}

hgb_loss <- function(name, quantile = NULL, n_classes = 1L) {
  eps <- .Machine$double.eps
  switch(
    name,
    squared_error = list(
      constant_hessian = TRUE, differentiable = TRUE,
      baseline = function(y) mean(y),
      grad = function(y, raw) list(g = raw - y),
      loss = function(y, raw) mean(0.5 * (raw - y)^2),
      inverse = function(raw) raw),
    absolute_error = list(
      constant_hessian = TRUE, differentiable = FALSE,
      baseline = function(y) hgb_median(y),
      update = function(r) hgb_median(r),
      grad = function(y, raw) list(g = ifelse(raw > y, 1, -1)),
      loss = function(y, raw) mean(abs(raw - y)),
      inverse = function(raw) raw),
    quantile = list(
      constant_hessian = TRUE, differentiable = FALSE,
      baseline = function(y) hgb_percentile_linear(y, quantile),
      update = function(r) hgb_percentile_linear(r, quantile),
      grad = function(y, raw) list(g = ifelse(y >= raw, -quantile,
                                              1 - quantile)),
      loss = function(y, raw) mean(ifelse(y >= raw, quantile * (y - raw),
                                          (1 - quantile) * (raw - y))),
      inverse = function(raw) raw),
    poisson = list(
      constant_hessian = FALSE, differentiable = TRUE,
      baseline = function(y) log(max(mean(y), 10 * eps)),
      grad = function(y, raw) {
        e <- exp(raw)
        list(g = e - y, h = e)
      },
      loss = function(y, raw) mean(exp(raw) - y * raw),
      inverse = exp),
    gamma = list(
      constant_hessian = FALSE, differentiable = TRUE,
      baseline = function(y) log(max(mean(y), 10 * eps)),
      grad = function(y, raw) {
        e <- exp(-raw)
        list(g = 1 - y * e, h = e * y)
      },
      loss = function(y, raw) mean(raw + y * exp(-raw)),
      inverse = exp),
    binomial = list(
      constant_hessian = FALSE, differentiable = TRUE,
      baseline = function(y) {
        p <- min(max(mean(y), 10 * eps), 1 - 10 * eps)
        log(p / (1 - p))
      },
      grad = function(y, raw) {
        e <- exp(-raw)
        g <- ((1 - y) - y * e) / (1 + e)
        h <- e / (1 + e)^2
        low <- raw <= -37
        if (any(low)) {
          h[low] <- exp(raw[low])
          g[low] <- h[low] - y[low]
        }
        list(g = g, h = h)
      },
      loss = function(y, raw) mean(hgb_log1pexp(raw) - y * raw),
      inverse = function(raw) {
        p <- stats::plogis(raw)
        cbind(1 - p, p)
      }),
    multinomial = list(
      constant_hessian = FALSE, differentiable = TRUE,
      baseline = function(y) {
        p <- vapply(seq_len(n_classes) - 1L, function(k) mean(y == k), 0)
        lp <- log(pmin(pmax(p, eps), 1 - eps))
        s <- 0
        for (v in lp) s <- s + v
        lp - s / n_classes
      },
      grad = function(y, raw) {
        P <- hgb_softmax(raw)
        Y <- outer(y, seq_len(n_classes) - 1L, "==")
        list(g = P - Y, h = P * (1 - P))
      },
      loss = function(y, raw) {
        m <- raw[, 1]
        for (k in seq_len(ncol(raw))[-1]) m <- pmax(m, raw[, k])
        lse <- log(hgb_seq_sum(exp(raw - m))) + m
        mean(lse - raw[cbind(seq_along(y), y + 1L)])
      },
      inverse = hgb_softmax)
  )
}

# Random numbers -------------------------------------------------------------
#
# The validation split follows train_test_split() inside scikit-learn's fit:
# RandomState(random_state).randint(2^32 - 1) seeds a ShuffleSplit or, for
# classifiers, a StratifiedShuffleSplit, both reproduced with make_shuffler().

hgb_seed <- function(random_state) {
  if (is.null(random_state)) return(floor(stats::runif(1) * (2^32 - 1)))
  state <- numpy_state(random_state)
  old <- get_seed()
  on.exit(restore_seed(old))
  assign(".Random.seed", state, envir = globalenv())
  repeat {
    u <- floor(stats::runif(1) * 2^32)
    if (u <= 2^32 - 2) return(u)
  }
}

# R's seed for draws that cannot follow NumPy's (feature subsampling)
hgb_r_seed <- function(random_state) {
  if (is.null(random_state)) return(NULL)
  numpy_state(random_state)                      # validates it
  if (random_state > .Machine$integer.max) random_state - 2^31 else random_state
}

# sklearn.utils.extmath._approximate_mode
hgb_approximate_mode <- function(counts, n_draws, shuffle) {
  continuous <- counts / sum(counts) * n_draws
  floored <- floor(continuous)
  need <- as.integer(n_draws - sum(floored))
  if (need > 0) {
    remainder <- continuous - floored
    for (value in sort(unique(remainder), decreasing = TRUE)) {
      inds <- which(remainder == value)
      add <- min(length(inds), need)
      chosen <- inds[shuffle(seq_along(inds))[seq_len(add)]]
      floored[chosen] <- floored[chosen] + 1
      need <- need - add
      if (need == 0) break
    }
  }
  floored
}

# Rows of train_test_split(..., test_size, stratify = codes) in scikit-learn
hgb_split <- function(n, test_size, codes, seed) {
  n_test <- if (test_size < 1) ceiling(test_size * n) else test_size
  n_train <- n - n_test
  if (n_train < 1) stop("validation_fraction leaves no training rows",
                        call. = FALSE)
  shuffle <- make_shuffler(seed)
  if (is.null(codes)) {
    perm <- shuffle(seq_len(n))
    return(list(train = perm[n_test + seq_len(n_train)],
                test = perm[seq_len(n_test)]))
  }
  counts <- tabulate(codes + 1L, max(codes) + 1L)
  if (min(counts) < 2) {
    stop("The least populated class has only 1 member, too few for a ",
         "stratified validation split", call. = FALSE)
  }
  if (n_train < length(counts) || n_test < length(counts)) {
    stop("The validation split needs at least one row of every class on ",
         "each side", call. = FALSE)
  }
  by_class <- split(order(codes, method = "radix"), sort(codes))
  n_i <- hgb_approximate_mode(counts, n_train, shuffle)
  t_i <- hgb_approximate_mode(counts - n_i, n_test, shuffle)
  train <- test <- integer()
  for (k in seq_along(counts)) {
    rows <- by_class[[k]][shuffle(seq_len(counts[k]))]
    train <- c(train, rows[seq_len(n_i[k])])
    test <- c(test, rows[n_i[k] + seq_len(t_i[k])])
  }
  list(train = shuffle(train), test = shuffle(test))
}

# Rows scikit-learn scores the training data on (_get_small_trainset)
hgb_small_trainset <- function(n, codes, seed) {
  size <- 10000
  if (n <= size) return(seq_len(n))
  shuffle <- make_shuffler(seed)
  if (is.null(codes)) return(shuffle(seq_len(n))[seq_len(size)])
  counts <- tabulate(codes + 1L, max(codes) + 1L)
  by_class <- split(order(codes, method = "radix"), sort(codes))
  n_i <- hgb_approximate_mode(counts, size, shuffle)
  unlist(lapply(seq_along(counts), function(k) {
    by_class[[k]][shuffle(seq_len(counts[k]))[seq_len(n_i[k])]]
  }), use.names = FALSE)
}

# Tree growing ---------------------------------------------------------------

# Per-bin sums of gradients and hessians, and counts, for rows `r`; one column
# per feature. Sums run over the rows in order, as scikit-learn's do.
hgb_histogram <- function(ctx, r, g, h) {
  keys <- c(ctx$keys[r, , drop = FALSE])
  size <- ctx$n_bins * ctx$p
  C <- tabulate(keys, size)
  x <- if (is.null(h)) rep.int(g[r], ctx$p) else
    cbind(rep.int(g[r], ctx$p), rep.int(h[r], ctx$p))
  s <- rowsum(x, keys)            # groups come back sorted: the bins in use
  at <- which(C > 0)
  G <- numeric(size)
  G[at] <- s[, 1]
  H <- NULL
  if (!is.null(h)) {
    H <- numeric(size)
    H[at] <- s[, 2]
    H <- matrix(H, ctx$n_bins)
  }
  list(G = matrix(G, ctx$n_bins), H = H, C = matrix(C, ctx$n_bins))
}

hgb_subtract <- function(a, b) {
  list(G = a$G - b$G, H = if (!is.null(a$H)) a$H - b$H, C = a$C - b$C)
}

hgb_node_value <- function(g, h, lower, upper, l2) {
  v <- -g / (h + l2 + 1e-15)
  if (lower == -Inf && upper == Inf) return(v)
  pmin(pmax(v, lower), upper)
}

hgb_colcumsum <- function(M) {
  out <- vapply(seq_len(ncol(M)), function(j) cumsum(M[, j]), numeric(nrow(M)))
  dim(out) <- dim(M)
  out
}

# Best split of every continuous feature in `feats` (vectorised over them):
# returns per feature the gain (-Inf when there is none) and the split.
hgb_numeric_splits <- function(ctx, hist, feats, node) {
  mb <- ctx$max_bins
  nbnm <- ctx$n_bins_non_missing[feats]
  miss <- ctx$has_missing[feats]
  msl <- ctx$min_samples_leaf
  none <- function(k) list(gain = rep(-Inf, k), bin = integer(k),
                           gL = numeric(k), hL = numeric(k), nL = numeric(k),
                           mgl = logical(k))
  scan <- function(G, H, C, first, last, f) {
    k <- ncol(C)
    sums <- hgb_colcumsum(cbind(G, C, H))
    gL <- sums[, seq_len(k), drop = FALSE]
    nL <- sums[, k + seq_len(k), drop = FALSE]
    hL <- if (is.null(H)) nL else sums[, 2 * k + seq_len(k), drop = FALSE]
    nR <- node$n - nL
    hR <- node$sum_h - hL
    gR <- node$sum_g - gL
    at_row <- row(nL)
    ok <- nL >= msl & nR >= msl & hL >= 1e-3 & hR >= 1e-3 & at_row >= first &
      at_row <= rep(last, each = nrow(nL))
    vL <- hgb_node_value(gL, hL, node$lower, node$upper, ctx$l2)
    vR <- hgb_node_value(gR, hR, node$lower, node$upper, ctx$l2)
    gain <- (node$loss - gL * vL) - gR * vR
    if (ctx$with_monotonic) {
      cst <- rep(ctx$monotonic[f], each = nrow(nL))
      gain[(cst == 1 & vL > vR) | (cst == -1 & vL < vR)] <- -1
    }
    gain[!ok] <- -Inf
    best <- vapply(seq_len(k), function(j) which.max(gain[, j]), 1L)
    at <- cbind(best, seq_len(k))
    list(gain = gain[at], bin = best, gL = gL[at], hL = hL[at], nL = nL[at],
         mgl = logical(k))
  }
  # missing values go right: every non-missing bin can end the left side,
  # the last one only when missing values exist
  rows <- seq_len(min(mb, max(nbnm - 1L + miss)))
  if (!length(rows)) return(none(length(feats)))
  G <- hist$G[rows, feats, drop = FALSE]
  H <- if (!is.null(hist$H)) hist$H[rows, feats, drop = FALSE]
  C <- hist$C[rows, feats, drop = FALSE]
  right <- scan(G, H, C, 1L, nbnm - 1L + miss, feats)
  right$bin <- right$bin - 1L
  if (any(miss)) {
    m <- which(miss)
    top <- function(M) {
      rbind(M[mb + 1, feats[m]], M[rows, feats[m], drop = FALSE])
    }
    # missing values go left: the scan starts with the missing bin (row 1,
    # not a split itself), so row r ends the left side at bin r - 2
    left <- scan(top(hist$G), if (!is.null(hist$H)) top(hist$H), top(hist$C),
                 2L, nbnm[m], feats[m])
    better <- left$gain > right$gain[m]
    take <- m[better]
    for (field in c("gain", "gL", "hL", "nL")) {
      right[[field]][take] <- left[[field]][better]
    }
    right$bin[take] <- left$bin[better] - 2L
    right$mgl[take] <- TRUE
  }
  right
}

# Best split of one categorical feature (scikit-learn's
# _find_best_bin_to_split_category)
hgb_categorical_split <- function(ctx, hist, f, node) {
  nbnm <- ctx$n_bins_non_missing[f]
  mb <- ctx$max_bins
  G <- hist$G[, f]
  C <- hist$C[, f]
  H <- if (is.null(hist$H)) C else hist$H[, f]
  support <- node$n / node$sum_h
  bins <- c(seq_len(nbnm) - 1L, if (ctx$has_missing[f]) mb)
  used <- bins[H[bins + 1] * support >= 10]
  none <- list(gain = -Inf)
  if (length(used) <= 1) return(none)
  value <- G[used + 1] / (H[used + 1] + 10)
  used <- used[order(value, method = "radix")]
  k <- length(used)
  best <- list(gain = -1)
  for (direction in c(1, -1)) {
    middle <- if (direction == 1) (k + 1) %/% 2 else (k + 1) %/% 2 - 1
    gl <- hl <- 0
    nl <- 0
    for (i in seq_len(middle)) {
      pos <- if (direction == 1) i else k + 1 - i
      b <- used[pos] + 1
      nl <- nl + C[b]
      nr <- node$n - nl
      hl <- hl + H[b]
      hr <- node$sum_h - hl
      gl <- gl + G[b]
      gr <- node$sum_g - gl
      if (nl < ctx$min_samples_leaf || hl < 1e-3) next
      if (nr < ctx$min_samples_leaf || hr < 1e-3) break
      vl <- hgb_node_value(gl, hl, node$lower, node$upper, ctx$l2)
      vr <- hgb_node_value(gr, hr, node$lower, node$upper, ctx$l2)
      gain <- (node$loss - gl * vl) - gr * vr
      if (gain > best$gain && gain > 0) {
        chosen <- if (direction == 1) used[seq_len(pos)] else used[pos:k]
        best <- list(gain = gain, gL = gl, hL = hl, nL = nl, cats = chosen)
      }
    }
  }
  if (best$gain <= 0) return(none)
  left <- logical(ctx$n_bins)
  left[best$cats + 1] <- TRUE
  best$cat_left <- left
  best$mgl <- if (ctx$has_missing[f]) left[mb + 1] else FALSE
  best
}

# One tree, grown as scikit-learn's TreeGrower grows it. Returns the tree for
# prediction and, for each leaf, its training rows.
hgb_grow <- function(ctx, g, h) {
  n <- nrow(ctx$B)
  nodes <- list()
  heap <- integer()
  finalized <- integer()
  gain_of <- function(id) nodes[[id]]$split$gain
  lt <- function(a, b) gain_of(a) > gain_of(b)
  sift_down <- function(start, pos) {
    item <- heap[pos]
    while (pos > start) {
      parent <- (pos - 2L) %/% 2L + 1L
      if (lt(item, heap[parent])) {
        heap[pos] <<- heap[parent]
        pos <- parent
        next
      }
      break
    }
    heap[pos] <<- item
  }
  push <- function(id) {
    heap <<- c(heap, id)
    sift_down(1L, length(heap))
  }
  pop <- function() {
    last <- heap[length(heap)]
    heap <<- heap[-length(heap)]
    if (!length(heap)) return(last)
    top <- heap[1]
    heap[1] <<- last
    end <- length(heap)
    pos <- 1L
    item <- heap[pos]
    child <- 2L
    while (child <= end) {
      r <- child + 1L
      if (r <= end && !lt(heap[child], heap[r])) child <- r
      heap[pos] <<- heap[child]
      pos <- child
      child <- 2L * pos
    }
    heap[pos] <<- item
    sift_down(1L, pos)
    top
  }
  finalize <- function(id) {
    nodes[[id]]$leaf <<- TRUE
    finalized <<- c(finalized, id)
  }
  add_node <- function(rows, depth, sum_g, sum_h, value, lower = -Inf,
                       upper = Inf) {
    id <- length(nodes) + 1L
    nodes[[id]] <<- list(rows = rows, n = length(rows), depth = depth,
                         sum_g = sum_g, sum_h = sum_h, value = value,
                         lower = lower, upper = upper, leaf = FALSE,
                         hist = NULL, split = NULL, allowed = NULL,
                         groups = NULL)
    id
  }
  find_split <- function(id) {
    node <- nodes[[id]]
    node$loss <- node$sum_g * node$value
    feats <- if (is.null(node$allowed)) seq_len(ctx$p) else node$allowed
    if (ctx$max_features < 1) {
      k <- max(1L, as.integer(ceiling(ctx$max_features * length(feats))))
      feats <- sort(feats[sample.int(length(feats), k)])
    }
    gains <- rep(-Inf, length(feats))
    info <- vector("list", length(feats))
    num <- which(!ctx$is_cat[feats])
    if (length(num)) {
      s <- hgb_numeric_splits(ctx, node$hist, feats[num], node)
      gains[num] <- s$gain
      for (i in seq_along(num)) {
        info[[num[i]]] <- list(gL = s$gL[i], hL = s$hL[i], nL = s$nL[i],
                               bin = s$bin[i], mgl = s$mgl[i],
                               is_cat = FALSE)
      }
    }
    for (i in which(ctx$is_cat[feats])) {
      s <- hgb_categorical_split(ctx, node$hist, feats[i], node)
      gains[i] <- s$gain
      if (is.finite(s$gain)) info[[i]] <- c(s, list(is_cat = TRUE, bin = 0L))
    }
    best <- which.max(gains)
    if (!length(best) || gains[best] <= 0) {
      nodes[[id]]$split <<- list(gain = -1)
      finalize(id)
      return(invisible())
    }
    s <- info[[best]]
    s$gain <- gains[best]
    s$feature <- feats[best]
    s$gR <- node$sum_g - s$gL
    s$hR <- node$sum_h - s$hL
    s$vL <- hgb_node_value(s$gL, s$hL, node$lower, node$upper, ctx$l2)
    s$vR <- hgb_node_value(s$gR, s$hR, node$lower, node$upper, ctx$l2)
    nodes[[id]]$split <<- s
    push(id)
  }
  split_next <- function() {
    id <- pop()
    node <- nodes[[id]]
    s <- node$split
    b <- ctx$B[node$rows, s$feature]
    go <- if (s$is_cat) s$cat_left[b + 1L] else
      (s$mgl & b == ctx$max_bins) | b <= s$bin
    depth <- node$depth + 1L
    n_leaves <- length(finalized) + length(heap) + 2L
    L <- add_node(node$rows[go], depth, s$gL, s$hL, s$vL)
    R <- add_node(node$rows[!go], depth, s$gR, s$hR, s$vR)
    nodes[[id]]$left <<- L
    nodes[[id]]$right <<- R
    nodes[[id]]$rows <<- NULL
    if (!is.null(ctx$interactions)) {
      keep <- node$groups[vapply(ctx$interactions[node$groups], function(gr)
        s$feature %in% gr, NA)]
      allowed <- sort(unique(unlist(ctx$interactions[keep])))
      for (child in c(L, R)) {
        nodes[[child]]$groups <<- keep
        nodes[[child]]$allowed <<- allowed
      }
    }
    if (!ctx$has_missing[s$feature]) {
      nodes[[id]]$split$mgl <<- nodes[[L]]$n > nodes[[R]]$n
    }
    if (!is.null(ctx$max_leaf_nodes) && n_leaves == ctx$max_leaf_nodes) {
      finalize(L)
      finalize(R)
      while (length(heap)) {
        last <- heap[length(heap)]
        heap <<- heap[-length(heap)]
        finalize(last)
      }
      return(invisible())
    }
    if (!is.null(ctx$max_depth) && depth == ctx$max_depth) {
      finalize(L)
      finalize(R)
      return(invisible())
    }
    if (nodes[[L]]$n < 2 * ctx$min_samples_leaf) finalize(L)
    if (nodes[[R]]$n < 2 * ctx$min_samples_leaf) finalize(R)
    if (ctx$with_monotonic) {
      cst <- ctx$monotonic[s$feature]
      lo <- node$lower
      up <- node$upper
      if (cst == 0) {
        bounds <- list(c(lo, up), c(lo, up))
      } else {
        mid <- (s$vL + s$vR) / 2
        bounds <- if (cst == 1) list(c(lo, mid), c(mid, up)) else
          list(c(mid, up), c(lo, mid))
      }
      nodes[[L]]$lower <<- bounds[[1]][1]
      nodes[[L]]$upper <<- bounds[[1]][2]
      nodes[[R]]$lower <<- bounds[[2]][1]
      nodes[[R]]$upper <<- bounds[[2]][2]
    }
    split_left <- !nodes[[L]]$leaf
    split_right <- !nodes[[R]]$leaf
    if (split_left || split_right) {
      small <- if (nodes[[L]]$n < nodes[[R]]$n) L else R
      large <- if (small == L) R else L
      nodes[[small]]$hist <<- hgb_histogram(ctx, nodes[[small]]$rows, g, h)
      nodes[[large]]$hist <<- hgb_subtract(node$hist, nodes[[small]]$hist)
      nodes[[id]]$hist <<- NULL
      if (split_left) find_split(L)
      if (split_right) find_split(R)
      for (child in c(L, R)) {
        if (nodes[[child]]$leaf) nodes[[child]]["hist"] <<- list(NULL)
      }
    }
    nodes[[id]]["hist"] <<- list(NULL)
  }

  root <- add_node(seq_len(n), 0L, 0, 0, 0)
  hist <- hgb_histogram(ctx, seq_len(n), g, h)
  first <- if (is.null(ctx$interactions)) 1L else
    min(unlist(ctx$interactions))
  nodes[[root]]$sum_g <- sum(hist$G[, first])
  nodes[[root]]$sum_h <- if (is.null(h)) n else sum(hist$H[, first])
  if (n < 2 * ctx$min_samples_leaf || nodes[[root]]$sum_h < 1e-3) {
    finalize(root)
  } else {
    if (!is.null(ctx$interactions)) {
      nodes[[root]]$groups <- seq_along(ctx$interactions)
      nodes[[root]]$allowed <- sort(unique(unlist(ctx$interactions)))
    }
    nodes[[root]]$hist <- hist
    find_split(root)
  }
  while (length(heap)) split_next()
  for (id in finalized) nodes[[id]]$value <- nodes[[id]]$value * ctx$shrinkage
  nodes
}

# Compact the grown nodes into the form used for prediction
hgb_predictor <- function(nodes, ctx) {
  m <- length(nodes)
  leaf <- vapply(nodes, `[[`, NA, "leaf")
  tree <- list(feature = integer(m), threshold = rep(NA_real_, m),
               missing_left = logical(m), is_cat = logical(m),
               left = integer(m), right = integer(m),
               value = vapply(nodes, `[[`, 0, "value"),
               gain = rep(-1, m), count = vapply(nodes, `[[`, 0L, "n"),
               depth = vapply(nodes, `[[`, 0L, "depth"))
  cat_nodes <- integer()
  for (id in which(!leaf)) {
    s <- nodes[[id]]$split
    f <- s$feature
    tree$feature[id] <- f
    tree$gain[id] <- s$gain
    tree$missing_left[id] <- s$mgl
    tree$left[id] <- nodes[[id]]$left
    tree$right[id] <- nodes[[id]]$right
    tree$is_cat[id] <- s$is_cat
    if (s$is_cat) {
      cat_nodes <- c(cat_nodes, id)
    } else {
      tree$threshold[id] <- if (s$bin == ctx$n_bins_non_missing[f] - 1L) {
        Inf
      } else ctx$thresholds[[f]][s$bin + 1L]
    }
  }
  if (length(cat_nodes)) {
    mask <- matrix(FALSE, m, ctx$max_bins)
    for (id in cat_nodes) {
      mask[id, ] <- nodes[[id]]$split$cat_left[seq_len(ctx$max_bins)]
    }
    tree$cat_left <- mask
  }
  tree
}

# Raw predictions of one tree on encoded features Z
hgb_tree_raw <- function(tree, Z) {
  node <- rep.int(1L, nrow(Z))
  repeat {
    inner <- which(tree$feature[node] > 0L)
    if (!length(inner)) break
    nd <- node[inner]
    x <- Z[cbind(inner, tree$feature[nd])]
    go <- x <= tree$threshold[nd]
    cat <- tree$is_cat[nd]
    if (any(cat)) go[cat] <- tree$cat_left[cbind(nd[cat], x[cat] + 1)]
    miss <- is.na(x)
    go[miss] <- tree$missing_left[nd[miss]]
    node[inner] <- ifelse(go, tree$left[nd], tree$right[nd])
  }
  tree$value[node]
}

# Parameters -----------------------------------------------------------------

hgb_check_params <- function(params, classify) {
  p <- params
  check_positive(p$learning_rate, "learning_rate")
  if (!is_count(p$max_iter)) stop("max_iter must be a whole number from 1",
                                  call. = FALSE)
  if (!is.null(p$max_leaf_nodes) &&
      !(is_count(p$max_leaf_nodes) && p$max_leaf_nodes >= 2)) {
    stop("max_leaf_nodes must be NULL or a whole number from 2", call. = FALSE)
  }
  if (!is.null(p$max_depth) && !is_count(p$max_depth)) {
    stop("max_depth must be NULL or a whole number from 1", call. = FALSE)
  }
  if (!is_count(p$min_samples_leaf)) {
    stop("min_samples_leaf must be a whole number from 1", call. = FALSE)
  }
  check_positive(p$l2_regularization, "l2_regularization", zero = TRUE)
  mf <- p$max_features
  if (!is.numeric(mf) || length(mf) != 1 || is.na(mf) || mf <= 0 || mf > 1) {
    stop("max_features must be a fraction in (0, 1]", call. = FALSE)
  }
  if (!is_count(p$max_bins) || p$max_bins < 2 || p$max_bins > 255) {
    stop("max_bins must be a whole number from 2 to 255", call. = FALSE)
  }
  es <- p$early_stopping
  if (!(identical(es, "auto") || is_flag(es))) {
    stop("early_stopping must be \"auto\", TRUE or FALSE", call. = FALSE)
  }
  if (!(is.null(p$scoring) || identical(p$scoring, "loss"))) {
    stop("scoring must be \"loss\" or NULL (the estimator's $score())",
         call. = FALSE)
  }
  vf <- p$validation_fraction
  if (!is.null(vf) && !(is.numeric(vf) && length(vf) == 1 && !is.na(vf) &&
                        ((vf > 0 && vf < 1) || is_count(vf)))) {
    stop("validation_fraction must be NULL, a fraction in (0, 1) or a whole ",
         "number of rows", call. = FALSE)
  }
  if (!is_count(p$n_iter_no_change)) {
    stop("n_iter_no_change must be a whole number from 1", call. = FALSE)
  }
  check_positive(p$tol, "tol", zero = TRUE)
  if (!identical(p$warm_start, FALSE)) {
    stop("warm_start = TRUE is not supported; refit with a larger max_iter",
         call. = FALSE)
  }
  if (classify && !identical(p$loss, "log_loss")) {
    stop("loss must be \"log_loss\"", call. = FALSE)
  }
  if (classify && !is.null(p$class_weight)) {
    stop("class_weight is not supported", call. = FALSE)
  }
  if (!classify) {
    ok <- c("squared_error", "absolute_error", "gamma", "poisson", "quantile")
    if (!is.character(p$loss) || length(p$loss) != 1 || !p$loss %in% ok) {
      stop("loss must be one of: ", paste(ok, collapse = ", "), call. = FALSE)
    }
    if (p$loss == "quantile") {
      q <- p$quantile
      if (!is.numeric(q) || length(q) != 1 || is.na(q) || q <= 0 || q >= 1) {
        stop("loss = \"quantile\" needs a quantile in (0, 1)", call. = FALSE)
      }
    }
  }
}

hgb_monotonic <- function(cst, names, is_cat) {
  p <- length(is_cat)
  if (is.null(cst)) return(integer(p))
  if (!is.numeric(cst) || anyNA(cst) || !all(cst %in% c(-1, 0, 1))) {
    stop("monotonic_cst values must be -1, 0 or 1", call. = FALSE)
  }
  if (!is.null(names(cst))) {
    if (is.null(names) || !all(names(cst) %in% names)) {
      stop("monotonic_cst names must be feature names", call. = FALSE)
    }
    out <- integer(p)
    out[match(names(cst), names)] <- cst
    cst <- out
  } else if (length(cst) != p) {
    stop("monotonic_cst needs one value per feature", call. = FALSE)
  }
  if (any(cst != 0 & is_cat)) {
    stop("Categorical features cannot have monotonic constraints.",
         call. = FALSE)
  }
  as.integer(cst)
}

hgb_interactions <- function(cst, names, p) {
  if (is.null(cst)) return(NULL)
  groups <- if (identical(cst, "no_interactions")) {
    as.list(seq_len(p))
  } else if (identical(cst, "pairwise")) {
    utils::combn(p, 2, simplify = FALSE)
  } else if (is.list(cst)) {
    lapply(cst, function(gr) {
      if (is.character(gr)) {
        if (is.null(names) || !all(gr %in% names)) {
          stop("interaction_cst names must be feature names", call. = FALSE)
        }
        return(match(gr, names))
      }
      if (!is.numeric(gr) || anyNA(gr) || any(gr != floor(gr)) ||
          any(gr < 1 | gr > p)) {
        stop("interaction_cst groups must hold feature positions from 1 to ",
             p, " or feature names", call. = FALSE)
      }
      sort(unique(as.integer(gr)))
    })
  } else {
    stop("interaction_cst must be NULL, \"pairwise\", \"no_interactions\" ",
         "or a list of feature groups", call. = FALSE)
  }
  rest <- setdiff(seq_len(p), unlist(groups))
  if (length(rest)) groups <- c(groups, list(rest))
  groups
}

# Fitting --------------------------------------------------------------------

hgb_fit <- function(X, y, params, classify) {
  hgb_check_params(params, classify)
  n <- nrow(X)
  p <- ncol(X)
  is_cat <- hgb_categorical(X, params$categorical_features)
  categories <- vector("list", p)
  for (j in which(is_cat)) {
    categories[[j]] <- hgb_categories(hgb_column(X, j), params$max_bins,
                                      if (is.null(colnames(X))) j else colnames(X)[j])
  }
  order <- c(which(is_cat), which(!is_cat))
  mapper <- list(order = order, categories = categories)
  Z <- hgb_encode(X, mapper)

  if (classify) {
    n_classes <- nlevels(y)
    target <- as.integer(y) - 1L
    n_trees <- if (n_classes == 2) 1L else n_classes
    loss <- hgb_loss(if (n_trees == 1) "binomial" else "multinomial",
                     n_classes = n_classes)
  } else {
    target <- as.double(y)
    n_trees <- 1L
    if (params$loss == "gamma" && !all(target > 0)) {
      stop("loss='gamma' requires strictly positive y.", call. = FALSE)
    }
    if (params$loss == "poisson" && !(all(target >= 0) && sum(target) > 0)) {
      stop("loss='poisson' requires non-negative y and sum(y) > 0.",
           call. = FALSE)
    }
    loss <- hgb_loss(params$loss, quantile = params$quantile)
  }
  monotonic <- hgb_monotonic(params$monotonic_cst, colnames(X), is_cat)
  if (any(monotonic != 0) && n_trees > 1) {
    stop("monotonic constraints are not supported for multiclass ",
         "classification.", call. = FALSE)
  }
  interactions <- hgb_interactions(params$interaction_cst, colnames(X), p)
  if (!is.null(interactions)) {
    interactions <- lapply(interactions, function(gr) sort(match(gr, order)))
  }

  es <- params$early_stopping
  do_es <- if (identical(es, "auto")) n > 10000 else es
  use_val <- !is.null(params$validation_fraction)
  codes <- if (classify) target
  seed <- NULL
  train <- seq_len(n)
  val <- NULL
  if (do_es && use_val) {
    seed <- hgb_seed(params$random_state)
    rows <- hgb_split(n, params$validation_fraction, codes, seed)
    train <- rows$train
    val <- rows$test
  }

  # bin the training rows
  Zt <- Z[train, , drop = FALSE]
  sub <- if (length(train) > 2e5) sample.int(length(train), 2e5, TRUE)
  thresholds <- vector("list", p)
  nbnm <- integer(p)
  internal_cat <- is_cat[order]
  for (i in seq_len(p)) {
    if (internal_cat[i]) {
      k <- length(categories[[order[i]]])
      thresholds[[i]] <- seq_len(k) - 1
      nbnm[i] <- k
    } else {
      col <- if (is.null(sub)) Zt[, i] else Zt[sub, i]
      thresholds[[i]] <- hgb_thresholds(col, params$max_bins)
      nbnm[i] <- length(thresholds[[i]]) + 1L
    }
  }
  bin <- function(Zm) {
    B <- matrix(0L, nrow(Zm), p)
    for (i in seq_len(p)) {
      x <- Zm[, i]
      b <- if (internal_cat[i]) as.integer(x) else
        findInterval(x, thresholds[[i]], left.open = TRUE)
      b[is.na(x)] <- params$max_bins
      B[, i] <- b
    }
    B
  }
  B <- bin(Zt)
  n_bins <- params$max_bins + 1L
  ctx <- list(B = B, keys = B + 1L + rep((seq_len(p) - 1L) * n_bins,
                                         each = nrow(B)),
              p = p, n_bins = n_bins, max_bins = params$max_bins,
              n_bins_non_missing = nbnm,
              has_missing = colSums(B == params$max_bins) > 0,
              is_cat = internal_cat, monotonic = monotonic[order],
              with_monotonic = any(monotonic != 0),
              interactions = interactions,
              max_leaf_nodes = params$max_leaf_nodes,
              max_depth = params$max_depth,
              min_samples_leaf = params$min_samples_leaf,
              l2 = params$l2_regularization,
              max_features = params$max_features,
              shrinkage = params$learning_rate, thresholds = thresholds)
  dim(ctx$keys) <- dim(B)

  y_train <- target[train]
  base <- loss$baseline(y_train)
  raw <- matrix(base, length(train), n_trees, byrow = TRUE)
  Zv <- if (!is.null(val)) Z[val, , drop = FALSE]
  y_val <- if (!is.null(val)) target[val]
  raw_val <- if (!is.null(val)) matrix(base, length(val), n_trees, byrow = TRUE)
  small <- NULL
  if (do_es && is.null(params$scoring)) {
    if (is.null(seed)) seed <- hgb_seed(params$random_state)
    small <- hgb_small_trainset(length(train), if (classify) y_train, seed)
  }
  score <- function(yy, rr) {
    if (identical(params$scoring, "loss")) {
      return(-loss$loss(yy, if (n_trees == 1) rr[, 1] else rr))
    }
    if (classify) {
      pred <- if (n_trees == 1) as.integer(rr[, 1] > 0) else
        max.col(rr, ties.method = "first") - 1L
      return(mean(pred == yy))
    }
    r2_score(yy, loss$inverse(rr[, 1]))
  }
  train_scores <- val_scores <- numeric()
  check_scores <- function() {
    train_scores <<- c(train_scores, if (is.null(small)) score(y_train, raw)
                       else score(y_train[small], raw[small, , drop = FALSE]))
    scores <- train_scores
    if (use_val) {
      val_scores <<- c(val_scores, score(y_val, raw_val))
      scores <- val_scores
    }
    k <- params$n_iter_no_change + 1
    if (length(scores) < k) return(FALSE)
    reference <- scores[length(scores) - k + 1] + params$tol
    !any(scores[length(scores) - k + 1 + seq_len(k - 1)] > reference)
  }
  if (do_es) check_scores()

  predictors <- list()
  for (it in seq_len(params$max_iter)) {
    gh <- loss$grad(y_train, if (n_trees == 1) raw[, 1] else raw)
    G <- matrix(hgb_float32(gh$g), ncol = n_trees)
    H <- if (!is.null(gh$h)) matrix(hgb_float32(gh$h), ncol = n_trees)
    trees <- vector("list", n_trees)
    for (k in seq_len(n_trees)) {
      nodes <- hgb_grow(ctx, G[, k], if (!is.null(H)) H[, k])
      leaves <- which(vapply(nodes, `[[`, NA, "leaf"))
      if (!loss$differentiable) {
        for (id in leaves) {
          r <- nodes[[id]]$rows
          nodes[[id]]$value <- params$learning_rate *
            loss$update(y_train[r] - raw[r, k])
        }
      }
      tree <- hgb_predictor(nodes, ctx)
      for (id in leaves) {
        r <- nodes[[id]]$rows
        raw[r, k] <- raw[r, k] + tree$value[id]
      }
      trees[[k]] <- tree
    }
    predictors[[it]] <- trees
    if (do_es) {
      if (!is.null(val)) {
        for (k in seq_len(n_trees)) {
          raw_val[, k] <- raw_val[, k] + hgb_tree_raw(trees[[k]], Zv)
        }
      }
      if (check_scores()) break
    }
  }

  list(predictors_ = predictors, baseline_prediction_ = base,
       n_iter_ = length(predictors), n_trees_per_iteration_ = n_trees,
       train_score_ = train_scores, validation_score_ = val_scores,
       do_early_stopping_ = do_es,
       is_categorical_ = if (any(is_cat)) is_cat,
       bin_thresholds_ = thresholds[order(order)],
       bin_mapper_ = mapper)
}

# Raw predictions (one column per tree in an iteration); `stages = TRUE`
# returns them after every iteration.
hgb_raw <- function(self, X, stages = FALSE) {
  Z <- hgb_encode(X, self$bin_mapper_)
  k <- self$n_trees_per_iteration_
  raw <- matrix(self$baseline_prediction_, nrow(Z), k, byrow = TRUE)
  out <- if (stages) vector("list", self$n_iter_)
  for (it in seq_len(self$n_iter_)) {
    for (j in seq_len(k)) {
      raw[, j] <- raw[, j] + hgb_tree_raw(self$predictors_[[it]][[j]], Z)
    }
    if (stages) out[[it]] <- raw
  }
  if (stages) out else raw
}

hgb_args <- function(loss, learning_rate, max_iter, max_leaf_nodes, max_depth,
                     min_samples_leaf, l2_regularization, max_features,
                     max_bins, categorical_features, monotonic_cst,
                     interaction_cst, warm_start, early_stopping, scoring,
                     validation_fraction, n_iter_no_change, tol, verbose,
                     random_state) {
  list(loss = loss, learning_rate = learning_rate, max_iter = max_iter,
       max_leaf_nodes = max_leaf_nodes, max_depth = max_depth,
       min_samples_leaf = min_samples_leaf,
       l2_regularization = l2_regularization, max_features = max_features,
       max_bins = max_bins, categorical_features = categorical_features,
       monotonic_cst = monotonic_cst, interaction_cst = interaction_cst,
       warm_start = warm_start, early_stopping = early_stopping,
       scoring = scoring, validation_fraction = validation_fraction,
       n_iter_no_change = n_iter_no_change, tol = tol, verbose = verbose,
       random_state = random_state)
}

#' Histogram-based gradient boosting
#'
#' Gradient-boosted trees grown on binned features, following
#' `sklearn.ensemble.HistGradientBoostingRegressor` and
#' `HistGradientBoostingClassifier`. Each feature is cut into at most
#' `max_bins` bins at scikit-learn's quantile thresholds (midpoints between
#' the distinct values when there are few of them), plus one bin for missing
#' values; trees grow best first, splitting the leaf with the largest gain,
#' and each split learns which side missing values go to. Leaf values are
#' Newton steps \eqn{-G / (H + \lambda)} computed from the same single-precision
#' gradients and hessians scikit-learn uses, so with early stopping off and
#' `max_features = 1` the fit is deterministic and the predictions agree with
#' scikit-learn's.
#'
#' Missing values (`NA`) are allowed in `X`. Categorical features are split
#' by scikit-learn's sorted-category rule; a factor column of a data frame is
#' categorical with `categorical_features = "from_dtype"` (the default), and
#' numeric columns can be marked too. Categories are coded in sorted order and
#' categories not seen in training are treated as missing.
#'
#' With early stopping on (`"auto"` turns it on above 10,000 rows) a
#' validation set is held out exactly as scikit-learn holds it out for the
#' same integer `random_state` (stratified for the classifier), and fitting
#' stops when the score has not improved by more than `tol` for
#' `n_iter_no_change` iterations.
#'
#' Differences from scikit-learn: `sample_weight`, `class_weight` and
#' `warm_start` are not supported; `scoring` is `"loss"` or `NULL` (the
#' estimator's own score); with `max_features < 1`, and for the quantile
#' thresholds of more than 200,000 rows, rows and features are drawn with R's
#' random numbers, so those fits agree with scikit-learn only statistically.
#' Interaction constraints always refer to the columns of `X` as given,
#' whereas scikit-learn applies them after moving categorical columns to the
#' front, so the two differ when a categorical column is not already first.
#' `verbose` is accepted and ignored.
#'
#' @section Construction:
#' `HistGradientBoostingRegressor$new(loss = "squared_error", quantile = NULL,
#' learning_rate = 0.1, max_iter = 100, max_leaf_nodes = 31, max_depth = NULL,
#' min_samples_leaf = 20, l2_regularization = 0, max_features = 1,
#' max_bins = 255, categorical_features = "from_dtype", monotonic_cst = NULL,
#' interaction_cst = NULL, warm_start = FALSE, early_stopping = "auto",
#' scoring = "loss", validation_fraction = 0.1, n_iter_no_change = 10,
#' tol = 1e-7, verbose = 0, random_state = NULL)`
#'
#' `HistGradientBoostingClassifier$new(loss = "log_loss", ...,
#' class_weight = NULL)` with the same remaining arguments (no `quantile`).
#'
#' * `loss`: `"squared_error"`, `"absolute_error"`, `"gamma"`, `"poisson"`
#'   or `"quantile"` (with `quantile` in (0, 1)) for the regressor; the
#'   classifier uses binary or multinomial log loss. Gamma and Poisson losses
#'   use a log link. For the absolute error and quantile losses the leaf
#'   values are replaced by the median or quantile of the residuals, as in
#'   scikit-learn.
#' * `max_leaf_nodes`, `max_depth`, `min_samples_leaf`, `l2_regularization`:
#'   tree size and leaf regularisation.
#' * `max_features`: fraction of the features examined at each split.
#' * `categorical_features`: `NULL`, `"from_dtype"` (factor columns), a
#'   logical vector, column names or column positions (from 1).
#' * `monotonic_cst`: one of -1, 0, 1 per feature (or a named vector), for a
#'   decreasing, free or increasing effect; not for multiclass problems or
#'   categorical features.
#' * `interaction_cst`: `"pairwise"`, `"no_interactions"` or a list of groups
#'   of feature positions (from 1) or names that may interact.
#' * `early_stopping`: `"auto"`, `TRUE` or `FALSE`.
#' * `validation_fraction`: share (or number) of rows held out for early
#'   stopping; `NULL` scores the training data instead.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$staged_predict(X)` (a list with the
#' predictions after each iteration), `$score(X, y)`, `$set_params(...)`,
#' `$clone()`; the classifier also has `$predict_proba(X)`,
#' `$decision_function(X)`, `$staged_predict_proba(X)` and
#' `$staged_decision_function(X)`.
#'
#' @section Fitted attributes:
#' `n_iter_`, `n_trees_per_iteration_`, `train_score_` and
#' `validation_score_` (scores, higher is better, before the first and after
#' every iteration, when early stopping is on; empty otherwise),
#' `do_early_stopping_`, `is_categorical_` (`NULL` when no feature is
#' categorical), `n_features_in_`, `feature_names_in_`, for the classifier
#' `classes_`, and, specific to this package, `baseline_prediction_`,
#' `bin_thresholds_` and `predictors_` (the trees, one list per iteration).
#'
#' @format NULL
#' @usage NULL
#' @name hist_gradient_boosting
#' @examples
#' m <- HistGradientBoostingRegressor$new(max_iter = 20, min_samples_leaf = 5)
#' m$fit(mtcars[-1], mtcars$mpg)$score(mtcars[-1], mtcars$mpg)
#' clf <- HistGradientBoostingClassifier$new(max_iter = 10)
#' clf$fit(iris[1:4], iris$Species)$predict_proba(iris[c(1, 51, 101), 1:4])
NULL

#' @rdname hist_gradient_boosting
#' @format NULL
#' @usage NULL
#' @export
HistGradientBoostingRegressor <- list(new = function(
    loss = "squared_error", quantile = NULL, learning_rate = 0.1,
    max_iter = 100, max_leaf_nodes = 31, max_depth = NULL,
    min_samples_leaf = 20, l2_regularization = 0, max_features = 1,
    max_bins = 255, categorical_features = "from_dtype", monotonic_cst = NULL,
    interaction_cst = NULL, warm_start = FALSE, early_stopping = "auto",
    scoring = "loss", validation_fraction = 0.1, n_iter_no_change = 10,
    tol = 1e-7, verbose = 0, random_state = NULL) {
  params <- hgb_args(loss, learning_rate, max_iter, max_leaf_nodes, max_depth,
                     min_samples_leaf, l2_regularization, max_features,
                     max_bins, categorical_features, monotonic_cst,
                     interaction_cst, warm_start, early_stopping, scoring,
                     validation_fraction, n_iter_no_change, tol, verbose,
                     random_state)
  params <- c(params[1], list(quantile = quantile), params[-1])
  new_estimator(
    "HistGradientBoostingRegressor", "regressor", params,
    input = hgb_input,
    fit = function(X, y, params) {
      with_seed(hgb_r_seed(params$random_state), hgb_fit(X, y, params, FALSE))
    },
    predict = function(self, X) {
      hgb_inverse(self, hgb_raw(self, X)[, 1])
    },
    extra = function(obj, check) {
      obj$staged_predict <- function(X) {
        lapply(hgb_raw(obj, check(X), stages = TRUE),
               function(r) hgb_inverse(obj, r[, 1]))
      }
    }
  )
})

hgb_inverse <- function(self, raw) {
  if (self$params$loss %in% c("gamma", "poisson")) exp(raw) else raw
}

hgb_proba <- function(raw) {
  if (ncol(raw) == 1) {
    p <- stats::plogis(raw[, 1])
    return(cbind(1 - p, p))
  }
  hgb_softmax(raw)
}

hgb_classes <- function(raw) {
  if (ncol(raw) == 1) return(as.integer(raw[, 1] > 0) + 1L)
  max.col(raw, ties.method = "first")
}

#' @rdname hist_gradient_boosting
#' @format NULL
#' @usage NULL
#' @export
HistGradientBoostingClassifier <- list(new = function(
    loss = "log_loss", learning_rate = 0.1, max_iter = 100,
    max_leaf_nodes = 31, max_depth = NULL, min_samples_leaf = 20,
    l2_regularization = 0, max_features = 1, max_bins = 255,
    categorical_features = "from_dtype", monotonic_cst = NULL,
    interaction_cst = NULL, warm_start = FALSE, early_stopping = "auto",
    scoring = "loss", validation_fraction = 0.1, n_iter_no_change = 10,
    tol = 1e-7, verbose = 0, random_state = NULL, class_weight = NULL) {
  params <- c(hgb_args(loss, learning_rate, max_iter, max_leaf_nodes,
                       max_depth, min_samples_leaf, l2_regularization,
                       max_features, max_bins, categorical_features,
                       monotonic_cst, interaction_cst, warm_start,
                       early_stopping, scoring, validation_fraction,
                       n_iter_no_change, tol, verbose, random_state),
              list(class_weight = class_weight))
  unwrap <- function(raw) if (ncol(raw) == 1) raw[, 1] else raw
  new_estimator(
    "HistGradientBoostingClassifier", "classifier", params,
    input = hgb_input,
    fit = function(X, y, params) {
      with_seed(hgb_r_seed(params$random_state), hgb_fit(X, y, params, TRUE))
    },
    predict = function(self, X) hgb_classes(hgb_raw(self, X)),
    predict_proba = function(self, X) hgb_proba(hgb_raw(self, X)),
    decision_function = function(self, X) unwrap(hgb_raw(self, X)),
    extra = function(obj, check) {
      stages <- function(X, f) lapply(hgb_raw(obj, check(X), TRUE), f)
      obj$staged_decision_function <- function(X) stages(X, unwrap)
      obj$staged_predict_proba <- function(X) {
        stages(X, function(r) {
          p <- hgb_proba(r)
          dimnames(p) <- list(NULL, obj$classes_)
          p
        })
      }
      obj$staged_predict <- function(X) {
        stages(X, function(r) obj$classes_[hgb_classes(r)])
      }
    }
  )
})
