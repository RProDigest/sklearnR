#' Apply transformers to columns of a data frame
#'
#' Follows `sklearn.compose.ColumnTransformer`: each transformer is fitted on
#' its own columns, and the results are placed side by side. This is how mixed
#' tables are prepared, for example scaling the numeric columns and one-hot
#' encoding the text and factor columns of the same data frame, and it can be
#' the first step of a [Pipeline].
#'
#' @section Construction:
#' `ColumnTransformer$new(transformers, remainder = "drop",
#' sparse_threshold = 0.3, n_jobs = NULL, transformer_weights = NULL,
#' verbose_feature_names_out = TRUE)`
#'
#' `make_column_transformer(..., remainder = "drop", sparse_threshold = 0.3,
#' n_jobs = NULL, verbose_feature_names_out = TRUE)` names the transformers for
#' you, after their class in lower case, as scikit-learn does.
#'
#' * `transformers`: a list with one entry per transformer, each
#'   `list(name, transformer, columns)`; or a named list of
#'   `list(transformer, columns)`. For `make_column_transformer()`, pass each
#'   `list(transformer, columns)` as an argument.
#' * `transformer`: any sklearnR transformer, a [Pipeline] of transformers,
#'   `"drop"` or `"passthrough"`.
#' * `columns`: column names, column positions (counting from 1), a logical
#'   vector, or a function of the data returning names or positions, such as
#'   one made by [make_column_selector()].
#' * `remainder`: what happens to the columns no transformer names:
#'   `"drop"`, `"passthrough"` or a transformer.
#' * `transformer_weights`: a named numeric vector multiplying each
#'   transformer's output.
#' * `sparse_threshold`: when a transformer returns a sparse 'Matrix' and the
#'   share of stored values in the whole output is below this, the output is a
#'   sparse `dgCMatrix`, as in scikit-learn; otherwise it is dense.
#' * `n_jobs` is accepted for compatibility; the transformers are fitted one
#'   after another.
#' * `verbose_feature_names_out`: `TRUE` names output columns
#'   `<transformer>__<feature>`; `FALSE` keeps the features' own names, which
#'   must then be unique.
#'
#' @section Methods:
#' `$fit(X, y = NULL)`, `$transform(X)`, `$fit_transform(X, y = NULL)`,
#' `$get_feature_names_out()`, `$set_params(...)` and `$clone()`.
#' `$set_params()` takes `remainder`, a transformer's name to replace it, or
#' `<name>__<parameter>` to change one of its settings.
#'
#' The output is a numeric matrix (sparse as `sparse_threshold` says), or a
#' data frame when a transformer returns
#' text (for example `"passthrough"` on a text column). Columns are named by
#' `$get_feature_names_out()`: a transformer's own output names, or, when it
#' has none, its class in lower case followed by a number from 0, as in
#' scikit-learn.
#'
#' @section Fitted attributes:
#' `transformers_` (each name with its fitted transformer and columns, the
#' remainder included when it has columns), `named_transformers_`,
#' `output_indices_` (the output columns of each transformer),
#' `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name ColumnTransformer
#' @seealso [make_column_selector()]
#' @examples
#' X <- data.frame(band = c(800, 1800, 2100, 800), load = c(0.2, 0.9, 0.5, 0.4),
#'                 vendor = c("A", "B", "A", "C"))
#' ct <- make_column_transformer(
#'   list(StandardScaler$new(), c("band", "load")),
#'   list(OneHotEncoder$new(), "vendor")
#' )
#' ct$fit_transform(X)
#' ct$get_feature_names_out()
#'
#' # By type, inside a pipeline
#' model <- Pipeline$new(list(
#'   prep = ColumnTransformer$new(list(
#'     list("num", StandardScaler$new(), make_column_selector(dtype_include = "numeric")),
#'     list("cat", OneHotEncoder$new(), make_column_selector(dtype_include = "character"))
#'   )),
#'   model = LogisticRegression$new()
#' ))
#' model$fit(X, c(0, 1, 1, 0))$predict(X)
NULL

#' @rdname ColumnTransformer
#' @format NULL
#' @usage NULL
#' @export
ColumnTransformer <- list(new = function(transformers, remainder = "drop",
                                         sparse_threshold = 0.3,
                                         n_jobs = NULL,
                                         transformer_weights = NULL,
                                         verbose_feature_names_out = TRUE) {
  new_column_transformer(list(
    transformers = check_column_spec(transformers), remainder = remainder,
    sparse_threshold = sparse_threshold, n_jobs = n_jobs,
    transformer_weights = transformer_weights,
    verbose_feature_names_out = verbose_feature_names_out))
})

#' @rdname ColumnTransformer
#' @param ... For `make_column_transformer()`, one `list(transformer,
#'   columns)` per transformer.
#' @param remainder,sparse_threshold,n_jobs,verbose_feature_names_out See
#'   Construction.
#' @export
make_column_transformer <- function(..., remainder = "drop",
                                    sparse_threshold = 0.3, n_jobs = NULL,
                                    verbose_feature_names_out = TRUE) {
  items <- list(...)
  ok <- vapply(items, function(t) is.list(t) && length(t) == 2, NA)
  if (!length(items) || !all(ok)) {
    stop("Pass each transformer as list(transformer, columns)", call. = FALSE)
  }
  names <- vapply(items, function(t) {
    if (is.character(t[[1]])) t[[1]] else tolower(t[[1]]$name)
  }, "")
  repeated <- names %in% names[duplicated(names)]
  count <- stats::ave(seq_along(names), names, FUN = seq_along)
  names[repeated] <- paste0(names, "-", count)[repeated]
  spec <- lapply(seq_along(items), function(i) {
    list(names[i], items[[i]][[1]], items[[i]][[2]])
  })
  ColumnTransformer$new(spec, remainder = remainder,
                        sparse_threshold = sparse_threshold, n_jobs = n_jobs,
                        verbose_feature_names_out = verbose_feature_names_out)
}

#' Select data frame columns by name pattern or type
#'
#' Follows `sklearn.compose.make_column_selector`: returns a function that,
#' given a data frame, gives the names of the columns that match. Pass it as
#' the columns of a [ColumnTransformer].
#'
#' @param pattern A regular expression the column names must match.
#' @param dtype_include,dtype_exclude Column types to keep or leave out:
#'   `"numeric"` (also `"number"`), `"double"`, `"integer"`, `"character"`
#'   (also `"object"`), `"factor"` (also `"category"`), `"categorical"`
#'   (character or factor), `"logical"` (also `"bool"`) or `"Date"`, or a
#'   predicate function of the column.
#' @return A function of a data frame or matrix returning column names.
#' @export
#' @examples
#' pick <- make_column_selector(dtype_include = "numeric")
#' pick(iris)
#' make_column_selector(pattern = "^Petal")(iris)
make_column_selector <- function(pattern = NULL, dtype_include = NULL,
                                 dtype_exclude = NULL) {
  force(pattern)
  force(dtype_include)
  force(dtype_exclude)
  selector <- function(X) {
    X <- as_column_frame(X)
    keep <- rep(TRUE, ncol(X))
    if (!is.null(dtype_include)) {
      keep <- keep & column_types_match(X, dtype_include)
    }
    if (!is.null(dtype_exclude)) {
      keep <- keep & !column_types_match(X, dtype_exclude)
    }
    if (!is.null(pattern)) keep <- keep & grepl(pattern, names(X))
    names(X)[keep]
  }
  structure(selector, class = c("sklearnR_column_selector", "function"))
}

#' @export
print.sklearnR_column_selector <- function(x, ...) {
  e <- environment(x)
  shown <- vapply(list(pattern = e$pattern, dtype_include = e$dtype_include,
                       dtype_exclude = e$dtype_exclude), function(v) {
    if (is.function(v)) "<function>" else paste(deparse(v), collapse = "")
  }, "")
  cat("make_column_selector(",
      paste(names(shown), shown, sep = " = ", collapse = ", "), ")\n", sep = "")
  invisible(x)
}

column_types_match <- function(X, types) {
  if (is.function(types)) types <- list(types)
  out <- rep(FALSE, ncol(X))
  for (type in types) {
    test <- if (is.function(type)) type else switch(
      type,
      numeric = , number = function(v) is.numeric(v),
      double = , float = function(v) is.double(v),
      integer = , int = function(v) is.integer(v) && !is.factor(v),
      character = , object = , string = function(v) is.character(v),
      factor = , category = function(v) is.factor(v),
      categorical = function(v) is.character(v) || is.factor(v),
      logical = , bool = function(v) is.logical(v),
      Date = function(v) inherits(v, "Date"),
      stop("Unknown column type '", type, "'", call. = FALSE))
    out <- out | vapply(X, function(v) isTRUE(test(v)), NA)
  }
  out
}

as_column_frame <- function(X) {
  if (is.data.frame(X)) return(X)
  X <- as.matrix(X)
  if (is.null(colnames(X))) colnames(X) <- paste0("x", seq_len(ncol(X)) - 1)
  as.data.frame(X, stringsAsFactors = FALSE)
}

check_column_spec <- function(transformers) {
  if (!is.list(transformers) || !length(transformers)) {
    stop("transformers must be a non-empty list", call. = FALSE)
  }
  given <- names(transformers)
  spec <- lapply(seq_along(transformers), function(i) {
    t <- transformers[[i]]
    if (!is.list(t) || !length(t) %in% 2:3) {
      stop("Each transformer must be list(name, transformer, columns)",
           call. = FALSE)
    }
    if (length(t) == 2) {
      if (is.null(given) || !nzchar(given[i])) {
        stop("Give each transformer a name: list(name, transformer, ",
             "columns), or a named list", call. = FALSE)
      }
      t <- c(list(given[i]), t)
    }
    if (!is.character(t[[1]]) || length(t[[1]]) != 1) {
      stop("Transformer names must be single strings", call. = FALSE)
    }
    check_column_step(t[[2]], t[[1]])
    t
  })
  names <- vapply(spec, `[[`, "", 1)
  if (anyDuplicated(names) || any(grepl("__", names, fixed = TRUE)) ||
      "remainder" %in% names) {
    stop("Transformer names must be unique, must not contain two ",
         "underscores and must not be 'remainder'", call. = FALSE)
  }
  spec
}

check_column_step <- function(step, name) {
  if (is.character(step)) {
    if (!step %in% c("drop", "passthrough")) {
      stop("'", name, "' must be a transformer, \"drop\" or \"passthrough\"",
           call. = FALSE)
    }
  } else if (!is.environment(step) || !is.function(step$transform)) {
    stop("'", name, "' must be a transformer, \"drop\" or \"passthrough\"",
         call. = FALSE)
  }
  invisible(step)
}

clone_step <- function(step) if (is.environment(step)) step$clone() else step

# Column positions (1-based) picked by a spec, in the order given
resolve_columns <- function(columns, X, labels) {
  if (is.function(columns)) columns <- columns(X)
  if (is.null(columns) || !length(columns)) return(integer())
  if (is.logical(columns)) {
    if (length(columns) != length(labels) || anyNA(columns)) {
      stop("A logical column selection needs one value per column",
           call. = FALSE)
    }
    return(which(columns))
  }
  if (is.character(columns)) {
    at <- match(columns, labels)
    if (anyNA(at)) {
      stop("Columns not found: ", paste(columns[is.na(at)], collapse = ", "),
           call. = FALSE)
    }
    return(at)
  }
  if (is.numeric(columns)) {
    if (any(columns != floor(columns)) || any(columns < 1) ||
        any(columns > length(labels))) {
      stop("Column positions must be whole numbers from 1 to ",
           length(labels), call. = FALSE)
    }
    return(as.integer(columns))
  }
  stop("Columns must be names, positions, a logical vector or a function",
       call. = FALSE)
}

take_columns <- function(X, at) X[, at, drop = FALSE]

# Output of one transformer as a matrix or data frame with names
step_output <- function(step, out, n) {
  if (inherits(out, "Matrix")) return(out)
  if (is.null(dim(out))) out <- matrix(out, n)
  if (!is.data.frame(out)) out <- as.matrix(out)
  out
}

step_names_out <- function(step, out, input_names) {
  if (identical(step, "passthrough")) return(input_names)
  if (is.function(step$get_feature_names_out)) {
    names <- tryCatch(step$get_feature_names_out(), error = function(e) NULL)
    if (length(names) == ncol(out)) return(as.character(names))
  }
  if (!is.null(colnames(out)) && all(nzchar(colnames(out)))) {
    return(colnames(out))
  }
  paste0(tolower(step$name %||% "transformer"), seq_len(ncol(out)) - 1)
}

new_column_transformer <- function(params) {
  obj <- structure(new.env(parent = emptyenv()),
                   class = "sklearnR_column_transformer")
  obj$name <- "ColumnTransformer"
  obj$kind <- "transformer"
  obj$classifier <- FALSE
  obj$params <- params
  obj$clone <- function() {
    p <- obj$params
    p$transformers <- lapply(p$transformers, function(t) {
      list(t[[1]], clone_step(t[[2]]), t[[3]])
    })
    p$remainder <- clone_step(p$remainder)
    new_column_transformer(p)
  }
  obj$set_params <- function(...) {
    new <- named_params(list(...))
    p <- obj$params
    p$transformers <- lapply(p$transformers, function(t) {
      list(t[[1]], clone_step(t[[2]]), t[[3]])
    })
    p$remainder <- clone_step(p$remainder)
    names <- vapply(p$transformers, `[[`, "", 1)
    own <- c("remainder", "sparse_threshold", "n_jobs", "transformer_weights",
             "verbose_feature_names_out", "transformers")
    for (key in names(new)) {
      value <- new[[key]]
      if (key %in% own) {
        p[key] <- list(value)
        if (key == "transformers") p$transformers <- check_column_spec(value)
      } else if (key %in% names) {
        i <- match(key, names)
        check_column_step(value, key)
        p$transformers[[i]][[2]] <- clone_step(value)
      } else {
        at <- regexpr("__", key, fixed = TRUE)
        step <- substr(key, 1, at - 1)
        target <- if (step == "remainder") p$remainder else
          if (step %in% names) p$transformers[[match(step, names)]][[2]]
        if (at < 1 || !is.environment(target)) {
          stop("ColumnTransformer has no parameter '", key, "'. Use ",
               "remainder, a transformer's name or name__parameter with one ",
               "of: ", paste(c(names, "remainder"), collapse = ", "),
               call. = FALSE)
        }
        do.call(target$set_params,
                stats::setNames(list(value), substring(key, at + 2)))
      }
    }
    obj$params <- p
    invisible(obj)
  }
  fit_steps <- function(X, y, refit) {
    p <- obj$params
    if (!is.character(p$remainder) && !is.environment(p$remainder)) {
      stop("remainder must be \"drop\", \"passthrough\" or a transformer",
           call. = FALSE)
    }
    check_column_step(p$remainder, "remainder")
    if (!is_flag(p$verbose_feature_names_out)) {
      stop("verbose_feature_names_out must be TRUE or FALSE", call. = FALSE)
    }
    X <- check_names(as_column_frame(X))
    labels <- names(X)
    used <- integer()
    steps <- list()
    for (t in p$transformers) {
      at <- resolve_columns(t[[3]], X, labels)
      used <- c(used, at)
      steps[[length(steps) + 1]] <- list(name = t[[1]], step = t[[2]],
                                         columns = at, given = t[[3]])
    }
    rest <- setdiff(seq_along(labels), used)
    if (length(rest) && !identical(p$remainder, "drop")) {
      steps[[length(steps) + 1]] <- list(name = "remainder",
                                         step = p$remainder, columns = rest,
                                         given = labels[rest])
    }
    blocks <- list()
    fitted <- list()
    for (s in steps) {
      step <- s$step
      if (identical(step, "drop") || !length(s$columns)) {
        fitted[[length(fitted) + 1]] <- s
        next
      }
      part <- take_columns(X, s$columns)
      if (identical(step, "passthrough")) {
        out <- part
      } else {
        step <- step$clone()
        out <- step$fit_transform(prepare_part(part), y)
      }
      out <- step_output(step, out, nrow(X))
      s$step <- step
      s$names_out <- step_names_out(step, out, labels[s$columns])
      fitted[[length(fitted) + 1]] <- s
      blocks[[s$name]] <- out
    }
    obj$fitted_ <- fitted
    obj$feature_names_in_ <- labels
    obj$n_features_in_ <- length(labels)
    obj$feature_names_out_ <- column_names_out(fitted,
                                               p$verbose_feature_names_out)
    sparse <- vapply(blocks, inherits, NA, "Matrix")
    obj$sparse_output_ <- FALSE
    if (any(sparse)) {
      nnz <- sum(vapply(blocks, function(b) {
        if (inherits(b, "Matrix")) as.numeric(Matrix::nnzero(b)) else
          as.numeric(prod(dim(b)))
      }, 0))
      total <- sum(vapply(blocks, function(b) as.numeric(prod(dim(b))), 0))
      obj$sparse_output_ <- nnz / total < p$sparse_threshold
    }
    combine_blocks(blocks, fitted, p$transformer_weights,
                   obj$feature_names_out_, nrow(X), obj$sparse_output_)
  }
  obj$fit_transform <- function(X, y = NULL) {
    out <- fit_steps(X, y)
    fitted <- obj$fitted_
    obj$transformers_ <- lapply(fitted, function(s) {
      list(s$name, s$step, s$given)
    })
    obj$named_transformers_ <- stats::setNames(lapply(fitted, `[[`, "step"),
                                               vapply(fitted, `[[`, "",
                                                      "name"))
    widths <- vapply(fitted, function(s) length(s$names_out), 0)
    ends <- cumsum(widths)
    obj$output_indices_ <- stats::setNames(lapply(seq_along(fitted), function(i) {
      as.integer(seq_len(widths[i]) + ends[i] - widths[i])
    }), vapply(fitted, `[[`, "", "name"))
    if (!"remainder" %in% names(obj$output_indices_)) {
      obj$output_indices_$remainder <- integer()
    }
    out
  }
  obj$fit <- function(X, y = NULL) {
    obj$fit_transform(X, y)
    invisible(obj)
  }
  obj$transform <- function(X) {
    if (is.null(obj$fitted_)) stop("Call fit first", call. = FALSE)
    X <- check_names(as_column_frame(X))
    labels <- obj$feature_names_in_
    if (!all(labels %in% names(X))) {
      if (ncol(X) == length(labels) && is.null(names(X))) {
        names(X) <- labels
      } else {
        stop("Columns missing at transform: ",
             paste(setdiff(labels, names(X)), collapse = ", "), call. = FALSE)
      }
    }
    X <- X[, labels, drop = FALSE]
    blocks <- list()
    for (s in obj$fitted_) {
      if (identical(s$step, "drop") || !length(s$columns)) next
      part <- take_columns(X, s$columns)
      out <- if (identical(s$step, "passthrough")) part else
        s$step$transform(prepare_part(part))
      blocks[[s$name]] <- step_output(s$step, out, nrow(X))
    }
    combine_blocks(blocks, obj$fitted_, obj$params$transformer_weights,
                   obj$feature_names_out_, nrow(X), obj$sparse_output_)
  }
  obj$get_feature_names_out <- function(input_features = NULL) {
    if (is.null(obj$feature_names_out_)) stop("Call fit first", call. = FALSE)
    obj$feature_names_out_
  }
  obj
}

# A part with only numeric columns goes to its transformer as a matrix, as a
# NumPy array would; mixed parts stay data frames
prepare_part <- function(part) {
  if (all(vapply(part, is.numeric, NA))) {
    m <- as.matrix(part)
    rownames(m) <- NULL
    return(m)
  }
  part
}

column_names_out <- function(fitted, verbose) {
  keep <- Filter(function(s) !is.null(s$names_out), fitted)
  if (verbose) {
    out <- unlist(lapply(keep, function(s) paste(s$name, s$names_out,
                                                 sep = "__")))
  } else {
    out <- unlist(lapply(keep, `[[`, "names_out"))
    if (anyDuplicated(out)) {
      stop("Output feature names are not unique: ",
           paste(unique(out[duplicated(out)]), collapse = ", "),
           ". Use verbose_feature_names_out = TRUE", call. = FALSE)
    }
  }
  as.character(out)
}

combine_blocks <- function(blocks, fitted, weights, names_out, n,
                           sparse = FALSE) {
  if (!is.null(weights)) {
    for (key in intersect(names(weights), names(blocks))) {
      b <- blocks[[key]]
      if (is.data.frame(b)) b[] <- lapply(b, function(v) v * weights[[key]])
      else b <- b * weights[[key]]
      blocks[[key]] <- b
    }
  }
  if (!length(blocks)) {
    return(matrix(numeric(), n, 0))
  }
  if (sparse) {
    parts <- lapply(blocks, function(b) {
      if (inherits(b, "Matrix")) b else
        Matrix::Matrix(unname(as.matrix(b)) + 0, sparse = TRUE)
    })
    out <- methods::as(do.call(cbind, parts), "generalMatrix")
    out <- methods::as(out, "CsparseMatrix")
    dimnames(out) <- list(NULL, names_out)
    return(out)
  }
  blocks <- lapply(blocks, function(b) {
    if (inherits(b, "Matrix")) as.matrix(b) else b
  })
  numeric_block <- function(b) {
    if (is.data.frame(b)) all(vapply(b, function(v) {
      is.numeric(v) || is.logical(v)
    }, NA)) else is.numeric(b) || is.logical(b)
  }
  if (all(vapply(blocks, numeric_block, NA))) {
    out <- do.call(cbind, lapply(blocks, function(b) {
      m <- if (is.data.frame(b)) as.matrix(b) else b
      storage.mode(m) <- "double"
      unname(m)
    }))
    colnames(out) <- names_out
    return(out)
  }
  cols <- unlist(lapply(blocks, function(b) {
    lapply(seq_len(ncol(b)), function(j) if (is.data.frame(b)) b[[j]] else b[, j])
  }), recursive = FALSE)
  structure(stats::setNames(cols, names_out), class = "data.frame",
            row.names = seq_len(n))
}

#' @export
print.sklearnR_column_transformer <- function(x, ...) {
  cat("ColumnTransformer with", length(x$params$transformers),
      "transformers\n")
  for (t in x$params$transformers) {
    shown <- if (is.character(t[[2]])) t[[2]] else param_label(t[[2]])
    cols <- if (is.function(t[[3]])) "<selector>" else
      paste(t[[3]], collapse = ", ")
    cat("  ", t[[1]], ": ", shown, " on ", cols, "\n", sep = "")
  }
  rem <- x$params$remainder
  cat("  remainder: ", if (is.character(rem)) rem else param_label(rem), "\n",
      sep = "")
  invisible(x)
}
