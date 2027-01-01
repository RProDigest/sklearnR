#' Fill in missing values
#'
#' Replaces missing values column by column with a statistic learned from the
#' training data, following `sklearn.impute.SimpleImputer`. Both `NA` and `NaN`
#' count as missing.
#'
#' @section Construction:
#' `SimpleImputer$new(strategy = "mean", fill_value = NULL,
#' add_indicator = FALSE, keep_empty_features = FALSE)`
#'
#' * `strategy`: `"mean"` or `"median"` for numeric columns, `"most_frequent"` or
#'   `"constant"` for numeric or text columns. Ties for the most frequent value
#'   go to the smallest.
#' * `fill_value`: replacement for `strategy = "constant"`. By default 0 in
#'   numeric columns and `"missing_value"` in text columns.
#' * `add_indicator`: append a 0/1 column, named `missingindicator_<feature>`,
#'   for each feature that had missing values during fitting.
#' * `keep_empty_features`: a feature with no observed training values is
#'   dropped with a warning, unless this is `TRUE`. It is then filled with 0,
#'   `"missing_value"` or `fill_value`.
#'
#' @section Methods:
#' `$fit(X)`, `$transform(X)`, `$fit_transform(X)`, `$get_feature_names_out()`,
#' `$set_params(...)`, `$clone()` and, with `add_indicator = TRUE`,
#' `$inverse_transform(X)`, which puts the missing values back. The result is a
#' numeric matrix, or a data frame if any column holds text. Factors are
#' returned as text.
#'
#' @section Fitted attributes:
#' `statistics_` (the replacement for each feature, `NA` for dropped ones; a list
#' when features differ in type), `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' X <- airquality[c("Ozone", "Solar.R", "Wind")]
#' imputer <- SimpleImputer$new(strategy = "median")
#' head(imputer$fit_transform(X))
#' imputer$statistics_
#'
#' pets <- data.frame(pet = c("cat", NA, "dog", "cat"))
#' SimpleImputer$new(strategy = "most_frequent")$fit_transform(pets)
SimpleImputer <- list(new = function(strategy = "mean", fill_value = NULL,
                                     add_indicator = FALSE,
                                     keep_empty_features = FALSE) {
  new_estimator(
    "SimpleImputer", "transformer",
    list(strategy = strategy, fill_value = fill_value,
         add_indicator = add_indicator,
         keep_empty_features = keep_empty_features),
    input = raw_features,
    fit = function(X, y, params) {
      strategies <- c("mean", "median", "most_frequent", "constant")
      if (!is.character(params$strategy) || length(params$strategy) != 1 ||
          !params$strategy %in% strategies) {
        stop("strategy must be one of: ", paste(strategies, collapse = ", "),
             call. = FALSE)
      }
      stopifnot(is_flag(params$add_indicator),
                is_flag(params$keep_empty_features))
      columns <- lapply(split_columns(X), check_imputable)
      statistics <- lapply(columns, impute_statistic, params = params)
      names(statistics) <- colnames(X)
      text <- vapply(columns, is.character, NA)
      if (length(unique(text)) == 1) statistics <- unlist(statistics)
      list(
        statistics_ = statistics, text_ = text,
        indicator_ = which(params$add_indicator & vapply(columns, anyNA, NA))
      )
    },
    transform = function(self, X) {
      columns <- lapply(split_columns(X), check_imputable)
      empty <- vapply(columns, function(v) all(is.na(v)), NA)
      if (any(vapply(columns, is.character, NA) != self$text_ & !empty)) {
        stop("A feature changed between numeric and text", call. = FALSE)
      }
      # a column with nothing in it can arrive with either type
      columns[empty] <- lapply(self$text_[empty], function(text) {
        rep(if (text) NA_character_ else NA_real_, nrow(X))
      })
      labels <- feature_labels(X)
      missing <- lapply(columns, is.na)
      for (j in seq_along(columns)) {
        columns[[j]][missing[[j]]] <- self$statistics_[[j]]
      }
      keep <- !vapply(self$statistics_, is.na, NA)
      if (!all(keep)) {
        warning("Skipping features without any observed values: ",
                paste(labels[!keep], collapse = ", "), call. = FALSE)
      }
      flags <- lapply(missing[self$indicator_], as.numeric)
      if (length(flags)) {
        names <- c(labels[keep],
                   paste0("missingindicator_", labels[self$indicator_]))
      } else {
        names <- colnames(X)[keep]
      }
      bind_columns(c(columns[keep], flags), names, X)
    },
    extra = function(obj, check) {
      kept <- function() which(!vapply(obj$statistics_, is.na, NA))
      set_names_out(obj, function(names) {
        flagged <- names[obj$indicator_]
        c(names[kept()], if (length(flagged)) {
          paste0("missingindicator_", flagged)
        })
      })
      obj$inverse_transform <- function(X) {
        force(X)                       # which may fit this very object
        need_fit(obj)
        if (!obj$params$add_indicator) {
          stop("inverse_transform needs add_indicator = TRUE", call. = FALSE)
        }
        X <- as_rows(X)
        kept <- kept()
        flagged <- obj$indicator_
        if (ncol(X) != length(kept) + length(flagged)) {
          stop("X must have ", length(kept) + length(flagged), " columns, not ",
               ncol(X), call. = FALSE)
        }
        given <- split_columns(X)
        out <- lapply(obj$text_, function(text) {
          rep(if (text) NA_character_ else NA_real_, nrow(X))
        })
        out[kept] <- given[seq_along(kept)]
        for (i in seq_along(flagged)) {
          out[[flagged[i]]][given[[length(kept) + i]] != 0] <- NA
        }
        bind_columns(out, obj$feature_names_in_, X)
      }
    }
  )
})

split_columns <- function(X) {
  lapply(seq_len(ncol(X)), function(j) {
    v <- if (is.data.frame(X)) X[[j]] else X[, j]
    if (is.factor(v)) as.character(v) else unname(v)
  })
}

# scikit-learn calls the columns of unnamed input x0, x1, ...
feature_labels <- function(X) {
  if (is.null(colnames(X))) paste0("x", seq_len(ncol(X)) - 1) else colnames(X)
}

check_imputable <- function(v) {
  if (is.logical(v)) v <- as.numeric(v)
  if (!is.character(v) && !is.numeric(v)) {
    stop("Features must be numeric or text", call. = FALSE)
  }
  if (is.numeric(v) && any(is.infinite(v))) {
    stop("Features must not contain infinite values", call. = FALSE)
  }
  v
}

impute_statistic <- function(v, params) {
  text <- is.character(v)
  strategy <- params$strategy
  if (text && strategy %in% c("mean", "median")) {
    stop("strategy = \"", strategy, "\" needs numeric features; use ",
         "\"most_frequent\" or \"constant\" for text", call. = FALSE)
  }
  fill <- if (text) "missing_value" else 0
  if (strategy == "constant" && !is.null(params$fill_value)) {
    given <- params$fill_value
    if (length(given) != 1 || is.na(given) || is.character(given) != text ||
        !(text || is.numeric(given))) {
      stop("fill_value must be a single value of the same type as every ",
           "feature", call. = FALSE)
    }
    fill <- given
  }
  seen <- v[!is.na(v)]
  if (!length(seen)) {
    if (params$keep_empty_features) return(fill)
    return(if (text) NA_character_ else NA_real_)
  }
  switch(strategy,
    mean = mean(seen),
    median = stats::median(seen),
    most_frequent = {
      values <- class_labels(seen)
      values[which.max(tabulate(match(seen, values)))]
    },
    constant = fill
  )
}

# Numeric columns give a matrix, anything else a data frame
bind_columns <- function(columns, names, X) {
  rows <- if (is.data.frame(X)) attr(X, "row.names") else rownames(X)
  if (all(vapply(columns, is.numeric, NA))) {
    out <- matrix(as.numeric(unlist(columns)), nrow(X), length(columns))
    dimnames(out) <- list(if (is.character(rows)) rows, names)
    return(out)
  }
  if (is.null(names)) names <- paste0("x", seq_along(columns) - 1)
  structure(stats::setNames(columns, names), class = "data.frame",
            row.names = if (is.null(rows)) seq_len(nrow(X)) else rows)
}
