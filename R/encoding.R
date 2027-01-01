#' Encode categories as 0/1 columns
#'
#' Replaces every column with one indicator column per category, following
#' `sklearn.preprocessing.OneHotEncoder`. The result is always a dense matrix.
#'
#' All columns are encoded, numeric ones included, so pass only the categorical
#' features. Categories are sorted; factors keep their level order. Missing
#' values form a category of their own, placed last.
#'
#' @section Construction:
#' `OneHotEncoder$new(categories = "auto", drop = NULL,
#' handle_unknown = "error")`
#'
#' * `categories`: `"auto"` learns them from the training data. Otherwise a list
#'   with one vector per column, in the order you want.
#' * `drop`: `NULL` keeps every category, `"first"` drops the first of each
#'   feature, and `"if_binary"` drops the first only for two-category features.
#'   Dropping avoids collinear columns in unpenalised linear models.
#' * `handle_unknown`: `"error"` stops at a category not seen in training.
#'   `"ignore"` encodes it as all zeros, which cross-validation needs when a rare
#'   category can be missing from a training fold.
#'
#' @section Methods:
#' `$fit(X)`, `$transform(X)`, `$fit_transform(X)`, `$inverse_transform(X)`,
#' `$get_feature_names_out()`, `$set_params(...)` and `$clone()`.
#'
#' `$inverse_transform(X)` turns 0/1 columns back into categories. A row of
#' zeros is the dropped category; without one it is `NA` with
#' `handle_unknown = "ignore"` and an error otherwise.
#'
#' Output columns are named `<feature>_<category>`. As in scikit-learn, unnamed
#' features are called `x0`, `x1` and so on, and the missing category `nan`.
#'
#' @section Fitted attributes:
#' `categories_` (a list with one vector per feature), `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' X <- data.frame(vendor = c("A", "B", "C", "A"), band = c(800, 1800, 800, 800))
#' encoder <- OneHotEncoder$new(handle_unknown = "ignore")$fit(X)
#' encoder$transform(X)
#' encoder$transform(data.frame(vendor = "D", band = 800))
OneHotEncoder <- list(new = function(categories = "auto", drop = NULL,
                                     handle_unknown = "error") {
  new_estimator(
    "OneHotEncoder", "transformer",
    list(categories = categories, drop = drop, handle_unknown = handle_unknown),
    input = raw_features,
    fit = function(X, y, params) {
      if (!is.null(params$drop) && !identical(params$drop, "first") &&
          !identical(params$drop, "if_binary")) {
        stop("drop must be NULL, \"first\" or \"if_binary\"", call. = FALSE)
      }
      if (!identical(params$handle_unknown, "error") &&
          !identical(params$handle_unknown, "ignore")) {
        stop("handle_unknown must be \"error\" or \"ignore\"", call. = FALSE)
      }
      labels <- feature_labels(X)
      if (identical(params$categories, "auto")) {
        categories <- lapply(seq_len(ncol(X)), function(j) {
          v <- if (is.data.frame(X)) X[[j]] else X[, j]
          if (!is.atomic(v)) stop("Features must be vectors", call. = FALSE)
          c(class_labels(v), if (anyNA(v)) NA)
        })
      } else {
        categories <- params$categories
        if (!is.list(categories) || length(categories) != ncol(X) ||
            any(vapply(categories, anyDuplicated, 0) > 0)) {
          stop("categories must be \"auto\" or a list with one vector of ",
               "distinct values per column", call. = FALSE)
        }
        categories <- lapply(categories, function(v) {
          if (is.factor(v)) as.character(v) else v
        })
        if (params$handle_unknown == "error") {
          encode_columns(X, categories, labels, "error")
        }
      }
      dropped <- vapply(categories, function(v) {
        identical(params$drop, "first") ||
          (identical(params$drop, "if_binary") && length(v) == 2)
      }, NA)
      list(categories_ = stats::setNames(categories, labels),
           dropped_ = dropped)
    },
    transform = function(self, X) {
      labels <- names(self$categories_)
      codes <- encode_columns(X, self$categories_, labels,
                              self$params$handle_unknown)
      unknown <- vapply(codes, anyNA, NA)
      if (any(unknown) && !is.null(self$params$drop)) {
        warning("Unknown categories encoded as all zeros, the same as the ",
                "dropped category, in: ",
                paste(labels[unknown], collapse = ", "), call. = FALSE)
      }
      blocks <- lapply(seq_along(codes), function(j) {
        values <- self$categories_[[j]]
        block <- matrix(0, nrow(X), length(values))
        known <- which(!is.na(codes[[j]]))
        block[cbind(known, codes[[j]][known])] <- 1
        colnames(block) <- category_names(labels[j], values)
        if (self$dropped_[j]) block[, -1, drop = FALSE] else block
      })
      do.call(cbind, blocks)
    },
    extra = function(obj, check) {
      set_names_out(obj, function(names) {
        unlist(lapply(seq_along(names), function(j) {
          out <- category_names(names[j], obj$categories_[[j]])
          if (obj$dropped_[j]) out[-1] else out
        }))
      })
      obj$inverse_transform <- function(X) {
        force(X)                       # which may fit this very object
        need_fit(obj)
        X <- transformed_rows(X, sum(lengths(obj$categories_) - obj$dropped_))
        bind_columns(decode_columns(obj, X), obj$feature_names_in_, X)
      }
    }
  )
})

category_names <- function(label, values) {
  text <- as.character(values)
  text[is.na(values)] <- "nan"
  paste(rep(label, length(values)), text, sep = "_", recycle0 = TRUE)
}

# The categories behind each feature's 0/1 columns
decode_columns <- function(self, X) {
  before <- 0
  lapply(seq_along(self$categories_), function(j) {
    values <- self$categories_[[j]]
    dropped <- self$dropped_[j]
    shown <- if (dropped) values[-1] else values
    block <- X[, before + seq_along(shown), drop = FALSE]
    before <<- before + length(shown)
    if (!length(shown)) return(rep(values, length.out = nrow(X)))
    out <- shown[max.col(block, ties.method = "first")]
    zero <- rowSums(block) == 0
    if (any(zero)) {
      if (!dropped && self$params$handle_unknown == "error") {
        stop("Rows ", paste(which(zero), collapse = ", "), " cannot be ",
             "inverted, because they hold no category of ",
             names(self$categories_)[j], call. = FALSE)
      }
      # all zeros is the dropped category or, without one, an unknown value
      out[zero] <- if (dropped) values[1] else NA
    }
    out
  })
}

# Position of every value among its feature's categories, NA when unknown
encode_columns <- function(X, categories, labels, handle_unknown) {
  columns <- split_columns(X)
  lapply(seq_along(columns), function(j) {
    v <- columns[[j]]
    v[is.na(v)] <- NA                  # NaN and NA are the same category
    code <- match(v, categories[[j]])
    if (handle_unknown == "error" && anyNA(code)) {
      stop("Unknown categories in ", labels[j], ": ",
           paste(unique(v[is.na(code)]), collapse = ", "), call. = FALSE)
    }
    code
  })
}
