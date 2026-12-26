# Input validation -----------------------------------------------------------

# A matrix or plain data frame whose rows can be subset, contents unchecked
as_rows <- function(X) {
  if (is.data.frame(X)) as.data.frame(X) else as.matrix(X)
}

check_names <- function(X) {
  if (!length(X)) stop("X is empty", call. = FALSE)
  if (anyDuplicated(colnames(X))) {
    stop("Feature names must be unique", call. = FALSE)
  }
  X
}

# Input for estimators that handle missing values or text themselves
raw_features <- function(X) check_names(as_rows(X))

# Input for numeric estimators
features <- function(X) {
  X <- as.matrix(X)
  if (!is.numeric(X) || !length(X) || any(!is.finite(X)) ||
      anyDuplicated(colnames(X))) {
    stop("Supply complete numeric features with unique names", call. = FALSE)
  }
  X
}

check_target <- function(X, y) {
  if (!is.atomic(y) || !is.null(dim(y)) || length(y) != nrow(X) || anyNA(y)) {
    stop("Expected one complete target per row", call. = FALSE)
  }
}

check_numeric_target <- function(y) {
  if (!is.numeric(y) || any(!is.finite(y))) {
    stop("Expected a finite numeric response", call. = FALSE)
  }
}

is_flag <- function(x) is.logical(x) && length(x) == 1 && !is.na(x)

is_count <- function(x) {
  is.numeric(x) && length(x) == 1 && is.finite(x) && x >= 1 && x == floor(x)
}

# Class labels in the order NumPy sorts them: numeric by value, text by code
# point rather than by locale. Factors keep their level order.
class_labels <- function(y) {
  if (is.factor(y)) return(levels(droplevels(y)))
  sort(unique(y), method = "radix")
}

# Random numbers --------------------------------------------------------------

get_seed <- function() get0(".Random.seed", envir = globalenv(), inherits = FALSE)

restore_seed <- function(old) {
  if (is.null(old)) {
    if (!is.null(get_seed())) rm(".Random.seed", envir = globalenv())
  } else {
    assign(".Random.seed", old, envir = globalenv())
  }
}

# Evaluate `expr` under `seed` without disturbing the caller's random stream
with_seed <- function(seed, expr) {
  if (is.null(seed)) return(force(expr))
  old <- get_seed()
  on.exit(restore_seed(old))
  set.seed(seed)
  force(expr)
}
