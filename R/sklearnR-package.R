#' sklearnR: scikit-learn style estimators and pipelines in native R
#'
#' The estimator workflow of Python's scikit-learn without a Python
#' installation: construct with `$new()`, then `$fit()`, `$transform()`,
#' `$predict()` and `$score()`. Results are tested against saved scikit-learn
#' output; see `vignette("parity", package = "sklearnR")`.
#'
#' Estimators are mutable: `$fit()` changes the object it is called on. Use
#' `$clone()` for a fresh, unfitted copy with the same settings.
#'
#' @keywords internal
#' @useDynLib sklearnR, .registration = TRUE
#' @importFrom Rcpp sourceCpp
"_PACKAGE"


utils::globalVariables(".data")
