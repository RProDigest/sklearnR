# scikit-learn results written by data-raw/sklearn_reference.py
reference_table <- utils::read.csv(test_path("fixtures", "sklearn.csv"))

ref <- function(name) {
  rows <- reference_table[reference_table$name == name, ]
  stopifnot(nrow(rows) > 0)
  out <- matrix(NA_real_, max(rows$row), max(rows$col))
  out[cbind(rows$row, rows$col)] <- rows$value
  if (ncol(out) == 1) drop(out) else out
}

expect_ref <- function(object, name, tolerance = 1e-8) {
  if (is.matrix(object)) object <- unname(object) else object <- as.vector(object)
  attributes(object) <- attributes(object)["dim"]
  expected <- ref(name)
  if (is.matrix(object) && !is.matrix(expected)) {
    expected <- matrix(expected, nrow(object), ncol(object))
  }
  expect_identical(dim(object), dim(expected))
  expect_lt(max(abs(object - expected)), tolerance)
}

flowers <- as.matrix(iris[, 1:4])
species <- iris$Species
cars <- as.matrix(mtcars[, -1])
rownames(cars) <- NULL
mpg <- mtcars$mpg
