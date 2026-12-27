# scikit-learn results written by data-raw/sklearn_reference.py,
# data-raw/sklearn_reference_models.py
# and the data-raw/sklearn_reference_*.py scripts added since; every
# fixtures/sklearn*.csv file is read.
reference_table <- do.call(rbind, lapply(
  sort(list.files(test_path("fixtures"), "^sklearn.*[.]csv$", full.names = TRUE)),
  utils::read.csv))
stopifnot(!anyDuplicated(reference_table[c("name", "row", "col")]))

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

rownames(flowers) <- NULL
wt_hp <- cars[, c("wt", "hp")]
scaled_cars <- sweep(sweep(cars, 2, colMeans(cars)), 2,
                     apply(cars, 2, function(v) sqrt(mean((v - mean(v))^2))),
                     "/")
query <- flowers[seq(1, 150, 7), ] + 0.013
versicolor_virginica <- 51:150

# TRUE when two labellings make the same partition, whatever the numbers
same_partition <- function(a, b) {
  t <- table(a, b) > 0
  all(rowSums(t) == 1) && all(colSums(t) == 1)
}
