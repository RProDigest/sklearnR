air <- airquality[c("Ozone", "Solar.R", "Wind")]

test_that("SimpleImputer matches scikit-learn", {
  for (strategy in c("mean", "median", "most_frequent", "constant")) {
    imputer <- SimpleImputer$new(strategy, add_indicator = TRUE)
    expect_ref(imputer$fit_transform(air), paste0("impute_", strategy))
    expect_ref(imputer$statistics_, paste0("impute_", strategy, "_statistics"))
  }
  expect_identical(colnames(imputer$transform(air)),
                   c(names(air), "missingindicator_Ozone",
                     "missingindicator_Solar.R"))
})

test_that("features without observed values are dropped or kept", {
  gap <- cbind(c(1, 2, 2), NA, c(NaN, 3, 5))
  later <- rbind(c(NA, 7, 1), c(4, NA, NA))
  drop <- SimpleImputer$new(add_indicator = TRUE)$fit(gap)
  expect_warning(z <- drop$transform(later), "without any observed values: x1")
  expect_ref(z, "impute_empty_False")
  keep <- SimpleImputer$new(add_indicator = TRUE, keep_empty_features = TRUE)
  expect_ref(keep$fit(gap)$transform(later), "impute_empty_True")
})

test_that("text and mixed columns are imputed by type", {
  X <- data.frame(vendor = factor(c("b", NA, "a", "a", "b")),
                  band = c(NA, 10, 9, 9, 10))
  common <- SimpleImputer$new("most_frequent")
  z <- common$fit_transform(X)
  expect_s3_class(z, "data.frame")
  expect_identical(z$vendor, c("b", "a", "a", "a", "b"))
  expect_identical(z$band, c(9, 10, 9, 9, 10))
  expect_identical(common$statistics_, list(vendor = "a", band = 9))
  z <- SimpleImputer$new("constant")$fit_transform(X)
  expect_identical(z$vendor[2], "missing_value")
  expect_identical(z$band[1], 0)
  text <- matrix(c("a", NA), 2)
  expect_identical(SimpleImputer$new("constant", "?")$fit_transform(text)[[1]],
                   c("a", "?"))
  # an all-missing column may arrive as logical, whatever it was in training
  blank <- data.frame(vendor = NA, band = NA_character_)
  expect_identical(as.list(common$transform(blank)), common$statistics_)
})

test_that("SimpleImputer rejects bad settings and input", {
  text <- data.frame(a = c("x", NA))
  expect_error(SimpleImputer$new("mode")$fit(air), "strategy must be")
  expect_error(SimpleImputer$new()$fit(text), "needs numeric")
  expect_error(SimpleImputer$new("constant", 0)$fit(text), "fill_value")
  expect_error(SimpleImputer$new()$fit(cbind(c(1, Inf))), "infinite")
  m <- SimpleImputer$new("most_frequent")$fit(text)
  expect_error(m$transform(data.frame(a = 1)), "changed between")
})
