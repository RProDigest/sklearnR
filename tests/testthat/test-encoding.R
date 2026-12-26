table <- data.frame(
  a = strsplit("bbacbbabcbbabcabbbcabba", "")[[1]],
  n = rep_len(c(10, 9), 23)
)
table$a[c(4, 10)] <- NA

test_that("OneHotEncoder matches scikit-learn", {
  new <- OneHotEncoder$new
  expect_ref(new()$fit_transform(table), "onehot_None")
  expect_ref(new(drop = "first")$fit_transform(table), "onehot_first")
  expect_ref(new(drop = "if_binary")$fit_transform(table), "onehot_if_binary")
  m <- new(handle_unknown = "ignore")$fit(table)
  odd <- data.frame(a = c("z", "a"), n = c(9, 8))
  expect_ref(m$transform(odd), "onehot_unknown")
})

test_that("categories and names follow scikit-learn", {
  m <- OneHotEncoder$new()$fit(table)
  expect_identical(m$categories_, list(a = c("a", "b", "c", NA), n = c(9, 10)))
  expect_identical(colnames(m$transform(table)),
                   c("a_a", "a_b", "a_c", "a_nan", "n_9", "n_10"))
  expect_identical(colnames(OneHotEncoder$new()$fit_transform(cbind(c("b", "B")))),
                   c("x0_B", "x0_b"))
  size <- data.frame(size = factor(c("S", "L"), levels = c("S", "M", "L")))
  expect_identical(OneHotEncoder$new()$fit(size)$categories_$size, c("S", "L"))
  expect_identical(
    colnames(OneHotEncoder$new(list(c("S", "M", "L")))$fit_transform(size)),
    c("size_S", "size_M", "size_L")
  )
})

test_that("unknown categories are reported", {
  m <- OneHotEncoder$new()$fit(table)
  expect_error(m$transform(data.frame(a = "z", n = 9)),
               "Unknown categories in a: z")
  expect_error(OneHotEncoder$new(list("a", 9))$fit(table), "Unknown categories")
  m <- OneHotEncoder$new(drop = "first", handle_unknown = "ignore")$fit(table)
  expect_warning(z <- m$transform(data.frame(a = "z", n = 9)), "all zeros")
  expect_true(all(z == 0))
})

test_that("NA and NaN are the same category", {
  z <- OneHotEncoder$new()$fit_transform(cbind(c(1, NA, NaN)))
  expect_identical(unname(z), cbind(c(1, 0, 0), c(0, 1, 1)))
})

test_that("OneHotEncoder rejects bad settings", {
  expect_error(OneHotEncoder$new(drop = "last")$fit(table), "drop must be")
  expect_error(OneHotEncoder$new(handle_unknown = "warn")$fit(table),
               "handle_unknown")
  expect_error(OneHotEncoder$new(list("a"))$fit(table), "categories must be")
})
