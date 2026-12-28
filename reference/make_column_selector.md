# Select data frame columns by name pattern or type

Follows `sklearn.compose.make_column_selector`: returns a function that,
given a data frame, gives the names of the columns that match. Pass it
as the columns of a
[ColumnTransformer](https://rprodigest.github.io/sklearnR/reference/ColumnTransformer.md).

## Usage

``` r
make_column_selector(
  pattern = NULL,
  dtype_include = NULL,
  dtype_exclude = NULL
)
```

## Arguments

- pattern:

  A regular expression the column names must match.

- dtype_include, dtype_exclude:

  Column types to keep or leave out: `"numeric"` (also `"number"`),
  `"double"`, `"integer"`, `"character"` (also `"object"`), `"factor"`
  (also `"category"`), `"categorical"` (character or factor),
  `"logical"` (also `"bool"`) or `"Date"`, or a predicate function of
  the column.

## Value

A function of a data frame or matrix returning column names.

## Examples

``` r
pick <- make_column_selector(dtype_include = "numeric")
pick(iris)
#> [1] "Sepal.Length" "Sepal.Width"  "Petal.Length" "Petal.Width" 
make_column_selector(pattern = "^Petal")(iris)
#> [1] "Petal.Length" "Petal.Width" 
```
