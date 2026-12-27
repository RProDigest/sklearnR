# Univariate scores for feature selection

Test statistics that score each feature on its own against the target,
as the functions of the same names in `sklearn.feature_selection` do.
They are the usual `score_func` of
[SelectKBest](https://rprodigest.github.io/sklearnR/reference/univariate_selection.md)
and the other univariate selectors.

## Usage

``` r
f_oneway(...)

f_classif(X, y)

chi2(X, y)

r_regression(X, y, center = TRUE, force_finite = TRUE)

f_regression(X, y, center = TRUE, force_finite = TRUE)
```

## Arguments

- ...:

  For `f_oneway()`, two or more groups: numeric vectors, or matrices
  with the same columns.

- X:

  Numeric matrix or data frame of features.

- y:

  Target with one value per row: classes for `f_classif()` and `chi2()`,
  numbers for `f_regression()` and `r_regression()`.

- center:

  Whether to centre `X` and `y` first. Without centring, the statistic
  describes a regression through the origin and the F test has `n - 1`
  degrees of freedom.

- force_finite:

  Whether to replace undefined and infinite values, as described above.

## Value

`r_regression()` returns a vector of correlations named by feature. The
others return a list of two vectors named by feature, scikit-learn's
pair: `f_statistic` and `p_values`, or for `chi2()`, `chi2` and
`p_values`.

## Details

- `f_classif()`: the one-way ANOVA F statistic of each feature across
  the classes of `y`, with its p-value.

- `f_oneway()`: the same test for groups of samples given one by one.

- `r_regression()`: Pearson's correlation of each feature with a numeric
  `y`.

- `f_regression()`: the F statistic of the simple regression of `y` on
  each feature, \\F = r^2 / (1 - r^2) \times (n - 2)\\, with its
  p-value.

- `chi2()`: the chi-squared statistic between each non-negative feature
  (such as counts or frequencies) and the classes of `y`, with its
  p-value.

A constant feature has an undefined F statistic. `f_classif()` and
`f_oneway()` return `NaN` for it, with a warning when some other feature
is also uninformative; `f_regression()` and `r_regression()` replace
undefined values as scikit-learn does when `force_finite = TRUE`: a
correlation or F of 0 and a p-value of 1 for a constant feature or
target, and the largest double instead of an infinite F for a perfectly
correlated one.

## See also

[`mutual_info_classif()`](https://rprodigest.github.io/sklearnR/reference/mutual_info.md)
for a score that also catches non-linear dependence.

## Examples

``` r
f_classif(iris[1:4], iris$Species)
#> $f_statistic
#> Sepal.Length  Sepal.Width Petal.Length  Petal.Width 
#>    119.26450     49.16004   1180.16118    960.00715 
#> 
#> $p_values
#> Sepal.Length  Sepal.Width Petal.Length  Petal.Width 
#> 1.669669e-31 4.492017e-17 2.856777e-91 4.169446e-85 
#> 
f_regression(mtcars[-1], mtcars$mpg)$p_values
#>          cyl         disp           hp         drat           wt         qsec 
#> 6.112687e-10 9.380327e-10 1.787835e-07 1.776240e-05 1.293959e-10 1.708199e-02 
#>           vs           am         gear         carb 
#> 3.415937e-05 2.850207e-04 5.400948e-03 1.084446e-03 
r_regression(mtcars[c("wt", "hp")], mtcars$mpg)
#>         wt         hp 
#> -0.8676594 -0.7761684 
chi2(mtcars[c("cyl", "gear", "carb")], mtcars$am)
#> $chi2
#>        cyl       gear       carb 
#> 4.36437247 2.88547314 0.09518668 
#> 
#> $p_values
#>        cyl       gear       carb 
#> 0.03669800 0.08938175 0.75768410 
#> 
f_oneway(iris$Sepal.Width[1:50], iris$Sepal.Width[51:100])
#> $f_statistic
#> [1] 89.39657
#> 
#> $p_values
#> [1] 1.84526e-15
#> 
```
