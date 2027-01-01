# Distributions for a random search

Ranges to draw candidates from in
[RandomizedSearchCV](https://rprodigest.github.io/sklearnR/reference/RandomizedSearchCV.md),
as in `scipy.stats`.

## Usage

``` r
loguniform(a, b)

uniform(loc = 0, scale = 1)

randint(low, high)
```

## Arguments

- a, b:

  Ends of the range, above zero.

- loc, scale:

  Start and width of the range.

- low, high:

  Whole numbers; `high` itself is not drawn.

## Value

A distribution.

## Details

`loguniform(a, b)` draws from `a` to `b`, evenly on a log scale;
`uniform(loc, scale)` from `loc` to `loc + scale`; and
`randint(low, high)` a whole number from `low` to `high - 1`.

## Examples

``` r
loguniform(0.001, 1000)
#> loguniform(0.001, 1000)
randint(1, 11)
#> randint(1, 11)
```
