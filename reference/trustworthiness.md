# Trustworthiness of an embedding

How well an embedding keeps local structure, following
`sklearn.manifold.trustworthiness`: each row's `n_neighbors` nearest
rows in the embedding are penalised by how far down they rank among its
neighbours in the original space. The result is 1 when no embedded
neighbour is an intruder and falls towards 0 as intruders rank further
away. Ties in distance are broken by row order.

## Usage

``` r
trustworthiness(X, X_embedded, n_neighbors = 5, metric = "euclidean")
```

## Arguments

- X:

  The original data, or a square distance matrix with
  `metric = "precomputed"`.

- X_embedded:

  The embedded rows, in the same order.

- n_neighbors:

  Neighbours considered; less than half the rows.

- metric:

  Distance in the original space: `"euclidean"`, `"manhattan"`,
  `"chebyshev"`, `"cosine"`, `"sqeuclidean"`, `"minkowski"` (power 2) or
  `"precomputed"`. The embedding always uses Euclidean distance.

## Value

A number between 0 and 1.

## Examples

``` r
pca <- PCA$new(n_components = 2)$fit(iris[1:4])
trustworthiness(iris[1:4], pca$transform(iris[1:4]), n_neighbors = 10)
#> [1] 0.9830186
```
