# t-distributed stochastic neighbour embedding

t-SNE, following `sklearn.manifold.TSNE`: similarities of the rows,
calibrated to a target perplexity, are matched by Student-t similarities
in a low-dimensional embedding by gradient descent with momentum, gains
and an early exaggeration phase of 250 iterations.

## Details

The joint probabilities are computed as scikit-learn computes them (both
methods), and so are the objective, its gradient and the update rule.
Two things differ:

- `method = "barnes_hut"` (the default) uses scikit-learn's sparse
  nearest-neighbour probabilities (`3 * perplexity + 1` neighbours) but
  computes the repulsive forces exactly over all pairs, which is the
  Barnes-Hut gradient in the limit `angle = 0`. `angle` is accepted and
  ignored. The cost per iteration grows with the square of the number of
  rows, which suits up to a few thousand rows.

- The optimisation runs in double precision, where scikit-learn uses
  single precision for the embedding, so final embeddings differ even
  from the same start; the divergence reached and the trustworthiness
  are comparable.

## Construction

`TSNE$new(n_components = 2, perplexity = 30, early_exaggeration = 12, learning_rate = "auto", max_iter = 1000, n_iter_without_progress = 300, min_grad_norm = 1e-7, metric = "euclidean", init = "pca", random_state = NULL, method = "barnes_hut", angle = 0.5)`

- `perplexity`: roughly the number of neighbours each row attends to; it
  must be below the number of rows.

- `learning_rate`: a positive number or `"auto"`, which is
  `max(n / early_exaggeration / 4, 50)`.

- `max_iter`: at least 250. The run also stops after
  `n_iter_without_progress` iterations without a fall in the divergence
  (checked every 50) or when the gradient norm falls to `min_grad_norm`.

- `metric`: `"euclidean"` (squared distances, as scikit-learn), one of
  `"manhattan"`, `"chebyshev"`, `"cosine"`, `"sqeuclidean"`,
  `"minkowski"` (power 2), whose distances are squared, or
  `"precomputed"` (X is a square distance matrix).

- `init`: `"pca"` (deterministic; not with a precomputed metric),
  `"random"` (normal with standard deviation 1e-4, drawn under
  `random_state` with R's generator) or a start matrix.

- `method`: `"barnes_hut"` (at most three components) or `"exact"`.

## Methods

`$fit(X)`, `$fit_transform(X)`, `$set_params(...)` and `$clone()`. As in
scikit-learn there is no `$transform()` for new rows.

## Fitted attributes

`embedding_`, `kl_divergence_`, `n_iter_` (index of the last iteration,
counting from 0 as in scikit-learn), `learning_rate_`, `n_features_in_`
and `feature_names_in_`.

## Examples

``` r
x <- unique(scale(iris[1:4]))[seq(1, 140, 2), ]
tsne <- TSNE$new(perplexity = 10, max_iter = 300)$fit(x)
tsne$kl_divergence_
#> [1] 0.30985
trustworthiness(x, tsne$embedding_)
#> [1] 0.9778341
```
