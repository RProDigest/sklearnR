# Latent Dirichlet allocation

Topic models for count data by variational Bayes, following
`sklearn.decomposition.LatentDirichletAllocation`, with batch or online
(stochastic) updates of the topic-word distribution. Rows of `X` are
documents and columns are word counts.

## Details

The topic-word start and the per-document starts of each E-step are
Gamma(100, 0.01) draws from R's generator, so a fit is reproducible for
a given `random_state` and agrees with scikit-learn statistically
(similar perplexity), not draw for draw. Given the same `components_`,
`$transform()`, `$score()` and `$perplexity()` match scikit-learn, which
uses the same digamma approximation.

## Construction

`LatentDirichletAllocation$new(n_components = 10, doc_topic_prior = NULL, topic_word_prior = NULL, learning_method = "batch", learning_decay = 0.7, learning_offset = 10, max_iter = 10, batch_size = 128, evaluate_every = -1, total_samples = 1e6, perp_tol = 0.1, mean_change_tol = 1e-3, max_doc_update_iter = 100, random_state = NULL)`

- `doc_topic_prior`, `topic_word_prior`: Dirichlet priors, by default
  one over `n_components`.

- `learning_method`: `"batch"` or `"online"`; `learning_decay` and
  `learning_offset` set the online step size, `batch_size` its
  mini-batch.

- `evaluate_every`: compute the perplexity every so many iterations and
  stop when it changes by less than `perp_tol` (not evaluated when 0 or
  negative).

- `total_samples`: the corpus size assumed by `$partial_fit()`.

## Methods

`$fit(X)`, `$partial_fit(X)` (one online pass over `X`),
`$transform(X, normalize = TRUE)` (document-topic distribution),
`$fit_transform(X)`, `$score(X)` (approximate log-likelihood bound),
`$perplexity(X, sub_sampling = FALSE)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`components_` (topic-word pseudo-counts), `exp_dirichlet_component_`,
`doc_topic_prior_`, `topic_word_prior_`, `n_batch_iter_`, `n_iter_`,
`bound_` (final perplexity), `n_features_in_` and `feature_names_in_`.

## Examples

``` r
set.seed(1)
counts <- matrix(rpois(40 * 8, rep(c(4, 1), each = 160)), 40, byrow = TRUE)
lda <- LatentDirichletAllocation$new(n_components = 2, random_state = 0)
lda$fit(counts)$perplexity(counts)
#> [1] 8.749477
head(lda$transform(counts), 3)
#>            [,1]      [,2]
#> [1,] 0.58246013 0.4175399
#> [2,] 0.06609753 0.9339025
#> [3,] 0.56508393 0.4349161
```
