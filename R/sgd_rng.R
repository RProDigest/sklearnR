# Random numbers drawn the way scikit-learn's SGD estimators draw them.
#
# scikit-learn seeds each fit from numpy.random.RandomState(random_state):
# integers from RandomState.randint(), permutations for the validation split,
# and a 32-bit seed for the xorshift generator that shuffles the rows every
# epoch. Reproducing all three gives the same fit for a whole-number
# random_state, shuffled or not.

sgd_max_int <- 2^31 - 1

# A NumPy legacy RandomState stream seeded with a whole number
sgd_numpy_stream <- function(seed) {
  state <- numpy_state(seed)
  buffer <- numeric()
  used <- 0
  next_u32 <- function() {
    if (used == length(buffer)) {
      old <- get_seed()
      on.exit(restore_seed(old))
      assign(".Random.seed", state, envir = globalenv())
      buffer <<- floor(stats::runif(256) * 2^32)
      state <<- get_seed()
      used <<- 0
    }
    used <<- used + 1
    buffer[used]
  }
  # masked rejection sampling on 0..range, as NumPy does below 2^32
  bounded <- function(range) {
    if (range == 0) return(0)
    size <- 2^(floor(log2(range)) + 1)
    repeat {
      v <- next_u32() %% size
      if (v <= range) return(v)
    }
  }
  list(
    # RandomState.randint(low, high, size): integers in [low, high)
    randint = function(low, high, size = 1) {
      vapply(seq_len(size), function(i) low + bounded(high - low - 1), 0)
    },
    # RandomState.permutation(n), counting from 1
    permutation = function(n) {
      x <- seq_len(n)
      for (i in rev(seq_len(max(n - 1, 0)))) {
        j <- bounded(i)
        swap <- x[i + 1]
        x[i + 1] <- x[j + 1]
        x[j + 1] <- swap
      }
      x
    }
  )
}

# The seed a fit uses: the whole number given, or one drawn from R's generator
# so that set.seed() applies when random_state is NULL
sgd_seed <- function(random_state) {
  if (is.null(random_state)) return(floor(stats::runif(1) * 2^32))
  numpy_state(random_state)   # validates
  random_state
}

sgd_xor <- function(a, b) {
  bitwXor(a %/% 65536, b %/% 65536) * 65536 + bitwXor(a %% 65536, b %% 65536)
}

# The order SequentialDataset.shuffle(seed) puts rows in. The same seed is used
# every epoch, so each epoch applies this permutation to the previous order.
sgd_shuffle_permutation <- function(n, seed) {
  s <- if (seed == 0) 1 else seed
  ind <- seq_len(n)
  for (i in seq_len(max(n - 1, 0)) - 1) {
    s <- sgd_xor(s, (s * 8192) %% 2^32)
    s <- sgd_xor(s, s %/% 131072)
    s <- sgd_xor(s, (s * 32) %% 2^32)
    j <- i + (s %% 2^31) %% (n - i)
    swap <- ind[i + 1]
    ind[i + 1] <- ind[j + 1]
    ind[j + 1] <- swap
  }
  ind
}

# scikit-learn's _approximate_mode: how many rows of each class to draw
sgd_approximate_mode <- function(counts, n_draws, stream) {
  continuous <- counts / sum(counts) * n_draws
  floored <- floor(continuous)
  need <- as.integer(n_draws - sum(floored))
  if (need > 0) {
    remainder <- continuous - floored
    for (value in sort(unique(remainder), decreasing = TRUE)) {
      inds <- which(remainder == value)
      add_now <- min(length(inds), need)
      inds <- inds[stream$permutation(length(inds))[seq_len(add_now)]]
      floored[inds] <- floored[inds] + 1
      need <- need - add_now
      if (need == 0) break
    }
  }
  floored
}

# The rows ShuffleSplit or StratifiedShuffleSplit (one split, test_size =
# fraction) hold out, as a logical mask
sgd_validation_mask <- function(y, fraction, seed, stratified) {
  n <- length(y)
  n_test <- ceiling(fraction * n)
  n_train <- n - n_test
  mask <- logical(n)
  stream <- sgd_numpy_stream(seed)
  if (n_train == 0 || n_test == 0) {
    stop("Splitting ", n, " rows with validation_fraction = ", fraction,
         " leaves an empty training or validation set; change ",
         "validation_fraction, add rows or set early_stopping = FALSE",
         call. = FALSE)
  }
  if (!stratified) {
    mask[stream$permutation(n)[seq_len(n_test)]] <- TRUE
    return(mask)
  }
  labels <- class_labels(y)
  code <- match(y, labels)
  counts <- tabulate(code, length(labels))
  if (min(counts) < 2) {
    stop("Every class needs at least two rows for the validation split",
         call. = FALSE)
  }
  if (n_train < length(labels) || n_test < length(labels)) {
    stop("The validation split needs at least one row of every class on ",
         "each side; change validation_fraction", call. = FALSE)
  }
  n_i <- sgd_approximate_mode(counts, n_train, stream)
  t_i <- sgd_approximate_mode(counts - n_i, n_test, stream)
  for (k in seq_along(labels)) {
    rows <- which(code == k)[stream$permutation(counts[k])]
    mask[rows[n_i[k] + seq_len(t_i[k])]] <- TRUE
  }
  mask
}
