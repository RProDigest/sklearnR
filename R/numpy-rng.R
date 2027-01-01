# numpy.random.RandomState(seed).shuffle() in base R.
#
# NumPy's legacy generator and R's default generator are both the 32-bit
# Mersenne Twister and differ only in how a seed is expanded into the initial
# state. Expanding the seed NumPy's way and handing that state to R therefore
# gives the same stream, and runif() returns each 32-bit output divided by 2^32.

numpy_state <- function(seed) {
  if (!is.numeric(seed) || length(seed) != 1 || !is.finite(seed) ||
      seed < 0 || seed > 2^32 - 1 || seed != floor(seed)) {
    stop("random_state must be a whole number from 0 to 2^32 - 1",
         call. = FALSE)
  }
  key <- numeric(624)
  key[1] <- seed
  for (i in 1:623) {
    s <- key[i]
    # s xor (s >> 30) only changes the two lowest bits
    s <- s - s %% 4 + bitwXor(s %% 4, s %/% 2^30)
    # 1812433253 * s + i modulo 2^32, split so doubles stay exact
    high <- (1812433253 * (s %/% 65536)) %% 65536
    key[i + 1] <- (high * 65536 + 1812433253 * (s %% 65536) + i) %% 2^32
  }
  signed <- ifelse(key >= 2^31, key - 2^32, key)
  signed[signed == -2^31] <- NA   # NA_integer_ has exactly this bit pattern
  c(10403L, 624L, as.integer(signed))
}

# Returns a shuffler. Successive calls continue the same stream. Without a seed
# it uses R's own generator, so set.seed() applies.
make_shuffler <- function(seed = NULL) numpy_stream(seed)$shuffle

# Draws from numpy.random.RandomState(seed): `below(n)` is randint(0, n),
# `double()` is random_sample() and `shuffle(x)` shuffles x.
numpy_stream <- function(seed = NULL) {
  if (is.null(seed)) {
    return(list(below = function(n) sample.int(n, 1) - 1,
                double = function() stats::runif(1),
                shuffle = function(x) x[sample.int(length(x))]))
  }
  state <- numpy_state(seed)
  buffer <- numeric()
  used <- 0
  refill <- function(n) {
    old <- get_seed()
    on.exit(restore_seed(old))
    assign(".Random.seed", state, envir = globalenv())
    buffer <<- floor(stats::runif(n) * 2^32)
    state <<- get_seed()
    used <<- 0
  }
  word <- function(n = 64) {
    if (used == length(buffer)) refill(max(64, n))
    used <<- used + 1
    buffer[used]
  }
  upto <- function(i, n = 64) {      # masked rejection sampling on 0..i
    if (i == 0) return(0)
    size <- 2^(floor(log2(i)) + 1)
    repeat {
      j <- word(n) %% size
      if (j <= i) return(j)
    }
  }
  list(
    below = function(n) upto(n - 1),
    double = function() {
      a <- word() %/% 32
      (a * 67108864 + word() %/% 64) / 9007199254740992
    },
    shuffle = function(x) {
      n <- length(x)
      for (i in rev(seq_len(max(n - 1, 0)))) {
        j <- upto(i, n)
        swap <- x[i + 1]
        x[i + 1] <- x[j + 1]
        x[j + 1] <- swap
      }
      x
    }
  )
}

# sklearn.utils.random.sample_without_replacement(size, n), counted from 1
numpy_sample <- function(stream, size, n) {
  share <- n / size
  if (share < 0.01) {
    out <- numeric()
    while (length(out) < n) {
      j <- stream$below(size)
      if (!j %in% out) out <- c(out, j)
    }
  } else if (share < 0.99) {
    out <- stream$shuffle(seq_len(size) - 1)[seq_len(n)]
  } else {
    out <- seq_len(n) - 1
    for (i in seq_len(size - n) + n - 1) {
      j <- stream$below(i + 1)
      if (j < n) out[j + 1] <- i
    }
  }
  out + 1
}
