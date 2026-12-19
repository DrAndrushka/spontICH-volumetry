#!/usr/bin/env Rscript

# Formal mixed-type MICE engine, driven by YlivertainenMICE.run() in mice.py.
# Invoked as: Rscript heavy_machinery/scripts/run_mice.R <run_dir>
#
# Reads:  <run_dir>/input.csv, <run_dir>/mice_spec.json and <run_dir>/where.csv
# Writes: imputed_001.csv ... imputed_m.csv, methods.csv, predictor_matrix.csv,
#         logged_events.csv, r_session.json, chain_diagnostics.csv
#
# Each incomplete variable is imputed with a model matched to its declared kind:
#   continuous -> pmm   count -> pmm   binary -> logreg
#   nominal    -> polyreg            ordinal -> polr
# mice() runs m chains, one per completed dataset; their spread is the uncertainty.
# The script stops when mice reports a changed method or polr falls back to
# multinom; other R warnings are muffled (mice's logged events are saved).

suppressWarnings(suppressMessages({
  library(mice)
  library(jsonlite)
}))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("usage: run_mice.R <run_dir>")
}
run_dir <- args[[1]]

# Live progress: write to stderr (unbuffered) so the Python orchestrator can
# stream each step in real time rather than dumping everything at the end.
progress <- function(...) {
  cat(sprintf(...), "\n", sep = "", file = stderr())
  flush(stderr())
}

input_path <- file.path(run_dir, "input.csv")
spec_path <- file.path(run_dir, "mice_spec.json")
if (!file.exists(input_path)) stop(paste("missing input.csv in", run_dir))
if (!file.exists(spec_path)) stop(paste("missing mice_spec.json in", run_dir))

spec <- jsonlite::fromJSON(spec_path, simplifyVector = TRUE, simplifyDataFrame = FALSE)

# jsonlite collapses 1-element vectors; normalise the structures we rely on.
as_chr_vec <- function(x) if (is.null(x)) character(0) else as.character(unlist(x))
columns <- as_chr_vec(spec$columns)
row_id_col <- as.character(spec$row_id_col)
non_predictor_cols <- as_chr_vec(spec$non_predictor_cols)
vars_with_missing <- as_chr_vec(spec$vars_with_missing)

raw <- read.csv(
  input_path,
  stringsAsFactors = FALSE,
  na.strings = c("", "NA"),
  check.names = FALSE,
  colClasses = "character"
)

# Order columns: row id first, then the declared imputation columns.
ordered_cols <- c(row_id_col, columns)
missing_in_csv <- setdiff(ordered_cols, names(raw))
if (length(missing_in_csv) > 0) {
  stop(paste("input.csv missing columns:", paste(missing_in_csv, collapse = ", ")))
}
mice_data <- raw[, ordered_cols, drop = FALSE]
progress("📥 Loaded input: %d rows x %d cols", nrow(mice_data), ncol(mice_data))

# ---- Type conversion per declared kind ----------------------------------
get_levels <- function(col) {
  lv <- spec$levels[[col]]
  if (is.null(lv)) NULL else as.character(unlist(lv))
}

for (col in columns) {
  r_type <- as.character(spec$r_types[[col]])
  values <- mice_data[[col]]

  if (identical(r_type, "numeric")) {
    mice_data[[col]] <- suppressWarnings(as.numeric(values))

  } else if (identical(r_type, "factor") || identical(r_type, "ordered")) {
    levels_decl <- get_levels(col)
    if (is.null(levels_decl) || length(levels_decl) == 0) {
      stop(paste("column", col, "declared categorical but has no levels"))
    }
    kind <- as.character(spec$kinds[[col]])
    if (identical(kind, "binary") && length(levels_decl) != 2) {
      stop(paste("binary column", col, "must have exactly two levels; got",
                 paste(levels_decl, collapse = ", ")))
    }
    observed <- unique(values[!is.na(values)])
    illegal <- setdiff(observed, levels_decl)
    if (length(illegal) > 0) {
      stop(paste("column", col, "has observed levels outside declared set:",
                 paste(illegal, collapse = ", ")))
    }
    mice_data[[col]] <- factor(
      values,
      levels = levels_decl,
      ordered = identical(r_type, "ordered")
    )
  } else {
    stop(paste("column", col, "has unknown r_type", r_type))
  }
}

# Row id stays numeric, never imputed, never a predictor.
mice_data[[row_id_col]] <- suppressWarnings(as.numeric(mice_data[[row_id_col]]))
progress("🔧 Types set for %d declared columns", length(columns))

# ---- Methods vector ------------------------------------------------------
# pmm with donors (and the matching model) only among observed values above 0: a column that is 0
# exactly when its yes/no sign is no (Python checks every gap has the sign) is never filled with 0.
mice.impute.pmm_positive <- function(y, ry, x, wy = NULL, ...) {
  if (is.null(wy)) wy <- !ry
  donors <- ry
  donors[ry] <- y[ry] > 0
  mice::mice.impute.pmm(y, donors, x, wy = wy, ...)
}

all_cols <- names(mice_data)
methods <- setNames(rep("", length(all_cols)), all_cols)
valid_methods <- c("pmm", "pmm_positive", "logreg", "polyreg", "polr")
type_for_method <- list(
  pmm = c("numeric"),
  pmm_positive = c("numeric"),
  logreg = c("factor"),
  polyreg = c("factor"),
  polr = c("ordered")
)
for (col in columns) {
  meth <- spec$methods[[col]]
  meth <- if (is.null(meth)) "" else as.character(meth)
  methods[[col]] <- meth
  if (nzchar(meth)) {
    if (!(meth %in% valid_methods)) {
      stop(paste("column", col, "requests unknown method", meth))
    }
    r_type <- as.character(spec$r_types[[col]])
    ok_types <- type_for_method[[meth]]
    if (!(r_type %in% ok_types)) {
      stop(paste("method", meth, "incompatible with type", r_type,
                 "for column", col))
    }
  }
}
methods[[row_id_col]] <- ""

# ---- Predictor matrix ----------------------------------------------------
predictor_matrix <- mice::make.predictorMatrix(mice_data)
diag(predictor_matrix) <- 0
for (col in non_predictor_cols) {
  if (col %in% rownames(predictor_matrix)) predictor_matrix[col, ] <- 0
  if (col %in% colnames(predictor_matrix)) predictor_matrix[, col] <- 0
}

where <- is.na(mice_data)
where[, row_id_col] <- FALSE
if (!is.null(spec$where_file)) {
  mask <- read.csv(file.path(run_dir, spec$where_file), check.names = FALSE)
  if (!identical(names(mask), ordered_cols) || nrow(mask) != nrow(mice_data) ||
      !identical(as.numeric(mask[[row_id_col]]), mice_data[[row_id_col]])) {
    stop("WHERE MASK DOES NOT MATCH INPUT ROWS AND COLUMNS")
  }
  for (col in columns) {
    flag <- as.logical(mask[[col]])
    if (anyNA(flag) || any(flag & !is.na(mice_data[[col]]))) stop("INVALID IMPUTATION MASK")
    where[, col] <- flag
  }
}
for (col in as_chr_vec(spec$incomplete_predictor_exclusions)) {
  predictor_matrix[, col] <- 0
}

write.csv(
  data.frame(column = names(methods), method = unname(methods),
             stringsAsFactors = FALSE),
  file.path(run_dir, "methods.csv"),
  row.names = FALSE
)
write.csv(
  as.data.frame(predictor_matrix),
  file.path(run_dir, "predictor_matrix.csv"),
  row.names = TRUE
)
progress("🧮 Predictor matrix built (%d predictors)", ncol(predictor_matrix))

# ---- Run formal mixed-type MICE -----------------------------------------
# A reported method change, or a logged polr -> multinom fallback, stops the run.
run_mice_once <- function(data, where_cells, m, maxit, seed) {
  imp <- withCallingHandlers(
    mice::mice(
      data = data,
      m = as.integer(m),
      maxit = as.integer(maxit),
      method = methods,
      predictorMatrix = predictor_matrix,
      where = where_cells,
      seed = as.integer(seed),
      printFlag = FALSE,
      polr.to.loggedEvents = TRUE
    ),
    warning = function(w) {
      msg <- conditionMessage(w)
      if (grepl("changed", msg, ignore.case = TRUE) &&
          grepl("method", msg, ignore.case = TRUE)) {
        stop(paste("mice changed an imputation method:", msg))
      }
      invokeRestart("muffleWarning")
    }
  )
  fallbacks <- imp$loggedEvents$out[grepl("polr falls back to multinom", imp$loggedEvents$out)]
  if (length(fallbacks) > 0) {
    stop(sprintf("polr falls back to multinom (%d time(s)); the ordinal order would be lost.",
                 length(fallbacks)))
  }
  imp
}

# ---- Bootstrap mode: impute every resample of the raw data ---------------
# Same methods, predictor matrix and imputation mask as the main run, applied to
# the resampled rows. Resample b is seeded with seed + b, so the result does not
# depend on how many cores share the work. A resample whose imputation fails is
# recorded, not fatal; validation leaves it out.
if (!is.null(spec$bootstrap)) {
  boot <- spec$bootstrap
  index <- as.matrix(read.csv(file.path(run_dir, boot$index_file), header = FALSE))
  if (ncol(index) != nrow(mice_data)) stop("BOOTSTRAP INDEX DOES NOT MATCH INPUT ROWS")
  progress("🧬 Bootstrap MICE: %d resamples x %d draws x %d iterations on %d core(s)…",
           nrow(index), as.integer(boot$m), as.integer(spec$max_iter), as.integer(boot$cores))
  one <- function(b) {
    rows <- index[b, ] + 1
    data <- mice_data[rows, , drop = FALSE]
    data[[row_id_col]] <- seq_along(rows) - 1
    cells <- where[rows, , drop = FALSE]
    rownames(data) <- rownames(cells) <- NULL
    tryCatch({
      imp <- run_mice_once(data, cells, boot$m, spec$max_iter, as.integer(spec$seed) + b)
      for (i in seq_len(as.integer(boot$m))) {
        write.csv(mice::complete(imp, i), file.path(run_dir, sprintf("boot_%04d_%03d.csv", b, i)),
                  row.names = FALSE, na = "")
      }
      data.frame(resample = b, ok = TRUE, reason = "", logged_events = NROW(imp$loggedEvents))
    }, error = function(e) {
      data.frame(resample = b, ok = FALSE, reason = conditionMessage(e), logged_events = NA)
    })
  }
  status <- do.call(rbind, parallel::mclapply(seq_len(nrow(index)), one,
                                              mc.cores = as.integer(boot$cores), mc.preschedule = FALSE))
  write.csv(status, file.path(run_dir, "boot_status.csv"), row.names = FALSE)
  writeLines(jsonlite::toJSON(list(
    r_version = R.version.string,
    mice_version = as.character(utils::packageVersion("mice")),
    resamples = nrow(index), m = as.integer(boot$m), maxit = as.integer(spec$max_iter),
    seed = as.integer(spec$seed), failed = sum(!status$ok)), auto_unbox = TRUE, pretty = TRUE),
    file.path(run_dir, "r_session.json"))
  cat(sprintf("🏁 run_mice.R bootstrap OK | %d of %d resamples imputed\n", sum(status$ok), nrow(status)))
  quit(save = "no", status = 0)
}

progress("🧬 Running MICE: %d draws x %d iterations…",
         as.integer(spec$m), as.integer(spec$max_iter))
imp <- run_mice_once(mice_data, where, spec$m, spec$max_iter, spec$seed)
progress("✅ MICE iterations completed (no method changes, no polr fallback)")

# ---- Logged events -------------------------------------------------------
logged <- imp$loggedEvents
if (is.null(logged) || nrow(logged) == 0) {
  logged <- data.frame(
    it = integer(0), im = integer(0), dep = character(0),
    meth = character(0), out = character(0), stringsAsFactors = FALSE
  )
}
write.csv(logged, file.path(run_dir, "logged_events.csv"), row.names = FALSE)

# ---- Export completed datasets ------------------------------------------
m <- as.integer(spec$m)
for (i in seq_len(m)) {
  completed <- mice::complete(imp, i)
  out_path <- file.path(run_dir, sprintf("imputed_%03d.csv", i))
  write.csv(completed, out_path, row.names = FALSE, na = "")
}
progress("💾 Wrote %d completed dataset(s)", m)

# ---- Chain diagnostics ---------------------------------------------------
chain_tables <- lapply(c("mean", "variance"), function(statistic) {
  values <- if (statistic == "mean") imp$chainMean else imp$chainVar
  result <- as.data.frame.table(values, responseName="value", stringsAsFactors=FALSE)
  names(result)[1:3] <- c("variable", "iteration", "imputation")
  result$statistic <- statistic
  result
})
write.csv(do.call(rbind, chain_tables), file.path(run_dir, "chain_diagnostics.csv"), row.names=FALSE)
progress("📈 Chain diagnostic data saved")

# ---- Session metadata ----------------------------------------------------
session <- list(
  r_version = R.version.string,
  mice_version = as.character(utils::packageVersion("mice")),
  jsonlite_version = as.character(utils::packageVersion("jsonlite")),
  methods = as.list(methods),
  m = m,
  maxit = as.integer(spec$max_iter),
  seed = as.integer(spec$seed),
  logged_events_count = nrow(logged)
)
writeLines(
  jsonlite::toJSON(session, auto_unbox = TRUE, pretty = TRUE),
  file.path(run_dir, "r_session.json")
)

cat(sprintf(
  "🏁 run_mice.R OK | m=%d maxit=%d incomplete_vars=%d logged_events=%d\n",
  m, as.integer(spec$max_iter), length(vars_with_missing), nrow(logged)
))
