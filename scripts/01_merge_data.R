# ===============================================================================
# VR Avatar Proximity Study - Step 1: Merge Raw Participant Data
# ===============================================================================
# Reads all individual participant CSV files from data/raw/ and produces a
# single harmonised dataset at data/processed/merged_harmonised.csv.
# Run this script once before 02_analysis.R.
# ===============================================================================

library(tidyverse)

# Resolve paths relative to the project root
project_root <- here::here()   # requires the 'here' package; install if needed
raw_dir      <- file.path(project_root, "data", "raw")
out_dir      <- file.path(project_root, "data", "processed")
out_file     <- file.path(out_dir, "merged_harmonised.csv")

# If 'here' is not installed, fall back to the working directory
if (!requireNamespace("here", quietly = TRUE)) {
  raw_dir  <- file.path("data", "raw")
  out_dir  <- file.path("data", "processed")
  out_file <- file.path(out_dir, "merged_harmonised.csv")
}

cat("Reading raw data files from:", raw_dir, "\n")

raw_files <- list.files(raw_dir, pattern = "_Data\\.csv$", full.names = TRUE)

if (length(raw_files) == 0) {
  stop("No participant data files found in ", raw_dir)
}

cat("Found", length(raw_files), "files.\n")

# ── Read and bind all files ────────────────────────────────────────────────────

merged_raw <- map_dfr(raw_files, function(f) {
  read_csv(f,
    col_types = cols(
      timestamp         = col_character(),   # keep as string; parse later if needed
      SubjectID         = col_integer(),
      SubjectGender     = col_character(),
      InterviewerGender = col_character(),
      RealismTyp        = col_character(),
      Distance          = col_double(),
      GameTime          = col_double(),
      Event             = col_character()
    ),
    show_col_types = FALSE
  ) %>%
    mutate(source_file = basename(f))
})

# ── Rename and harmonise ───────────────────────────────────────────────────────

merged <- merged_raw %>%
  rename(
    participant_id = SubjectID,
    subject_gender = SubjectGender,
    avatar_gender  = InterviewerGender,
    avatar_realism = RealismTyp,
    distance       = Distance,
    game_time      = GameTime,
    event          = Event
  ) %>%
  mutate(
    avatar_gender = case_when(
      avatar_gender %in% c("Man",  "Male")   ~ "Male",
      avatar_gender %in% c("Woman","Female") ~ "Female",
      TRUE ~ avatar_gender
    ),
    avatar_realism = case_when(
      avatar_realism %in% c("CellShaded", "Cartoon", "Cell-shaded") ~ "CellShaded",
      avatar_realism == "Realistic" ~ "Realistic",
      TRUE ~ avatar_realism
    ),
    subject_gender = case_when(
      subject_gender %in% c("Man",  "Male")   ~ "Male",
      subject_gender %in% c("Woman","Female") ~ "Female",
      TRUE ~ subject_gender
    )
  ) %>%
  filter(!is.na(distance), distance > 0) %>%
  distinct()

# ── Write output ───────────────────────────────────────────────────────────────

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
write_csv(merged, out_file)

cat("\nMerge complete.\n")
cat("  Participants  :", n_distinct(merged$participant_id), "\n")
cat("  Total rows    :", nrow(merged), "\n")
cat("  Conditions    :", paste(sort(unique(paste(merged$avatar_gender, merged$avatar_realism))), collapse = ", "), "\n")
cat("  Output written:", out_file, "\n")
