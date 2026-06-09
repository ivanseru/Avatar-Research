"""
VR Avatar Proximity Study — Step 1: Merge Raw Participant Data
==============================================================
Run from the project root:
    python scripts/merge_data.py

Reads every *_Data.csv from data/raw/, harmonises column names and labels,
and writes data/processed/merged_harmonised.csv.
"""

from pathlib import Path
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT     = Path(__file__).resolve().parent.parent
RAW_DIR  = ROOT / "data" / "raw"
OUT_DIR  = ROOT / "data" / "processed"
OUT_FILE = OUT_DIR / "merged_harmonised.csv"

# ── Label harmonisation maps ───────────────────────────────────────────────────
GENDER_MAP = {
    "Man": "Male", "Male": "Male",
    "Woman": "Female", "Female": "Female",
}
REALISM_MAP = {
    "Realistic":  "Realistic",
    "CellShaded": "CellShaded",
    "Cartoon":    "CellShaded",
    "Cell-shaded":"CellShaded",
}


def main() -> None:
    files = sorted(RAW_DIR.glob("*_Data.csv"))
    if not files:
        raise FileNotFoundError(f"No participant CSV files found in {RAW_DIR}")

    print(f"Found {len(files)} participant files.")

    frames = []
    for f in files:
        df = pd.read_csv(
            f,
            dtype={
                "timestamp":         str,
                "SubjectID":         "Int64",
                "SubjectGender":     str,
                "InterviewerGender": str,
                "RealismTyp":        str,
                "Distance":          float,
                "GameTime":          float,
                "Event":             str,
            },
        )
        df["source_file"] = f.name
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)

    # Rename columns
    merged = merged.rename(
        columns={
            "SubjectID":         "participant_id",
            "SubjectGender":     "subject_gender",
            "InterviewerGender": "avatar_gender",
            "RealismTyp":        "avatar_realism",
            "Distance":          "distance",
            "GameTime":          "game_time",
            "Event":             "event",
        }
    )

    # Harmonise labels
    merged["avatar_gender"]  = merged["avatar_gender"].map(GENDER_MAP)
    merged["subject_gender"] = merged["subject_gender"].map(GENDER_MAP)
    merged["avatar_realism"] = merged["avatar_realism"].map(REALISM_MAP)

    # Basic cleaning
    merged = (
        merged
        .dropna(subset=["distance", "avatar_gender", "avatar_realism"])
        .query("distance > 0")
        .drop_duplicates()
        .reset_index(drop=True)
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT_FILE, index=False)

    print(f"Participants  : {merged['participant_id'].nunique()}")
    print(f"Total rows    : {len(merged):,}")
    print(f"Conditions    : {sorted(set(merged['avatar_gender'] + '_' + merged['avatar_realism']))}")
    print(f"Events        : {sorted(merged['event'].dropna().unique())}")
    print(f"Output        : {OUT_FILE}")


if __name__ == "__main__":
    main()
