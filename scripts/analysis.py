"""
VR Avatar Proximity Study — Python Statistical Analysis
========================================================
Run from the project root (after merge_data.py):
    python scripts/analysis.py

Produces:
  outputs/figures/   — 11 publication-quality PNG plots (300 dpi)
  outputs/results/   — statistical tables as CSV
  console            — formatted results summary
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as sp_stats
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
import pingouin as pg

warnings.filterwarnings("ignore")

# ── Global plot style ──────────────────────────────────────────────────────────
matplotlib.rcParams.update(
    {
        "figure.dpi":        120,
        "savefig.dpi":       300,
        "font.family":       "sans-serif",
        "font.size":         11,
        "axes.titlesize":    12,
        "axes.titleweight":  "bold",
        "axes.labelsize":    11,
        "legend.fontsize":   9,
        "figure.facecolor":  "white",
        "axes.facecolor":    "white",
        "axes.spines.top":   False,
        "axes.spines.right": False,
    }
)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "merged_harmonised.csv"
FIG_DIR   = ROOT / "outputs" / "figures"
RES_DIR   = ROOT / "outputs" / "results"

FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

# ── Design constants ───────────────────────────────────────────────────────────
COND_ORDER = ["Male_CellShaded", "Male_Realistic", "Female_CellShaded", "Female_Realistic"]
COND_LABELS = ["Male\nCell-Shaded", "Male\nRealistic", "Female\nCell-Shaded", "Female\nRealistic"]

COND_PALETTE = {
    "Male_CellShaded":   "#1F78B4",
    "Male_Realistic":    "#33A02C",
    "Female_CellShaded": "#E31A1C",
    "Female_Realistic":  "#FF7F00",
}
GENDER_PAL  = {"Male": "#1F78B4", "Female": "#E31A1C"}
REALISM_PAL = {"CellShaded": "#9467BD", "Realistic": "#2CA02C"}
EVENT_ORDER = ["Introduction", "HandShake", "Talking", "Walkaway", "Finished"]


# ── Helpers ────────────────────────────────────────────────────────────────────
def savefig(name: str) -> None:
    path = FIG_DIR / f"{name}.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {path.name}")


def hr(title: str = "") -> None:
    bar = "=" * 70
    print(f"\n{bar}")
    if title:
        print(f"  {title}")
        print(bar)


def interpret_d(d: float) -> str:
    if pd.isna(d):
        return "—"
    d = abs(d)
    if d < 0.2:  return "negligible"
    if d < 0.5:  return "small"
    if d < 0.8:  return "medium"
    return "large"


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Load data and build participant-level summaries
# ══════════════════════════════════════════════════════════════════════════════
hr("SECTION 1 — Data Loading")

if not DATA_PATH.exists():
    sys.exit(
        f"\nERROR: {DATA_PATH} not found.\n"
        "Run  python scripts/merge_data.py  first.\n"
    )

raw = pd.read_csv(DATA_PATH, dtype={"participant_id": int})
raw["condition"] = pd.Categorical(
    raw["avatar_gender"] + "_" + raw["avatar_realism"],
    categories=COND_ORDER,
    ordered=True,
)

print(f"Loaded {len(raw):,} rows  |  {raw['participant_id'].nunique()} participants")
print(f"Conditions : {COND_ORDER}")
print(f"Events     : {sorted(raw['event'].dropna().unique())}")

# ── Participant-level summary ─────────────────────────────────────────────────
psum = (
    raw.groupby(["participant_id", "avatar_gender", "avatar_realism", "condition"],
                observed=True)["distance"]
    .agg(
        median_distance="median",
        mean_distance="mean",
        sd_distance="std",
        min_distance="min",
        max_distance="max",
        n_obs="count",
    )
    .reset_index()
)

q_vals = (
    raw.groupby(["participant_id", "avatar_gender", "avatar_realism", "condition"],
                observed=True)["distance"]
    .quantile([0.25, 0.75])
    .unstack(level=-1)
    .rename(columns={0.25: "q25", 0.75: "q75"})
    .reset_index()
)
psum = psum.merge(q_vals, on=["participant_id", "avatar_gender", "avatar_realism", "condition"])
psum["condition"] = pd.Categorical(psum["condition"], categories=COND_ORDER, ordered=True)
psum = psum.sort_values(["participant_id", "condition"]).reset_index(drop=True)

# Complete-case subset (all 4 conditions present) for RM-ANOVA
complete_ids = (
    psum.groupby("participant_id")["condition"].nunique()
    .pipe(lambda s: s[s == 4]).index
)
complete = psum[psum["participant_id"].isin(complete_ids)].copy()
print(f"\nComplete cases (all 4 conditions): {len(complete_ids)} / {psum['participant_id'].nunique()} participants")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Descriptive statistics
# ══════════════════════════════════════════════════════════════════════════════
hr("SECTION 2 — Descriptive Statistics")

cond_stats = (
    psum.groupby("condition", observed=True)["median_distance"]
    .agg(N="count", Mean="mean", SD="std", Median="median")
    .reset_index()
)
cond_stats["SE"]       = cond_stats["SD"] / np.sqrt(cond_stats["N"])
cond_stats["CI_lower"] = cond_stats["Mean"] - 1.96 * cond_stats["SE"]
cond_stats["CI_upper"] = cond_stats["Mean"] + 1.96 * cond_stats["SE"]

q25_series = psum.groupby("condition", observed=True)["median_distance"].quantile(0.25).rename("Q25")
q75_series = psum.groupby("condition", observed=True)["median_distance"].quantile(0.75).rename("Q75")
cond_stats = cond_stats.join(pd.concat([q25_series, q75_series], axis=1), on="condition")

print("\nCondition descriptives (participant-level median distances):")
print(cond_stats.round(3).to_string(index=False))
cond_stats.round(4).to_csv(RES_DIR / "descriptives_condition.csv", index=False)

gender_stats = (
    psum.groupby("avatar_gender")["median_distance"]
    .agg(N="count", Mean="mean", SD="std")
    .assign(SE=lambda d: d["SD"] / np.sqrt(d["N"]))
)
realism_stats = (
    psum.groupby("avatar_realism")["median_distance"]
    .agg(N="count", Mean="mean", SD="std")
    .assign(SE=lambda d: d["SD"] / np.sqrt(d["N"]))
)
print("\nGender marginal means:\n",  gender_stats.round(3))
print("\nRealism marginal means:\n", realism_stats.round(3))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Distribution plots
# ══════════════════════════════════════════════════════════════════════════════
hr("SECTION 3 — Distribution Plots")

# Fig 01: Histogram + KDE grid ─────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=False)
fig.suptitle("Distribution of Participant Median Distances by Condition", fontsize=14)

for ax, cond, label in zip(axes.flat, COND_ORDER, COND_LABELS):
    sub   = psum.loc[psum["condition"] == cond, "median_distance"]
    color = COND_PALETTE[cond]
    ax.hist(sub, bins=8, color=color, alpha=0.45, edgecolor="white", density=True)
    if len(sub) > 2:
        kde_x = np.linspace(sub.min() - 0.3, sub.max() + 0.3, 300)
        kde   = sp_stats.gaussian_kde(sub, bw_method=0.6)
        ax.plot(kde_x, kde(kde_x), color=color, linewidth=2.5)
    ax.axvline(sub.mean(),   color="black",    ls="--", lw=1.4, label=f"Mean = {sub.mean():.2f} m")
    ax.axvline(sub.median(), color="dimgray",  ls=":",  lw=1.4, label=f"Median = {sub.median():.2f} m")
    ax.set_title(label.replace("\n", " | "))
    ax.set_xlabel("Median Distance (m)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)

plt.tight_layout()
savefig("01_distributions_by_condition")

# Fig 02: Violin + strip plot ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 6))
sns.violinplot(
    data=psum, x="condition", y="median_distance",
    order=COND_ORDER, palette=COND_PALETTE,
    inner=None, cut=0, alpha=0.55, ax=ax,
)
sns.stripplot(
    data=psum, x="condition", y="median_distance",
    order=COND_ORDER, palette=COND_PALETTE,
    size=7, alpha=0.85, jitter=True, ax=ax,
)
for i, cond in enumerate(COND_ORDER):
    sub  = psum.loc[psum["condition"] == cond, "median_distance"]
    mean = sub.mean()
    ci   = 1.96 * sub.sem()
    ax.errorbar(i, mean, yerr=ci, fmt="D", color="black",
                markersize=9, capsize=5, linewidth=2, zorder=5,
                label="Mean ± 95% CI" if i == 0 else "")

ax.set_xticks(range(len(COND_ORDER)))
ax.set_xticklabels(COND_LABELS)
ax.set_xlabel("Condition")
ax.set_ylabel("Median Distance (m)")
ax.set_title("Proximity by Avatar Condition\n(violin = distribution  •  dots = participants  •  ◆ = mean ± 95% CI)")
ax.legend()
plt.tight_layout()
savefig("02_violin_strip")

# Fig 03: Density ridge plot ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
for idx, cond in enumerate(reversed(COND_ORDER)):
    sub    = psum.loc[psum["condition"] == cond, "median_distance"]
    offset = idx * 0.8
    if len(sub) > 2:
        kde_x = np.linspace(sub.min() - 0.3, sub.max() + 0.3, 300)
        kde_y = sp_stats.gaussian_kde(sub, bw_method=0.6)(kde_x)
        scale = 1.4 / kde_y.max() if kde_y.max() > 0 else 1
        ax.fill_between(kde_x, offset, offset + kde_y * scale,
                        alpha=0.55, color=COND_PALETTE[cond])
        ax.plot(kde_x, offset + kde_y * scale, color=COND_PALETTE[cond], lw=2)
    ax.axhline(offset, color="lightgray", lw=0.5)
    ax.text(ax.get_xlim()[0] - 0.05 if ax.get_xlim()[0] != 0 else -0.1,
            offset + 0.05,
            cond.replace("_", " | "), ha="right", va="bottom", fontsize=9,
            transform=ax.get_yaxis_transform())

ax.set_yticks([])
ax.set_xlabel("Median Distance (m)")
ax.set_title("Ridge Plot: Distance Distributions by Condition")
plt.tight_layout()
savefig("03_ridge_plot")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Comparison plots
# ══════════════════════════════════════════════════════════════════════════════
hr("SECTION 4 — Comparison Plots")

# Fig 04: Interaction plot ─────────────────────────────────────────────────────
int_data = (
    psum.groupby(["avatar_gender", "avatar_realism"])["median_distance"]
    .agg(Mean="mean", SE="sem")
    .reset_index()
)
int_data["CI95"] = int_data["SE"] * 1.96

fig, ax = plt.subplots(figsize=(8, 5))
for gender, grp in int_data.groupby("avatar_gender"):
    color = GENDER_PAL[gender]
    ax.plot(grp["avatar_realism"], grp["Mean"],
            marker="o", markersize=11, linewidth=2.5, color=color, label=f"{gender} Avatar")
    ax.fill_between(
        grp["avatar_realism"],
        grp["Mean"] - grp["CI95"], grp["Mean"] + grp["CI95"],
        alpha=0.15, color=color,
    )
    for _, row in grp.iterrows():
        ax.errorbar(row["avatar_realism"], row["Mean"], yerr=row["CI95"],
                    fmt="none", color=color, capsize=7, linewidth=1.8)

ax.set_xlabel("Avatar Realism")
ax.set_ylabel("Mean Distance (m)")
ax.set_title("Interaction Plot: Avatar Gender × Realism\n(shaded band + caps = 95% CI)")
ax.legend(title="Avatar Gender")
plt.tight_layout()
savefig("04_interaction_plot")

# Fig 05: Main effects ─────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
fig.suptitle("Main Effects of Avatar Gender and Realism", fontsize=13)

for ax, factor, palette, stats_df in [
    (ax1, "avatar_gender",  GENDER_PAL,  gender_stats),
    (ax2, "avatar_realism", REALISM_PAL, realism_stats),
]:
    levels = list(stats_df.index)
    means  = stats_df["Mean"].values
    ses    = stats_df["SE"].values
    colors = [palette[lv] for lv in levels]

    ax.bar(levels, means, color=colors, alpha=0.8, width=0.5, edgecolor="white")
    ax.errorbar(levels, means, yerr=ses * 1.96,
                fmt="none", color="black", capsize=7, linewidth=2)
    for lv in levels:
        sub = psum.loc[psum[factor] == lv, "median_distance"]
        ax.scatter([lv] * len(sub), sub, color=palette[lv], alpha=0.35, s=30, zorder=3)

    ax.set_ylabel("Mean Distance (m)")
    ax.set_ylim(0, psum["median_distance"].max() * 1.3)
    xlabel = "Avatar Gender" if factor == "avatar_gender" else "Avatar Realism"
    ax.set_xlabel(xlabel)
    ax.set_title(f"Effect of {xlabel}")

plt.tight_layout()
savefig("05_main_effects")

# Fig 06: Individual participant profiles ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 6))
x_pos = {c: i for i, c in enumerate(COND_ORDER)}

for pid, grp in psum.groupby("participant_id"):
    xs = [x_pos[str(c)] for c in grp["condition"]]
    ys = grp["median_distance"].values
    ax.plot(xs, ys, alpha=0.22, linewidth=1.2, color="steelblue",
            marker="o", markersize=4)

grand_mean = psum.groupby("condition", observed=True)["median_distance"].mean()
ax.plot(range(len(COND_ORDER)), [grand_mean[c] for c in COND_ORDER],
        color="crimson", linewidth=3, marker="D", markersize=10,
        label="Grand Mean", zorder=5)

ax.set_xticks(range(len(COND_ORDER)))
ax.set_xticklabels(COND_LABELS)
ax.set_xlabel("Condition")
ax.set_ylabel("Median Distance (m)")
ax.set_title("Individual Participant Profiles\n(blue = individual trajectories  •  red ◆ = grand mean)")
ax.legend()
plt.tight_layout()
savefig("06_individual_profiles")

# Fig 07: Participant × condition heatmap ──────────────────────────────────────
heatmap_data = psum.pivot(
    index="participant_id", columns="condition", values="median_distance"
)[COND_ORDER]

fig, ax = plt.subplots(figsize=(9, 10))
sns.heatmap(
    heatmap_data,
    annot=True, fmt=".2f", cmap="YlOrRd",
    linewidths=0.5, linecolor="white",
    cbar_kws={"label": "Median Distance (m)", "shrink": 0.75},
    ax=ax,
)
ax.set_title("Participant × Condition Heatmap\n(values = median distance in metres)", pad=12)
ax.set_xlabel("Condition")
ax.set_ylabel("Participant ID")
ax.set_xticklabels(COND_LABELS, rotation=0, fontsize=9)
plt.tight_layout()
savefig("07_participant_heatmap")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Assumption checks
# ══════════════════════════════════════════════════════════════════════════════
hr("SECTION 5 — Assumption Checks")

# Shapiro-Wilk normality
print("\nShapiro-Wilk Normality Tests:")
normality_rows = []
for cond in COND_ORDER:
    sub = psum.loc[psum["condition"] == cond, "median_distance"]
    stat, p = sp_stats.shapiro(sub)
    flag = "normal" if p > 0.05 else "non-normal"
    normality_rows.append({"Condition": cond, "W": round(stat, 4), "p": round(p, 4), "Verdict": flag})
    marker = "✓" if p > 0.05 else "✗"
    print(f"  {cond:<22}  W = {stat:.4f}   p = {p:.4f}  {marker} {flag}")

norm_df = pd.DataFrame(normality_rows)
norm_df.to_csv(RES_DIR / "normality_tests.csv", index=False)

# Levene homogeneity of variance
groups = [psum.loc[psum["condition"] == c, "median_distance"].values for c in COND_ORDER]
lev_stat, lev_p = sp_stats.levene(*groups)
verdict = "✓ Homogeneity assumed" if lev_p > 0.05 else "✗ Variances differ"
print(f"\nLevene's Test:  F = {lev_stat:.4f},  p = {lev_p:.4f}  — {verdict}")
pd.DataFrame([{"F": round(lev_stat,4), "p": round(lev_p,4), "Verdict": verdict}]).to_csv(
    RES_DIR / "levene_test.csv", index=False
)

# Fig 08: Q-Q plots ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
fig.suptitle("Q-Q Plots: Normality Assessment per Condition", fontsize=14)

for ax, cond, label in zip(axes.flat, COND_ORDER, COND_LABELS):
    sub = psum.loc[psum["condition"] == cond, "median_distance"]
    (osm, osr), (slope, intercept, r) = sp_stats.probplot(sub, dist="norm")
    ax.scatter(osm, osr, color=COND_PALETTE[cond], s=45, alpha=0.85, zorder=3)
    x_line = np.array([osm.min(), osm.max()])
    ax.plot(x_line, slope * x_line + intercept, "k--", lw=1.5, label=f"R² = {r**2:.3f}")
    ax.set_title(label.replace("\n", " | "))
    ax.set_xlabel("Theoretical Quantiles")
    ax.set_ylabel("Sample Quantiles")
    ax.legend(fontsize=9)

plt.tight_layout()
savefig("08_qq_plots")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — Statistical analysis
# ══════════════════════════════════════════════════════════════════════════════
hr("SECTION 6 — Statistical Analysis")

# ── 6A: Repeated Measures ANOVA (pingouin) ─────────────────────────────────────
print(f"\n── Repeated Measures ANOVA  (n = {len(complete_ids)} complete cases) ──")

rm_anova = pg.rm_anova(
    data=complete,
    dv="median_distance",
    within=["avatar_gender", "avatar_realism"],
    subject="participant_id",
    detailed=True,
    effsize="np2",
)
rm_anova.to_csv(RES_DIR / "rm_anova.csv", index=False)

display_cols = [c for c in ["Source", "F", "ddof1", "ddof2", "p-unc", "np2", "eps"]
                if c in rm_anova.columns]
print(rm_anova[display_cols].round(4).to_string(index=False))

# ── 6B: Linear Mixed Model (statsmodels) ─────────────────────────────────────
print("\n── Linear Mixed Model (random intercepts by participant) ──")

lmm = smf.mixedlm(
    "median_distance ~ C(avatar_gender, Sum) * C(avatar_realism, Sum)",
    data=psum,
    groups=psum["participant_id"],
).fit(reml=True, method="lbfgs")

print(lmm.summary())

# Extract fixed-effects table
fe_table = pd.read_html(lmm.summary().tables[1].as_html(), header=0, index_col=0)[0]
fe_table.to_csv(RES_DIR / "lmm_fixed_effects.csv")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — Post-hoc pairwise comparisons
# ══════════════════════════════════════════════════════════════════════════════
hr("SECTION 7 — Post-hoc Comparisons (Holm correction)")

posthoc = pg.pairwise_tests(
    data=complete,
    dv="median_distance",
    within=["avatar_gender", "avatar_realism"],
    subject="participant_id",
    padjust="holm",
    effsize="cohen",
)
posthoc.to_csv(RES_DIR / "posthoc_all.csv", index=False)

show_cols = [c for c in ["Contrast", "A", "B", "T", "dof", "p-unc", "p-corr", "cohen"] if c in posthoc.columns]
print(posthoc[show_cols].round(4).to_string(index=False))

# Gender and realism marginal contrasts
print("\n── Gender marginal contrast ──")
gender_ph = pg.pairwise_tests(
    data=complete, dv="median_distance", within="avatar_gender",
    subject="participant_id", padjust="holm", effsize="cohen",
)
g_cols = [c for c in ["A", "B", "T", "dof", "p-unc", "p-corr", "cohen"] if c in gender_ph.columns]
print(gender_ph[g_cols].round(4).to_string(index=False))
gender_ph.to_csv(RES_DIR / "posthoc_gender.csv", index=False)

print("\n── Realism marginal contrast ──")
realism_ph = pg.pairwise_tests(
    data=complete, dv="median_distance", within="avatar_realism",
    subject="participant_id", padjust="holm", effsize="cohen",
)
r_cols = [c for c in ["A", "B", "T", "dof", "p-unc", "p-corr", "cohen"] if c in realism_ph.columns]
print(realism_ph[r_cols].round(4).to_string(index=False))
realism_ph.to_csv(RES_DIR / "posthoc_realism.csv", index=False)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — Effect sizes
# ══════════════════════════════════════════════════════════════════════════════
hr("SECTION 8 — Effect Sizes")

# Cohen's d from gender and realism contrasts
male_vals   = complete.loc[complete["avatar_gender"]  == "Male",       "median_distance"].values
female_vals = complete.loc[complete["avatar_gender"]  == "Female",     "median_distance"].values
cs_vals     = complete.loc[complete["avatar_realism"] == "CellShaded", "median_distance"].values
real_vals   = complete.loc[complete["avatar_realism"] == "Realistic",  "median_distance"].values

d_gender  = pg.compute_effsize(male_vals,  female_vals, eftype="cohen")
d_realism = pg.compute_effsize(cs_vals,    real_vals,   eftype="cohen")

# Partial eta-squared from RM-ANOVA
def get_np2(source_name: str) -> float:
    mask = rm_anova["Source"].str.strip() == source_name
    vals = rm_anova.loc[mask, "np2"]
    return float(vals.iloc[0]) if len(vals) else float("nan")

np2_gender   = get_np2("avatar_gender")
np2_realism  = get_np2("avatar_realism")
np2_interact = get_np2("avatar_gender * avatar_realism")

print(f"\n  Cohen's d — Avatar Gender   : {d_gender:.3f}  ({interpret_d(d_gender)})")
print(f"  Cohen's d — Avatar Realism  : {d_realism:.3f}  ({interpret_d(d_realism)})")
print(f"  η²p — Avatar Gender         : {np2_gender:.3f}")
print(f"  η²p — Avatar Realism        : {np2_realism:.3f}")
print(f"  η²p — Gender × Realism      : {np2_interact:.3f}")

effect_df = pd.DataFrame(
    {
        "Effect":         ["Gender", "Realism", "Interaction"],
        "Cohens_d":       [d_gender, d_realism, np.nan],
        "eta_squared_p":  [np2_gender, np2_realism, np2_interact],
        "Interpretation": [interpret_d(d_gender), interpret_d(d_realism), "—"],
    }
)
effect_df.round(4).to_csv(RES_DIR / "effect_sizes.csv", index=False)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9 — Event-level analysis
# ══════════════════════════════════════════════════════════════════════════════
hr("SECTION 9 — Event-Level Analysis")

events_present = [e for e in EVENT_ORDER if e in raw["event"].dropna().unique()]

event_summary = (
    raw.groupby(["avatar_gender", "avatar_realism", "event"])["distance"]
    .agg(N="count", Mean="mean", SD="std", Median="median")
    .reset_index()
)
event_summary.to_csv(RES_DIR / "event_level_summary.csv", index=False)
print(f"\nEvent summary saved  ({len(event_summary)} rows)")

# Fig 09: Box plots by event ───────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
fig.suptitle("Distance by Interaction Event", fontsize=13)
y_cap = raw["distance"].quantile(0.99)

for ax, gender in zip(axes, ["Male", "Female"]):
    sub = raw[raw["avatar_gender"] == gender]
    sns.boxplot(
        data=sub, x="event", y="distance", hue="avatar_realism",
        order=events_present,
        palette={"CellShaded": REALISM_PAL["CellShaded"], "Realistic": REALISM_PAL["Realistic"]},
        width=0.6, fliersize=2, ax=ax,
    )
    ax.set_title(f"{gender} Avatar")
    ax.set_xlabel("Event Phase")
    ax.set_ylabel("Distance (m)" if gender == "Male" else "")
    ax.set_xticklabels(events_present, rotation=20, ha="right")
    ax.set_ylim(0, y_cap * 1.05)
    ax.legend(title="Realism", fontsize=9)

plt.tight_layout()
savefig("09_event_analysis")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 10 — Time-series analysis
# ══════════════════════════════════════════════════════════════════════════════
hr("SECTION 10 — Time-Series Analysis")

raw["time_bin"] = pd.cut(raw["game_time"], bins=40, labels=False)
ts = (
    raw.groupby(["condition", "time_bin"], observed=True)["distance"]
    .mean()
    .reset_index()
)
bin_width = raw["game_time"].max() / 40
ts["time_mid"] = (ts["time_bin"] + 0.5) * bin_width

fig, ax = plt.subplots(figsize=(13, 5))
for cond in COND_ORDER:
    sub = ts[ts["condition"] == cond]
    ax.plot(sub["time_mid"], sub["distance"],
            color=COND_PALETTE[cond], linewidth=2, alpha=0.85,
            label=cond.replace("_", " | "))

ax.set_xlabel("Game Time (seconds)")
ax.set_ylabel("Mean Distance (m)")
ax.set_title("Distance Over Time by Condition")
ax.legend(title="Condition", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)
plt.tight_layout()
savefig("10_time_series")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 11 — Sensitivity analyses
# ══════════════════════════════════════════════════════════════════════════════
hr("SECTION 11 — Sensitivity Analyses")

# 11A: Mean instead of median
print("\n── Sensitivity A: Mean distance (vs median) ──")
mean_rm = pg.rm_anova(
    data=complete,
    dv="mean_distance",
    within=["avatar_gender", "avatar_realism"],
    subject="participant_id",
    detailed=True,
    effsize="np2",
)
show = [c for c in ["Source","F","p-unc","np2","eps"] if c in mean_rm.columns]
print(mean_rm[show].round(4).to_string(index=False))
mean_rm.to_csv(RES_DIR / "sensitivity_mean_distance.csv", index=False)

# 11B: Outlier exclusion (IQR × 1.5)
Q1, Q3 = psum["median_distance"].quantile([0.25, 0.75])
IQR = Q3 - Q1
no_out = psum[
    (psum["median_distance"] >= Q1 - 1.5 * IQR) &
    (psum["median_distance"] <= Q3 + 1.5 * IQR)
]
no_out_ids = (
    no_out.groupby("participant_id")["condition"].nunique()
    .pipe(lambda s: s[s == 4]).index
)
no_out_complete = no_out[no_out["participant_id"].isin(no_out_ids)]

print(f"\n── Sensitivity B: Outlier exclusion ──")
print(f"Removed {len(psum) - len(no_out)} observation-rows; "
      f"{len(no_out_ids)} participants remain with complete data")

if len(no_out_ids) >= 4:
    out_rm = pg.rm_anova(
        data=no_out_complete,
        dv="median_distance",
        within=["avatar_gender", "avatar_realism"],
        subject="participant_id",
        detailed=True,
        effsize="np2",
    )
    show2 = [c for c in ["Source","F","p-unc","np2","eps"] if c in out_rm.columns]
    print(out_rm[show2].round(4).to_string(index=False))
    out_rm.to_csv(RES_DIR / "sensitivity_no_outliers.csv", index=False)
else:
    print("  Too few participants after outlier removal for RM-ANOVA.")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 12 — Summary figure (Fig 00)
# ══════════════════════════════════════════════════════════════════════════════
hr("SECTION 12 — Summary Figure")

fig = plt.figure(figsize=(16, 12))
fig.suptitle("VR Avatar Proximity Study — Key Results", fontsize=16, fontweight="bold", y=0.99)
gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.38)

# A — Interaction plot
ax_a = fig.add_subplot(gs[0, 0])
for gender, grp in int_data.groupby("avatar_gender"):
    color = GENDER_PAL[gender]
    ax_a.plot(grp["avatar_realism"], grp["Mean"],
              marker="o", markersize=9, linewidth=2.5, color=color, label=gender)
    ax_a.errorbar(grp["avatar_realism"], grp["Mean"], yerr=grp["CI95"],
                  fmt="none", color=color, capsize=6, linewidth=1.5)
ax_a.set_title("A. Interaction: Gender × Realism", loc="left", fontsize=10)
ax_a.set_xlabel("Avatar Realism")
ax_a.set_ylabel("Mean Distance (m)")
ax_a.legend(title="Gender", fontsize=8)

# B — Violin
ax_b = fig.add_subplot(gs[0, 1:])
sns.violinplot(
    data=psum, x="condition", y="median_distance",
    order=COND_ORDER, palette=COND_PALETTE,
    inner="box", cut=0, alpha=0.6, ax=ax_b,
)
sns.stripplot(
    data=psum, x="condition", y="median_distance",
    order=COND_ORDER, color="black", alpha=0.35, size=4, ax=ax_b,
)
ax_b.set_xticks(range(len(COND_ORDER)))
ax_b.set_xticklabels(COND_LABELS, fontsize=8)
ax_b.set_title("B. Distribution by Condition", loc="left", fontsize=10)
ax_b.set_xlabel("Condition")
ax_b.set_ylabel("Median Distance (m)")

# C — Statistical results text box
ax_c = fig.add_subplot(gs[1, 0])
ax_c.axis("off")

# Build results text from RM-ANOVA
lines = ["RM-ANOVA Results\n"]
src_map = {
    "avatar_gender": "Gender",
    "avatar_realism": "Realism",
    "avatar_gender * avatar_realism": "Gender × Realism",
}
for src_key, label in src_map.items():
    row = rm_anova[rm_anova["Source"].str.strip() == src_key]
    if not row.empty:
        r = row.iloc[0]
        f_str  = f"{r['F']:.2f}"   if pd.notna(r.get("F"))    else "—"
        p_str  = f"{r['p-unc']:.3f}" if pd.notna(r.get("p-unc")) else "—"
        e_str  = f"{r['np2']:.3f}" if pd.notna(r.get("np2"))  else "—"
        sig    = " *" if r.get("p-unc", 1) < 0.05 else " ns"
        lines.append(f"{label}:\n  F = {f_str}, p = {p_str}{sig}, η²p = {e_str}\n")

lines += [
    "\nEffect Sizes (Cohen's d)",
    f"  Gender  : d = {d_gender:.3f} ({interpret_d(d_gender)})",
    f"  Realism : d = {d_realism:.3f} ({interpret_d(d_realism)})",
]
ax_c.text(0.05, 0.97, "\n".join(lines), va="top", ha="left",
          transform=ax_c.transAxes, fontfamily="monospace", fontsize=9,
          bbox=dict(boxstyle="round,pad=0.5", facecolor="#f0f4ff", edgecolor="#99aacc"))
ax_c.set_title("C. Statistical Summary", loc="left", fontsize=10)

# D — Heatmap
ax_d = fig.add_subplot(gs[1, 1:])
sns.heatmap(
    heatmap_data, annot=True, fmt=".2f", cmap="YlOrRd",
    linewidths=0.4, linecolor="white",
    cbar_kws={"label": "Median Distance (m)", "shrink": 0.65},
    ax=ax_d, annot_kws={"size": 8},
)
ax_d.set_title("D. Participant × Condition Heatmap", loc="left", fontsize=10)
ax_d.set_xticklabels(COND_LABELS, rotation=0, fontsize=8)
ax_d.set_ylabel("Participant ID")

savefig("00_summary_figure")


# ══════════════════════════════════════════════════════════════════════════════
# FINAL CONSOLE REPORT
# ══════════════════════════════════════════════════════════════════════════════
hr("FINAL REPORT")

print(f"""
Study : VR Avatar Proximity
N     : {psum['participant_id'].nunique()} participants  |  complete cases for ANOVA: {len(complete_ids)}
Design: 2 (Gender: Male / Female) × 2 (Realism: CellShaded / Realistic) within-subjects

DESCRIPTIVE STATISTICS
  Condition              Mean (m)   SD      Median    95% CI
  ─────────────────────────────────────────────────────────""")

for _, row in cond_stats.iterrows():
    cond = str(row["condition"]).replace("_", " | ")
    ci   = f"[{row['CI_lower']:.3f}, {row['CI_upper']:.3f}]"
    print(f"  {cond:<22}  {row['Mean']:.3f}    {row['SD']:.3f}    {row['Median']:.3f}    {ci}")

print(f"""
RM-ANOVA""")
for src_key, label in src_map.items():
    row = rm_anova[rm_anova["Source"].str.strip() == src_key]
    if not row.empty:
        r   = row.iloc[0]
        sig = "***" if r["p-unc"] < 0.001 else ("**" if r["p-unc"] < 0.01 else ("*" if r["p-unc"] < 0.05 else "ns"))
        print(f"  {label:<22}: F = {r['F']:.2f},  p = {r['p-unc']:.4f} {sig},  η²p = {r['np2']:.3f}")

print(f"""
EFFECT SIZES
  Avatar Gender   — Cohen's d = {d_gender:.3f}  ({interpret_d(d_gender)})
  Avatar Realism  — Cohen's d = {d_realism:.3f}  ({interpret_d(d_realism)})

OUTPUT FILES
  Figures : {FIG_DIR}
  Results : {RES_DIR}
""")
