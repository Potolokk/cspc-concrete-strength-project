"""Part 3 - Statistical analysis of concrete compressive strength.

This script answers two questions.

1. How is the water-to-binder ratio associated with strength at 28 days?
   We use only 28-day measurements so that all recipes are compared at the
   same age. We average repeat measurements of each recipe and use Pearson's
   r to describe the linear association. Binder is cement + slag + fly ash.

2. How does strength change from day 7 to day 28 for the same recipe?
   We average repeat measurements at each age and keep recipes measured on
   both days. For each recipe, we subtract its 7-day strength from its 28-day
   strength. We report the median gain and use a two-sided Wilcoxon signed-rank
   test to test whether the paired differences are centered at zero.

A recipe is identified by its seven ingredient quantities. The script saves
two plots and a statistical summary in the results directory.

Run from the project root with `python src/stats_analysis.py` after generating
the cleaned CSV, or run the full pipeline with `snakemake --cores 1`.
"""

from pathlib import Path

import matplotlib
import pandas as pd
from scipy import stats

matplotlib.use("Agg")  #save plots without opening a window
import matplotlib.pyplot as plt

CLEAN_PATH = Path("data/Clean_Data.csv")
OUT_DIR = Path("results")
TARGET = "Strength"

#the seven ingredient quantities together identify a recipe
INGREDIENTS = [
    "Cement", "Slag", "FlyAsh", "Water", "Superplasticizer", "CoarseAgg", "FineAgg"
]
SHORT_NAMES = {
    "Cement (component 1)(kg in a m^3 mixture)": "Cement",
    "Blast Furnace Slag (component 2)(kg in a m^3 mixture)": "Slag",
    "Fly Ash (component 3)(kg in a m^3 mixture)": "FlyAsh",
    "Water  (component 4)(kg in a m^3 mixture)": "Water",
    "Superplasticizer (component 5)(kg in a m^3 mixture)": "Superplasticizer",
    "Coarse Aggregate  (component 6)(kg in a m^3 mixture)": "CoarseAgg",
    "Fine Aggregate (component 7)(kg in a m^3 mixture)": "FineAgg",
    "Age (day)": "Age",
    "Concrete compressive strength(MPa, megapascals)": TARGET,
}


def load_clean(path=CLEAN_PATH):
    """Read the cleaned CSV and shorten the column names."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.rename(columns=SHORT_NAMES)
    missing = set(INGREDIENTS + ["Age", TARGET]) - set(df.columns) #checking if our csv has all required columns
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    return df #returns the dataframe with short column names


def add_derived(df):
    """Add a recipe ID and the water-to-binder ratio."""
    df = df.copy()
    df["Mix"] = df.groupby(INGREDIENTS).ngroup() #gives an ID for each recipe(identical recipe - same ID, regardless of age/strength)
    binder = df["Cement"] + df["Slag"] + df["FlyAsh"]
    if (binder <= 0).any():
        raise ValueError("Every recipe must have a positive binder mass.")
    df["WaterBinder"] = df["Water"] / binder
    return df


def strength_at_28_days(df):
    """Return one data point per recipe at a fixed age."""
    at_28_days = df.loc[df["Age"] == 28]
    return at_28_days.groupby("Mix")[["WaterBinder", TARGET]].mean()


def paired_strength_gains(df):
    """Return one 28-day minus 7-day strength gain per matched recipe."""
    at_selected_ages = df.loc[df["Age"].isin([7, 28])]
    #average repeat measurements of the same recipe at the same age.
    by_recipe = at_selected_ages.pivot_table(
        index="Mix", columns="Age", values=TARGET, aggfunc="mean"
    )
    paired = by_recipe.reindex(columns=[7, 28]).dropna()
    return paired[28] - paired[7]


def main():
    df = add_derived(load_clean())
    at_28_days = strength_at_28_days(df)
    gains = paired_strength_gains(df)

    if at_28_days[["WaterBinder", TARGET]].nunique().min() < 2: #std(waterbinder) = 0 if the condition is true
        raise ValueError("Pearson correlation needs variation in both 28-day variables.") 
    if gains.empty:
        raise ValueError("No recipe has strength measurements at both 7 and 28 days.")

    #using Pearson's r as a descriptive measure of linear association
    r, _ = stats.pearsonr(at_28_days["WaterBinder"], at_28_days[TARGET])

    #the Wilcoxon test compares within-recipe changes with zero
    #if every change is exactly zero, there is no evidence of a shift
    p_value = stats.wilcoxon(gains).pvalue if gains.ne(0).any() else 1.0 #checks if at least one gain differs from 0 to find p-value, if every difference is 0 -> p-value = 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(at_28_days["WaterBinder"], at_28_days[TARGET], alpha=0.6)
    ax.set_xlabel("Water-to-binder mass ratio")
    ax.set_ylabel("28-day compressive strength (MPa)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "strength_vs_water_binder_28_days.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(gains, bins=20, edgecolor="black")
    ax.axvline(0, linestyle="--", color="black", label="No strength change")
    ax.set_xlabel("28-day minus 7-day compressive strength (MPa)")
    ax.set_ylabel("Number of recipes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "strength_gain_7_to_28_days.png", dpi=160)
    plt.close(fig)

    summary = (
        "Water-to-binder ratio and 28-day strength\n"
        f"Recipes at 28 days: {len(at_28_days)}\n"
        f"Pearson r: {r:.3f}\n\n"
        "Paired comparison of 7-day and 28-day strength\n"
        f"Matched recipes: {len(gains)}\n"
        f"Median strength gain: {gains.median():.2f} MPa\n"
        f"Two-sided Wilcoxon p-value: {p_value:.3e}\n"
    )
    (OUT_DIR / "Statistical_Analysis_Summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()