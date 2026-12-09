import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# Load cleaned concrete dataset
df = pd.read_csv("data/Clean_Data.csv")

print("Concrete dataset shape:", df.shape)
print("First 5 rows:")
print(df.head())

# Separate input variables and target
target = "Concrete compressive strength(MPa, megapascals)"

features = [
    "Cement (component 1)(kg in a m^3 mixture)",
    "Blast Furnace Slag (component 2)(kg in a m^3 mixture)",
    "Fly Ash (component 3)(kg in a m^3 mixture)",
    "Water  (component 4)(kg in a m^3 mixture)",
    "Superplasticizer (component 5)(kg in a m^3 mixture)",
    "Coarse Aggregate  (component 6)(kg in a m^3 mixture)",
    "Fine Aggregate (component 7)(kg in a m^3 mixture)",
    "Age (day)"
]

# 1. Descriptive statistics
print("\n1. Descriptive statistics:")
print(df.describe())

# 2. Histograms: distributions of all variables
columns = features + [target]

fig, axes = plt.subplots(3, 3, figsize=(12, 10))
axes = axes.ravel()

for i, col in enumerate(columns):
    axes[i].hist(df[col], bins=20, edgecolor="black")
    axes[i].set_title(col.split("(")[0].strip())
    axes[i].set_ylabel("Frequency")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "concrete_distributions.png")
print("\n2. Saved distribution plots as 'concrete_distributions.png'")
plt.close()

# 3. Box plots: spread and possible outliers
fig, axes = plt.subplots(3, 3, figsize=(12, 10))
axes = axes.ravel()

for i, col in enumerate(columns):
    axes[i].boxplot(df[col])
    axes[i].set_title(col.split("(")[0].strip())

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "concrete_boxplots.png")
print("3. Saved box plots as 'concrete_boxplots.png'")
plt.close()

# 4. Relationships between each input variable and concrete strength
for col in features:
    plt.figure(figsize=(6, 4))
    plt.scatter(df[col], df[target], alpha=0.6)
    plt.xlabel(col)
    plt.ylabel("Concrete compressive strength (MPa)")
    plt.title(f"Strength vs {col}")
    plt.tight_layout()

    filename = col.split("(")[0].strip().lower().replace(" ", "_")
    plt.savefig(OUTPUT_DIR / f"strength_vs_{filename}.png")
    plt.close()

print("\n4. Saved scatter plots for all input variables.")

# 5. Pearson correlation between each feature and strength
print("\n5. Pearson correlation with concrete strength:")

for col in features:
    corr, _ = stats.pearsonr(df[col], df[target])
    print(
        f"{col}: r = {corr:.4f}"
    )

print("\nEDA completed.")