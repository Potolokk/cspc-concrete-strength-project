"""In this part, we use linear regression to predict concrete compressive strength in MPa 
from seven ingredient quantities and curing age. Our goal is to measure how accurately the 
model predicts strength for recipes it has never seen. Because the same recipe can appear at several ages, 
we split the data by recipe and evaluate the model on measurements from recipes held out during training."""

from sklearn.model_selection import train_test_split

from stats_analysis import INGREDIENTS, TARGET, add_derived, load_clean

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = add_derived(load_clean())  #load the data and assign recipe ids

X = df[INGREDIENTS + ["Age"]]  #select the eight input features
y = df[TARGET]

train_mixes, test_mixes = train_test_split(
    df["Mix"].unique(), test_size=0.2, random_state=42
)  #split recipes so each recipe stays on one side

train_rows = df["Mix"].isin(train_mixes)
test_rows = df["Mix"].isin(test_mixes)

X_train, X_test = X.loc[train_rows], X.loc[test_rows]
y_train, y_test = y.loc[train_rows], y.loc[test_rows]

assert not (train_rows & test_rows).any(), "A row appears in both sets."

print(f"Training: {len(X_train)} rows from {len(train_mixes)} recipes")
print(f"Testing:  {len(X_test)} rows from {len(test_mixes)} recipes")

baseline_pred = np.full(len(y_test), y_train.mean())  #predict the training mean
baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"\nBaseline RMSE: {baseline_rmse:.2f} MPa")
print(f"Linear regression MAE:  {mae:.2f} MPa")
print(f"Linear regression RMSE: {rmse:.2f} MPa")
print(f"Linear regression R²:   {r2:.3f}")

lower = min(y_test.min(), y_pred.min())
upper = max(y_test.max(), y_pred.max())

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_test, y_pred, alpha=0.6)
ax.plot([lower, upper], [lower, upper], "k--", label="Perfect prediction")  # draw y = x
ax.set(xlim=(lower, upper), ylim=(lower, upper))
ax.set_aspect("equal")
ax.set_xlabel("Measured compressive strength (MPa)")
ax.set_ylabel("Predicted compressive strength (MPa)")
ax.legend()
fig.tight_layout()

output_dir = Path("results")
output_dir.mkdir(exist_ok=True)
fig.savefig(output_dir / "ml_actual_vs_predicted.png", dpi=160)
plt.close(fig)


residuals = y_test - y_pred  # measured strength minus predicted strength

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(X_test["Age"], residuals, alpha=0.6)
ax.axhline(0, color="black", linestyle="--")
ax.set_xscale("log")  # spread out the younger ages
ax.set_xlabel("Curing age (days, log scale)")
ax.set_ylabel("Residual (MPa)")
fig.tight_layout()
fig.savefig(output_dir / "ml_residuals_vs_age.png", dpi=160)
plt.close(fig)

errors = X_test[["Age"]].copy()
errors["Residual"] = residuals
errors["AbsoluteError"] = residuals.abs()

errors_by_age = errors.groupby("Age").agg(
    n=("Residual", "size"),
    mean_residual_mpa=("Residual", "mean"),
    mae_mpa=("AbsoluteError", "mean"),
)

errors_by_age.round(2).to_csv(output_dir / "ml_errors_by_age.csv")