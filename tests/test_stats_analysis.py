import pandas as pd
import pytest

from src import stats_analysis as sa


def test_load_clean_shortens_csv_column_names(tmp_path):
    csv_path = tmp_path / "clean.csv"
    pd.DataFrame({name: [1] for name in sa.SHORT_NAMES}).to_csv(csv_path, index=False)

    df = sa.load_clean(csv_path)

    assert df.columns.tolist() == list(sa.SHORT_NAMES.values())


def test_derived_ratio_and_recipe_id():
    ingredients = [200, 50, 50, 150, 5, 1000, 800]
    df = pd.DataFrame(
        [ingredients, ingredients, [200, 50, 50, 180, 5, 1000, 800]],
        columns=sa.INGREDIENTS,
    )
    df["Age"] = [7, 28, 28]

    derived = sa.add_derived(df)

    assert derived["WaterBinder"].tolist() == pytest.approx([0.5, 0.5, 0.6])
    assert derived.loc[0, "Mix"] == derived.loc[1, "Mix"]
    assert derived.loc[0, "Mix"] != derived.loc[2, "Mix"]

def test_28_day_strength_averages_only_rows_at_28_days():
    df = pd.DataFrame(
        {
            "Mix": [0, 0, 0, 1],
            "Age": [7, 28, 28, 28],
            "WaterBinder": [0.5, 0.5, 0.5, 0.6],
            "Strength": [10, 30, 34, 25],
        }
    )

    result = sa.strength_at_28_days(df)

    assert result["Strength"].to_dict() == {0: 32.0, 1: 25.0}

def test_paired_gains_average_repeats_and_exclude_unmatched_recipes():
    df = pd.DataFrame(
        {
            "Mix": [0, 0, 0, 1, 2, 2],
            "Age": [7, 7, 28, 7, 7, 28],
            "Strength": [10, 14, 25, 15, 18, 16],
        }
    )

    gains = sa.paired_strength_gains(df)

    assert gains.to_dict() == {0: 13.0, 2: -2.0}