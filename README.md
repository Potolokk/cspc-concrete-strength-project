# cspc-concrete-strength-project
# Analyzing and Predicting Concrete Compressive Strength from Mix Composition and Curing Age

We used concrete mix composition and curing age to study compressive strength. The statistics compare recipes at a fixed age and track strength changes within the same recipe. The regression estimates how accurately we can predict strength for recipes held out of training.

## How to run

From the project root, where the `Snakefile` is located:

```bash
conda env create -f environment.yml
conda activate cspc-project
python -m pytest
snakemake --cores 1
```

If you already have the project environment, update it with `conda env update -f environment.yml`. The raw CSV is in `data/Concrete_Data.csv`. Snakemake writes the cleaned CSV to `data/Clean_Data.csv` and the summaries and figures to `results/`.

## Data

We used the **UCI Concrete Compressive Strength** dataset by I-Cheng Yeh. The raw dataset has **1,030 measurements**. It has no missing values. We removed **25 exact duplicate rows**, leaving **1,005 measurements from 427 distinct recipes**. A recipe is defined by its seven ingredient quantities. The same recipe can have measurements at several ages. [Dataset and citation](https://doi.org/10.24432/C5PK67)

| Variable | Meaning | Unit |
|---|---|---|
| `Cement` | Cement | kg/m³ |
| `Slag` | Blast furnace slag | kg/m³ |
| `FlyAsh` | Fly ash | kg/m³ |
| `Water` | Water | kg/m³ |
| `Superplasticizer` | Superplasticizer | kg/m³ |
| `CoarseAgg` | Coarse aggregate | kg/m³ |
| `FineAgg` | Fine aggregate | kg/m³ |
| `Age` | Curing age | days |
| `Strength` | Measured compressive strength | MPa |

## What we built

| Script | What it does |
|---|---|
| `src/data.py` | Cleans and validates the CSV, then records duplicates, missing values, descriptive statistics, and potential outliers. |
| `src/eda.py` | Creates histograms, boxplots, and scatter plots of each input against strength. |
| `src/stats_analysis.py` | Compares water-to-binder ratio with 28-day strength and tests paired strength gains from day 7 to day 28. |
| `src/ml.py` | Splits the data by recipe, fits linear regression, compares it with a baseline, and analyzes test errors. |

## 1. Exploring the data

We used histograms to see how the measurements were distributed and boxplots to show their spread. The scatter plots show how strength varies with individual inputs across the dataset. In the age plot, measurements at the same age have different strengths because the points include many mix compositions.

[Data quality summary](results/Data_Quality_Summary.txt) · [Histograms](results/concrete_distributions.png) · [Boxplots](results/concrete_boxplots.png) · [Strength versus age](results/strength_vs_age.png) · [Strength versus cement](results/strength_vs_cement.png)

## 2. Statistical analysis

### Water-to-binder ratio and 28-day strength

We calculated the water-to-binder mass ratio as `water / (cement + slag + fly ash)`. We kept only 28-day measurements so every recipe was compared at the same age. We averaged repeated measurements within each recipe before calculating Pearson's correlation.

Across **416 recipes**, Pearson's **r = −0.760**. Recipes with a higher water-to-binder ratio tended to have lower 28-day strength. The coefficient describes the association in this dataset.

![Water-to-binder ratio versus 28-day strength](results/strength_vs_water_binder_28_days.png)

### Strength change from day 7 to day 28

We kept recipes measured at both ages and averaged any repeated measurements for each recipe and age. Each matched recipe contributed one difference, calculated as 28-day strength minus 7-day strength.

We used a two-sided **Wilcoxon signed-rank test**. The null hypothesis was that the distribution of paired differences was symmetric around zero. Across **114 matched recipes**, the median gain was **12.78 MPa**, and the test gave **p = 1.918 × 10⁻²⁰**. This is below 0.05, so we rejected the null hypothesis. The positive median shows the direction of the observed change.

![Distribution of paired strength gains](results/strength_gain_7_to_28_days.png)

[Statistical analysis summary](results/Statistical_Analysis_Summary.txt)

## 3. Supervised learning - linear regression

We used the seven ingredient quantities and age as inputs and strength in MPa as the target. We randomly split the **unique recipes** with a test fraction of 0.20 and seed 42, then assigned every measurement of a recipe to the same set. This lets us evaluate predictions for **unseen recipes**.

| Set | Unique recipes | Measurements |
|---|---:|---:|
| Training | 341 | 800 |
| Testing | 86 | 205 |

The baseline predicts the mean strength of the training set for every test measurement. The regression fits a separate coefficient for each input using the training set. The fitted equation, with rounded coefficients, is:

```
predicted strength = -29.24555
                     + 0.11769 × cement
                     + 0.09758 × slag
                     + 0.08400 × fly ash
                     - 0.12572 × water
                     + 0.42431 × superplasticizer
                     + 0.01872 × coarse aggregate
                     + 0.02249 × fine aggregate
                     + 0.10326 × age
```

The prediction is in MPa. Each ingredient coefficient is in MPa per kg/m³, and the age coefficient is in MPa per day. The coefficients describe how the fitted prediction changes when one input varies and the other inputs are held fixed.

| Model | Test RMSE (MPa) | Test MAE (MPa) | Test R² |
|---|---:|---:|---:|
| Training-mean baseline | 17.81 | — | — |
| Linear regression | 10.72 | 8.48 | 0.637 |

Linear regression reduced test RMSE by about **40%** relative to the baseline. Each point in the next figure is one measurement from a held-out recipe. The dashed line represents a perfect prediction.

![Measured versus predicted compressive strength](results/ml_actual_vs_predicted.png)

## 4. Scientific interpretation and visualization

We calculated residuals as **measured strength minus predicted strength**. A negative residual means the model overpredicted strength. A positive residual means it underpredicted strength. We plotted residuals against curing age on a log scale to make the younger ages easier to distinguish.

![Test residuals by curing age](results/ml_residuals_vs_age.png)

| Curing age | Test measurements | Mean residual (MPa) | Interpretation |
|---|---:|---:|---|
| 3 days | 30 | −14.69 | Overprediction |
| 7 days | 28 | −7.58 | Overprediction |
| 28 days | 84 | +3.77 | Underprediction |
| 90 days | 9 | +10.97 | Underprediction |

The model tended to predict too much strength at early ages and too little at some later ages. The change in residual sign suggests that a constant increase per day misses part of the age–strength pattern. The matched-recipe analysis also shows a substantial change between 7 and 28 days. At a common age, the water-to-binder result shows how recipe composition is associated with strength.

Some of the oldest ages have only one held-out measurement. The error at those ages describes an individual prediction. Also, every reported model score comes from one recipe split with seed 42. [Full error table by age](results/ml_errors_by_age.csv)

## 5. Snakemake and tests

The `data` rule produces the clean CSV. The `eda`, `stats`, and `ml` rules use it to build the outputs requested by `rule all`.

| Check | Observed result |
|---|---|
| `python -m pytest` | All four statistics tests passed. |
| `snakemake --cores 1` in a clean copy | Rebuilt the cleaned data, summaries, and figures from the raw CSV. |
| Repeat the workflow without edits | Snakemake reported `Nothing to be done`. |

The tests cover column names, recipe IDs, the water-to-binder ratio, averaging repeated measurements, and matching recipes across ages.

## Conclusion

The paired comparison showed a **12.78 MPa median strength gain** from day 7 to day 28. At 28 days, a higher water-to-binder ratio was associated with lower strength. Linear regression improved on the training-mean baseline for unseen recipes, reaching a **test RMSE of 10.72 MPa**. The residual plot showed that the error depended on curing age, especially for the youngest measurements.

## Team contributions

| Team member | Contribution |
|---|---|
| Shahrizad Miralayeva | Worked with her partner across all sections of the report, sharing equal responsibility for data processing, theoretical analysis, and writing. They prepared the figures together and finalized the report. |
| Deniz Mustafayeva | Contributed to the Pearson correlation and paired Wilcoxon analyses, their unit tests and Snakemake integration, and the corresponding report section. Also helped implement and evaluate linear regression on held-out recipes and analyze prediction errors by curing age. |
| Darya Huseynova | Loaded the dataset with pandas, checked for missing values and duplicates, inspected outliers, and verified data types. Documented the preprocessing decisions and implemented reusable functions in `src/data.py` that Snakemake runs to produce the cleaned dataset and data quality summary. |
| Maryam Gasimli | Worked on all sections of the report, contributed to the figures, organized the research findings, and helped review and finalize the report. |
| Davud Rzayev | Implemented the Pearson correlation between water-to-binder ratio and 28-day strength and the Wilcoxon signed-rank test for strength gains from 7 to 28 days. Added unit tests, integrated the analysis into Snakemake, and wrote the corresponding report section. |
| Narmin Azimzada | responsible for Exploratory Data Analysis: loading and inspecting the cleaned concrete dataset, calculating descriptive statistics, creating histograms, box plots and scatter plots to examine variable distributions and relationships with concrete compressive strength, and calculating Pearson correlation coefficients for the input features. Also generated and saved the visualizations and contributed to the analysis of the results.|

## Reference

- Yeh, I.-C. (1998). **Concrete Compressive Strength** [Dataset]. UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C5PK67)