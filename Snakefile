EDA_SCATTER_PLOTS = expand(
    "results/strength_vs_{feature}.png",
    feature=[
        "cement", "blast_furnace_slag", "fly_ash", "water",
        "superplasticizer", "coarse_aggregate", "fine_aggregate", "age"
    ],
)

rule all:
    input:
        "data/Clean_Data.csv",
        "results/Data_Quality_Summary.txt",
        "results/concrete_distributions.png",
        "results/concrete_boxplots.png",
        EDA_SCATTER_PLOTS,
        "results/Statistical_Analysis_Summary.txt",
        "results/strength_vs_water_binder_28_days.png",
        "results/strength_gain_7_to_28_days.png",
        "results/ml_actual_vs_predicted.png",
        "results/ml_residuals_vs_age.png",
        "results/ml_errors_by_age.csv",

rule data:
    input:
        raw="data/Concrete_Data.csv",
        script="src/data.py",
    output:
        clean="data/Clean_Data.csv",
        summary="results/Data_Quality_Summary.txt",
    shell:
        "python {input.script:q}"

rule eda:
    input:
        clean="data/Clean_Data.csv",
        script="src/eda.py",
    output:
        distributions="results/concrete_distributions.png",
        boxplots="results/concrete_boxplots.png",
        scatters=EDA_SCATTER_PLOTS,
    shell:
        "python {input.script:q}"

rule stats:
    input:
        clean="data/Clean_Data.csv",
        script="src/stats_analysis.py",
    output:
        summary="results/Statistical_Analysis_Summary.txt",
        ratio="results/strength_vs_water_binder_28_days.png",
        gain="results/strength_gain_7_to_28_days.png",
    shell:
        "python {input.script:q}"

rule ml:
    input:
        clean="data/Clean_Data.csv",
        script="src/ml.py",
        stats_script="src/stats_analysis.py",
    output:
        plot="results/ml_actual_vs_predicted.png",
        residuals="results/ml_residuals_vs_age.png",
        errors="results/ml_errors_by_age.csv",
    shell:
        "python {input.script:q}"