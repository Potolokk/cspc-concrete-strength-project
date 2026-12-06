rule all:
    input:
        "data/Clean_Data.csv",
        "results/Data_Quality_Summary.txt",
        "results/Statistical_Analysis_Summary.txt"
        
rule data:
    input:
        raw="data/Concrete_Data.csv"
    output:
        clean="data/Clean_Data.csv",
        summary="results/Data_Quality_Summary.txt"
    shell:
        "python src/data.py"

rule stats:
    input:
        clean="data/Clean_Data.csv",
        script="src/stats_analysis.py"
    output:
        summary="results/Statistical_Analysis_Summary.txt",
        heatmap="results/correlation_heatmap.png",
        laws="results/empirical_laws.png",
        regression="results/regression_check.png",
        factors="results/factor_summary.png",
        pearson="results/correlation_matrix_pearson.csv",
        spearman="results/correlation_matrix_spearman.csv"
    shell:
        "python src/stats_analysis.py"
