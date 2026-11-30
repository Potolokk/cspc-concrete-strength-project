rule all:
    input:
        "data/Clean_Data.csv",
        "results/Data_Quality_Summary.txt"
        
rule data:
    input:
        raw="data/Concrete_Data.csv"
    output:
        clean="data/Clean_Data.csv",
        summary="results/Data_Quality_Summary.txt"
    shell:
        "python src/data.py"
