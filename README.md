# DSC293 Data Science Fundamentals — All Five Scenarios

**Student Name:** Usama Sadique  
**Registration No.:** FA25-BMD-006  
**Course:** DSC293 — Data Science Fundamentals  
**Campus:** COMSATS University Islamabad, Sahiwal Campus

## Project overview
This repository contains the analysis of all five scenarios in the DSC293 assignment, using the five supplied CSV datasets. Each scenario is processed through the required tasks A–I.

## Scenarios included
1. Supermarket sales and profitability
2. University cafeteria financial performance
3. E-commerce and digital marketing
4. Stock market returns and financial risk
5. Household budgets and savings

## Repository structure
```text
DSC293-Assignment-FA25-BMD-006/
├── README.md
├── requirements.txt
├── run_all.py
├── analysis.ipynb
├── DATASET_INSPECTION.md
├── PROJECT_STATUS.txt
├── data/                 # Original and cleaned CSV files
├── src/analysis.py       # Analysis tasks A–I for all five scenarios
└── results/
    ├── figures/          # Generated charts
    ├── tables/           # Statistical result tables
    └── analysis_log.txt  # Analysis run log
```

## Run instructions
1. Install Python 3.10 or newer.
2. Open a terminal in this repository folder.
3. Install dependencies: `pip install -r requirements.txt`.
4. Run the complete analysis: `python run_all.py`.
5. Open `analysis.ipynb` in Jupyter Notebook or VS Code for the notebook workflow.
6. Review cleaned datasets in `data/` and charts/tables in `results/`.

## Analysis coverage (A–I)
- **A — Data understanding and cleaning:** dimensions, data types, missing values, duplicates, validation and cleaning notes.
- **B — Financial calculations:** scenario-specific measures and formulas.
- **C — Descriptive statistics:** mean, median, mode where meaningful, quartiles, IQR, variance, standard deviation, P90 and skewness.
- **D — Visualizations:** histograms, box plots, comparison charts, scatter plots and time-series charts where applicable.
- **E — Anomalies and ranking:** five-number summary, IQR fences, Z-scores, outlier flags and ranked observations.
- **F — Probability:** empirical probabilities, fitted-normal estimates and distribution diagnostics where applicable.
- **G — Correlation and regression:** Pearson correlations, fitted models, R-squared and assignment-specific predictions.
- **H — Trend/group analysis:** scenario-specific time-series or cross-sectional comparisons.
- **I — What-if analysis:** required scenario changes, quantified differences and recommendations.

## Important notes
- Outliers are flagged for review and are not automatically removed; genuine observations should be retained.
- Correlation does not establish causation, and regression predictions should be interpreted within the observed data context.
- The stock dataset is hypothetical and does not provide real-world investment advice.
- Verify the generated results and interpretations against the assignment instructions before submission.

## GitHub submission
Create the GitHub repository with this exact name: `DSC293-Assignment-FA25-BMD-006`. Upload the contents of this folder (not only the ZIP file). Suggested commits:
1. `Add project structure and original datasets`
2. `Complete A-I analysis for all five scenarios`
3. `Add analysis results, charts and tables`

Ensure the instructor can access the repository and submit its URL through the designated channel.
