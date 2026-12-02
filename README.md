# Electricity Consumption Analysis — SIWES Project

A working Python project built on what I learnt during my SIWES at
**Olisa Power Tech, Nnewi**: data transformation, data analysis, Big Data
concepts and Machine Learning, using Python with Pandas, NumPy, Matplotlib
and scikit-learn.

## What it does

It analyses 180 days of daily electricity-consumption records (date,
equipment, units consumed in kWh, temperature) and runs the full workflow
from Chapters 3.2–3.5 of my SIWES report:

1. **Data transformation** — standardises mixed date formats, removes
   duplicate records, fills missing values with the equipment median,
   drops invalid readings, and groups daily records into monthly totals.
2. **Descriptive analysis** — mean, median and standard deviation of
   consumption for each equipment type.
3. **Regression** — Linear Regression predicts daily consumption from
   temperature and equipment type; evaluated with mean absolute error.
4. **Classification** — Decision Tree labels each day high-demand or
   low-demand; evaluated with accuracy, precision, recall and F1-score.
5. **Clustering** — K-Means (k=3) groups similar usage days, visualised
   with PCA.
6. **Visualisation** — monthly trend line, equipment comparison bar chart,
   and a cluster scatter plot, saved in `charts/`.

## How to run

```bash
cd siwes-defence-project
venv/bin/python generate_data.py      # creates data/electricity_consumption.csv
venv/bin/python electricity_analysis.py
```

Charts are saved to `charts/` (monthly_trend.png, equipment_mean.png,
clusters.png). A ready-made virtual environment is included in `venv/`
(Python 3.12, pandas, numpy, matplotlib, scikit-learn).

## Note on the data

The records are synthetic worked-example data, modelled on the
electricity-consumption example in the report — not live company records.
The project demonstrates the methods; the report documents the concepts.
