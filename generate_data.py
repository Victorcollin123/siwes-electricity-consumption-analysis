"""Generate the raw worked-example dataset.

180 days of daily electricity-consumption records for Olisa Power Tech,
with the realistic mess the report's cleaning stage handles:
mixed date formats, missing values and duplicate rows.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
dates = pd.date_range("2026-01-01", periods=180, freq="D")
equipment = ["Generator", "Air Conditioner", "Computer Systems", "Lighting", "Workshop Tools"]
base = {"Generator": 95, "Air Conditioner": 70, "Computer Systems": 45, "Lighting": 25, "Workshop Tools": 60}

rows = []
for d in dates:
    temp = 26 + 6 * np.sin((d.day_of_year / 365) * 2 * np.pi) + rng.normal(0, 1.5)
    for eq in equipment:
        units = base[eq] + 1.8 * (temp - 28) + rng.normal(0, base[eq] * 0.12)
        rows.append({"date": d, "equipment": eq, "units_kwh": round(max(units, 5), 1),
                     "temperature_c": round(temp, 1)})

df = pd.DataFrame(rows)

# Messiness, on purpose: mixed date formats, missing values, duplicates.
# NOTE: convert the date column to plain strings FIRST — assigning
# "DD/MM/YYYY" strings back into a datetime column makes pandas silently
# re-parse them month-first and corrupt the dates.
df["date"] = df["date"].dt.strftime("%Y-%m-%d")
mask = rng.random(len(df)) < 0.35
df.loc[mask, "date"] = df.loc[mask, "date"].apply(
    lambda s: pd.to_datetime(s).strftime("%d/%m/%Y"))
df.loc[rng.random(len(df)) < 0.01, "units_kwh"] = np.nan
df = pd.concat([df, df.sample(6, random_state=7)], ignore_index=True)

df.to_csv("data/electricity_consumption.csv", index=False)
print(f"Wrote {len(df)} raw records to data/electricity_consumption.csv")
