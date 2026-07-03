"""
Generates a synthetic calorie efficiency dataset for the assignment.

The dataset simulates individuals with Age, BMI, and two other health
metrics (Activity_Level, Resting_Heart_Rate). The target label
'calorie_efficiency' (efficient / not_efficient) is derived from a
mix of these features plus noise, so the Decision Tree has genuine,
learnable structure rather than pure randomness.
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 400

age = rng.integers(18, 65, size=N)
bmi = np.round(rng.normal(24, 4.5, size=N), 1)
bmi = np.clip(bmi, 15, 40)
activity_level = rng.integers(1, 11, size=N)          # 1 (sedentary) - 10 (very active)
resting_hr = rng.integers(55, 100, size=N)             # beats per minute

# Underlying rule (with noise) used to derive the label:
# Younger age, moderate BMI, higher activity, and lower resting HR
# tend toward "efficient" calorie processing.
score = (
    (-0.03 * age)
    + (-0.15 * np.abs(bmi - 22))
    + (0.25 * activity_level)
    + (-0.05 * (resting_hr - 70))
    + rng.normal(0, 1.2, size=N)
)

label = np.where(score > np.median(score), "efficient", "not_efficient")

df = pd.DataFrame({
    "Age": age,
    "BMI": bmi,
    "Activity_Level": activity_level,
    "Resting_Heart_Rate": resting_hr,
    "calorie_efficiency": label,
})

df.to_csv("calorie_efficiency_dataset.csv", index=False)
print(df.head())
print(df["calorie_efficiency"].value_counts())
