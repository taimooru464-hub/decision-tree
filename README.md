# Decision Tree Classifier — Calorie Efficiency Prediction

**Author:** Qamar Rehan

A machine learning project that uses a Decision Tree Classifier to predict
calorie efficiency (efficient / not efficient) based on health and physical
attributes: Age, BMI, Activity Level, and Resting Heart Rate.

## Project Overview

This project trains a Decision Tree model on a calorie efficiency dataset.
It classifies individuals into two calorie-efficiency categories using
Age, BMI, activity level, and resting heart rate as features. The notebook
covers the full ML pipeline — from data loading to model evaluation.

## Dataset

- **File:** `calorie_efficiency_dataset.csv`
- **Target column:** `calorie_efficiency` (categorical — label encoded:
  `efficient` / `not_efficient`)
- **Features used:** `Age`, `BMI`, `Activity_Level`, `Resting_Heart_Rate`
- **Split:** 75% Training / 25% Testing
- **Size:** 400 samples, generated from a rule combining age, BMI distance
  from a healthy midpoint, activity level, and resting heart rate, plus
  random noise — so the classes are realistically separable but not
  perfectly, which is representative of real health data.

## Project Structure

```
code.ipynb                        ← Main Jupyter Notebook
calorie_efficiency_dataset.csv    ← Input dataset
generate_dataset.py               ← Script used to generate the dataset
README.md                         ← Project documentation
fig1_input_data.png               ← Age vs BMI scatter plot
fig2_decision_tree.png            ← Trained decision tree diagram
fig3_accuracy_vs_depth.png        ← Accuracy vs max_depth curve
```

## How It Works

1. **Load Dataset** — reads the CSV with pandas, shows shape and first 5 rows.
2. **Label Encoding** — converts the text target (`efficient` /
   `not_efficient`) to numeric values using `LabelEncoder`.
3. **Visualize Input Data** — scatter plot of Age vs BMI, one marker style
   per class.
4. **Train/Test Split** — 75% training, 25% testing (`test_size=0.25`,
   `random_state=5`).
5. **Train Decision Tree** — `DecisionTreeClassifier(random_state=0,
   max_depth=4)` to keep the tree shallow and avoid overfitting.
6. **Visualize Decision Tree** — full tree diagram with feature names,
   class names, and color-filled nodes.
7. **Evaluate Performance** — classification report (precision, recall,
   F1-score, support) for both training and test sets.
8. **Compute Accuracy** — training and test accuracy percentages.
9. **Accuracy vs Max Depth** — depths 2–7 are compared to find the point
   where the tree starts overfitting (training accuracy keeps climbing
   while test accuracy flattens or drops).

## Libraries Used

| Library | Purpose |
|---|---|
| numpy | Numerical operations |
| pandas | Data loading and manipulation |
| matplotlib | Plotting and visualization |
| scikit-learn | Decision tree model, splitting, evaluation |

## How to Run

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter notebook code.ipynb
```
(`calorie_efficiency_dataset.csv` should stay in the same folder as the
notebook. Run `generate_dataset.py` first only if you want to regenerate
the CSV with a different random seed.)

## Key Parameters

| Parameter | Value |
|---|---|
| max_depth | 4 (default run) |
| test_size | 0.25 |
| random_state | 0 (model), 5 (split) |

## Results Summary

- Three visualizations are produced: the input data scatter plot, the
  decision tree diagram, and the accuracy-vs-depth curve.
- A classification report is printed for both the training and test sets.
- The accuracy-vs-depth plot helps identify a good `max_depth` — beyond a
  certain depth, training accuracy keeps rising while test accuracy
  plateaus, which signals overfitting.
