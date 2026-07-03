import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
"""# Decision Tree Classifier — Calorie Efficiency Prediction

**Author:** Qamar Rehan

A Decision Tree Classifier that predicts whether a person's calorie
processing is *efficient* or *not efficient* based on Age, BMI, activity
level, and resting heart rate."""
))

cells.append(nbf.v4.new_code_cell(
"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report"""
))

cells.append(nbf.v4.new_markdown_cell("## 1. Load Dataset"))
cells.append(nbf.v4.new_code_cell(
"""df = pd.read_csv('calorie_efficiency_dataset.csv')
print("Dataset Shape:", df.shape)
print("\\nFirst 5 rows:")
df.head()"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 2. Label Encoding
The target column `calorie_efficiency` holds text labels
(`efficient` / `not_efficient`). These are converted to numeric
values with `LabelEncoder` so the classifier can use them."""
))
cells.append(nbf.v4.new_code_cell(
"""le = LabelEncoder()
df['calorie_efficiency_encoded'] = le.fit_transform(df['calorie_efficiency'])

print("Label Encoding:")
for idx, cls in enumerate(le.classes_):
    print(f"  '{cls}' --> {idx}")"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 3. Visualize Input Data (Age vs BMI)
A scatter plot of Age vs BMI, split by class, gives a quick sense of
whether the two classes are visually separable on just these two features."""
))
cells.append(nbf.v4.new_code_cell(
"""class0 = df[df['calorie_efficiency_encoded'] == 0]
class1 = df[df['calorie_efficiency_encoded'] == 1]

plt.figure(figsize=(7, 5))
plt.scatter(class0['Age'], class0['BMI'], marker='x', c='black',
            label=le.classes_[0])
plt.scatter(class1['Age'], class1['BMI'], marker='o', facecolors='none',
            edgecolors='black', label=le.classes_[1])
plt.xlabel('Age')
plt.ylabel('BMI')
plt.title('Input Data — Age vs BMI')
plt.legend()
plt.tight_layout()
plt.savefig('fig1_input_data.png', dpi=120)
plt.show()"""
))

cells.append(nbf.v4.new_markdown_cell("## 4. Train / Test Split (75% / 25%)"))
cells.append(nbf.v4.new_code_cell(
"""feature_cols = ['Age', 'BMI', 'Activity_Level', 'Resting_Heart_Rate']
X = df[feature_cols].values
y = df['calorie_efficiency_encoded'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=5)

print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples:  {X_test.shape[0]}")"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 5. Train Decision Tree
`max_depth=4` keeps the tree shallow enough to avoid overfitting on
this small dataset."""
))
cells.append(nbf.v4.new_code_cell(
"""classifier = DecisionTreeClassifier(random_state=0, max_depth=4)
classifier.fit(X_train, y_train)
print("Model trained successfully.")"""
))

cells.append(nbf.v4.new_markdown_cell("## 6. Visualize the Decision Tree"))
cells.append(nbf.v4.new_code_cell(
"""plt.figure(figsize=(16, 8))
plot_tree(classifier, feature_names=feature_cols, class_names=list(le.classes_),
          filled=True, rounded=True, fontsize=9)
plt.title('Decision Tree (Training Dataset)')
plt.tight_layout()
plt.savefig('fig2_decision_tree.png', dpi=120)
plt.show()"""
))

cells.append(nbf.v4.new_markdown_cell("## 7. Evaluate Performance"))
cells.append(nbf.v4.new_code_cell(
"""y_train_pred = classifier.predict(X_train)
y_test_pred = classifier.predict(X_test)

print("Classifier performance on TRAINING dataset\\n")
print(classification_report(y_train, y_train_pred, target_names=list(le.classes_)))

print("Classifier performance on TEST dataset\\n")
print(classification_report(y_test, y_test_pred, target_names=list(le.classes_)))"""
))

cells.append(nbf.v4.new_markdown_cell("## 8. Compute Accuracy"))
cells.append(nbf.v4.new_code_cell(
"""train_accuracy = 100.0 * classifier.score(X_train, y_train)
test_accuracy = 100.0 * classifier.score(X_test, y_test)

print(f"Training Accuracy: {train_accuracy:.2f} %")
print(f"Test Accuracy:     {test_accuracy:.2f} %")"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 9. Accuracy vs Max Depth
Testing several `max_depth` values shows where the tree starts to
overfit (training accuracy keeps rising while test accuracy plateaus
or drops)."""
))
cells.append(nbf.v4.new_code_cell(
"""depth_values = [2, 3, 4, 5, 6, 7]
train_accs, test_accs = [], []

for d in depth_values:
    clf = DecisionTreeClassifier(random_state=0, max_depth=d)
    clf.fit(X_train, y_train)
    train_accs.append(100.0 * clf.score(X_train, y_train))
    test_accs.append(100.0 * clf.score(X_test, y_test))

plt.figure(figsize=(7, 5))
plt.plot(depth_values, train_accs, 'o-', label='Training Accuracy')
plt.plot(depth_values, test_accs, 'o-', label='Test Accuracy')
plt.xlabel('Max Depth')
plt.ylabel('Accuracy (%)')
plt.title('Accuracy vs Max Depth')
plt.legend()
plt.tight_layout()
plt.savefig('fig3_accuracy_vs_depth.png', dpi=120)
plt.show()"""
))

nb['cells'] = cells
with open('code.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Notebook written.")
