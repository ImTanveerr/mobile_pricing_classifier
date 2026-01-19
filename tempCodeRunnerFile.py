import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------
# Make sure 'train.csv' is in the same folder as this script
try:
    df = pd.read_csv("train.csv")
except FileNotFoundError:
    print("Error: 'train.csv' not found. Please ensure the dataset is in the folder.")
    exit()

# ---------------------------------------------------------
# 2. DATA CLEANING & FEATURE ENGINEERING
# ---------------------------------------------------------

# Remove duplicates
df = df.drop_duplicates()

# Handle Noisy Data: Replace 0s with Median for px_height and sc_w
cols_to_fix = ['px_height', 'sc_w']
for col in cols_to_fix:
    df[col] = df[col].replace(0, np.nan)
    df[col] = df[col].fillna(df[col].median())

# FEATURE ENGINEERING: Create 'total_resolution'
# This is crucial because your App expects this feature
df['total_resolution'] = df['px_height'] * df['px_width']

# Remove the original height/width columns to avoid multicollinearity
df = df.drop(['px_height', 'px_width'], axis=1)

# Remove Outliers from 'fc' (Front Camera)
Q1 = df['fc'].quantile(0.25)
Q3 = df['fc'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
df = df[(df['fc'] >= lower_bound) & (df['fc'] <= upper_bound)]

# ---------------------------------------------------------
# 3. SPLIT DATA
# ---------------------------------------------------------
X = df.drop('price_range', axis=1)
y = df['price_range']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------------------------------------------
# 4. BUILD PIPELINE
# ---------------------------------------------------------
# Imputer -> Scaler -> Logistic Regression
pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(max_iter=2000, random_state=42))
])

# ---------------------------------------------------------
# 5. GRID SEARCH (Hyperparameter Tuning)
# ---------------------------------------------------------
param_grid = {
    'model__C': [0.1, 1, 10, 100],           # Regularization strength
    'model__solver': ['liblinear', 'lbfgs'], # Optimization algorithms
    'model__penalty': ['l2']                 # Penalty type
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

# Train the model
grid_search.fit(X_train, y_train)

# ---------------------------------------------------------
# 6. SAVE THE BEST MODEL
# ---------------------------------------------------------
final_model = grid_search.best_estimator_
filename = 'Mobile_Price_Classification.pkl'

# Output ONLY the essential info
print(f"Best Grid Search Accuracy: {grid_search.best_score_ * 100:.2f}%")

with open(filename, 'wb') as file:
    pickle.dump(final_model, file)

print(f"Model saved successfully as '{filename}'")