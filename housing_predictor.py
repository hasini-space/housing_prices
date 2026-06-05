import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================
# 1. DATA LOADING & PREPROCESSING
# ==========================================
print("Loading California Housing dataset...")
california = fetch_california_housing(as_frame=True)
df = california.frame

# Rename target column for clarity (Value is in $100,000s)
df = df.rename(columns={'MedHouseVal': 'Price'})

# Separate features (X) and target (y)
X = df.drop(columns=['Price'])
y = df['Price']

# Split into Training and Testing sets (80/20 split)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features (important for many ML algorithms)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 2. MODEL TRAINING
# ==========================================
print("Training the Random Forest Regressor...")
# Using Random Forest as it handles non-linear relationships well
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train_scaled, y_train)

# ==========================================
# 3. EVALUATION
# ==========================================
y_pred = model.predict(X_test_scaled)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n--- Model Performance ---")
print(f"Root Mean Squared Error (RMSE): ${rmse * 100000:.2f}") 
print(f"R² Score (Variance Explained): {r2:.4f}")

# ==========================================
# 4. FEATURE IMPORTANCE VISUALIZATION
# ==========================================
importances = model.feature_importances_
feature_names = X.columns
forest_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=forest_importances.values, y=forest_importances.index, palette="viridis")
plt.title("Feature Importances in Predicting Housing Prices")
plt.xlabel("Relative Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.savefig("feature_importance.png") # Saves the plot to upload to GitHub
print("\nFeature importance plot saved as 'feature_importance.png'")