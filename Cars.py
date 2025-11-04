# -------------------------------------------------------------
# USED CAR PRICE ANALYSIS & PREDICTION
# -------------------------------------------------------------

# 1️ Import Required Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# -------------------------------------------------------------
# 2️ Load Dataset
# -------------------------------------------------------------
# Change the filename as per your dataset
df = pd.read_csv("Car details v3.csv", encoding='latin1')

print("Dataset loaded successfully!")
print("Shape:", df.shape)
print(df.head())

# -------------------------------------------------------------
# 3️ Data Cleaning and Preprocessing
# -------------------------------------------------------------
print("\nChecking for missing values:")
print(df.isnull().sum())

df = df.dropna()

# Drop unnecessary columns if they exist
if 'torque' in df.columns:
    df = df.drop(['torque'], axis=1)

# Encode categorical variables
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

print("\nData after encoding:")
print(df.head())

# -------------------------------------------------------------
# 4️ Exploratory Data Analysis (Visualizations)
# -------------------------------------------------------------
plt.figure(figsize=(8,5))
sns.histplot(df['selling_price'], bins=30, kde=True)
plt.title("Distribution of Selling Price")
plt.xlabel("Selling Price")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(8,5))
sns.scatterplot(x='year', y='selling_price', data=df, hue='fuel', palette='viridis')
plt.title("Selling Price vs Year (Colored by Fuel Type)")
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x='transmission', y='selling_price', data=df)
plt.title("Price Distribution by Transmission Type")
plt.show()

# -------------------------------------------------------------
# 5️ Feature Selection and Splitting
# -------------------------------------------------------------
X = df.drop(['selling_price'], axis=1)
y = df['selling_price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------------------------------------
# 6️ Model Training
# -------------------------------------------------------------
# Linear Regression
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)

# Random Forest Regressor
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# -------------------------------------------------------------
# 7️ Model Evaluation
# -------------------------------------------------------------
def evaluate_model(name, y_test, y_pred):
    print(f"\n{name} Evaluation:")
    print(f"R2 Score: {r2_score(y_test, y_pred):.3f}")
    print(f"MAE: {mean_absolute_error(y_test, y_pred):.2f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")

evaluate_model("Linear Regression", y_test, y_pred_lr)
evaluate_model("Random Forest", y_test, y_pred_rf)

# -------------------------------------------------------------
# 8️ Compare Actual vs Predicted Prices
# -------------------------------------------------------------
predictions_df = pd.DataFrame({
    'Actual Price': y_test.values,
    'Predicted Price (Random Forest)': y_pred_rf,
    'Predicted Price (Linear Regression)': y_pred_lr
})

print("\nFirst 10 Actual vs Predicted Prices:")
print(predictions_df.head(10))

# Plot comparison
plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred_rf, color='blue', alpha=0.6)
plt.title("Actual vs Predicted Selling Prices (Random Forest)")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.show()

# -------------------------------------------------------------
# 9️ Feature Importance (Random Forest)
# -------------------------------------------------------------
feat_importances = pd.Series(rf.feature_importances_, index=X.columns)
feat_importances.nlargest(10).plot(kind='barh', color='skyblue')
plt.title("Top 10 Important Features Affecting Price")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.show()

# -------------------------------------------------------------
# 10 Predict Selling Price for a New Car (Fixed Version)
# -------------------------------------------------------------

# Check what features the model expects
print("\nColumns used during training:")
print(list(X.columns))

# Create new car data (make sure all columns are present)
new_car = pd.DataFrame({
    'name': [5],
    'year': [2018],
    'km_driven': [35000],
    'fuel': [2],
    'seller_type': [1],
    'transmission': [0],
    'owner': [0],
    'mileage': [18.0],
    'engine': [1200],
    'max_power': [82],
    'seats': [5]
})

# Predict
predicted_price = rf.predict(new_car)[0]
print(f"\nPredicted Selling Price for the New Car: Rs. {predicted_price:,.2f}")
