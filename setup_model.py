"""
setup_model.py
==============
Run this script ONCE to train the model and save the .pkl files
that the Streamlit app needs.

Usage:
    python setup_model.py

This is a condensed version of the full Jupyter notebook pipeline.
"""

import pandas as pd
import numpy as np
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error

print("=" * 55)
print("  Car Price Prediction — Model Setup Script")
print("=" * 55)


# ── 1. Generate / Load Dataset ────────────────────────────────
CURRENT_YEAR = 2026

def make_dataset(n=600):
    np.random.seed(42)
    car_names = [
        'Maruti Swift', 'Honda City', 'Hyundai i20',
        'Toyota Innova', 'Ford EcoSport', 'Tata Nexon',
        'Mahindra Scorpio', 'Renault Duster', 'Volkswagen Polo'
    ]
    fuel_types    = ['Petrol', 'Diesel', 'CNG']
    seller_types  = ['Dealer', 'Individual']
    transmissions = ['Manual', 'Automatic']

    years          = np.random.randint(2005, 2022, n)
    present_price  = np.round(np.random.uniform(2.5, 20.0, n), 2)
    kms_driven     = np.random.randint(5000, 180000, n)
    owner          = np.random.choice([0, 1, 2, 3], n, p=[0.5, 0.3, 0.15, 0.05])
    fuel_type      = np.random.choice(fuel_types, n, p=[0.55, 0.40, 0.05])
    seller_type    = np.random.choice(seller_types, n, p=[0.6, 0.4])
    transmission   = np.random.choice(transmissions, n, p=[0.75, 0.25])
    car_name       = np.random.choice(car_names, n)
    car_age        = CURRENT_YEAR - years

    selling_price = (
        present_price * 0.62
        - car_age * 0.28
        - kms_driven * 0.000012
        - owner * 0.45
        + np.where(fuel_type == 'Diesel', 1.1, 0)
        + np.where(transmission == 'Automatic', 1.3, 0)
        + np.random.normal(0, 0.7, n)
    )
    selling_price = np.clip(selling_price, 0.5, 25.0).round(2)

    return pd.DataFrame({
        'Car_Name'      : car_name,
        'Year'          : years,
        'Selling_Price' : selling_price,
        'Present_Price' : present_price,
        'Kms_Driven'    : kms_driven,
        'Fuel_Type'     : fuel_type,
        'Seller_Type'   : seller_type,
        'Transmission'  : transmission,
        'Owner'         : owner
    })


DATA_FILE = 'car data.csv'
if os.path.exists(DATA_FILE):
    df = pd.read_csv(DATA_FILE)
    print(f"✅  Loaded '{DATA_FILE}'  ({len(df)} rows)")
else:
    df = make_dataset()
    df.to_csv(DATA_FILE, index=False)
    print(f"✅  Generated synthetic dataset  ({len(df)} rows)")


# ── 2. Feature Engineering ────────────────────────────────────
df['Car_Age'] = CURRENT_YEAR - df['Year']
df.drop(columns=['Car_Name', 'Year'], inplace=True)

# Fill any missing values
for col in df.select_dtypes(include='number').columns:
    df[col].fillna(df[col].median(), inplace=True)


# ── 3. Encode Categorical Columns ─────────────────────────────
le = LabelEncoder()
label_encoders = {}

for col in ['Fuel_Type', 'Seller_Type', 'Transmission']:
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = {label: idx for idx, label in enumerate(le.classes_)}
    print(f"  Encoded '{col}': {label_encoders[col]}")


# ── 4. Train / Test Split ─────────────────────────────────────
X = df.drop(columns=['Selling_Price'])
y = df['Selling_Price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ── 5. Train Random Forest ────────────────────────────────────
print("\n⏳ Training Random Forest model...")
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
r2  = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"✅ Model trained!")
print(f"   R² Score : {r2*100:.2f}%")
print(f"   MAE      : ₹{mae:.4f} Lakhs")


# ── 6. Save Artefacts ─────────────────────────────────────────
os.makedirs('plots', exist_ok=True)   # Ensure plots folder exists

with open('car_price_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('label_encoders.pkl', 'wb') as f:
    pickle.dump(label_encoders, f)

with open('feature_columns.pkl', 'wb') as f:
    pickle.dump(list(X.columns), f)

print("\n✅ Saved: car_price_model.pkl")
print("✅ Saved: label_encoders.pkl")
print("✅ Saved: feature_columns.pkl")
print("\n🎉 Setup complete! Now run:  streamlit run app.py")