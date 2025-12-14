# src/load_data.py

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
import os
import re

def clean_area(area_series):
    """Cleans the area column by converting Kanal and Marla to a single numeric unit (Marla)."""
    cleaned_areas = []
    for area in area_series:
        try:
            area_str = str(area).lower()
            if 'kanal' in area_str:
                # 1 Kanal = 20 Marlas
                num = float(re.findall(r'[\d\.]+', area_str)[0])
                cleaned_areas.append(num * 20)
            elif 'marla' in area_str:
                num = float(re.findall(r'[\d\.]+', area_str)[0])
                cleaned_areas.append(num)
            else:
                # If no unit, assume it's a numeric value already (e.g., from a different source)
                cleaned_areas.append(float(area))
        except (ValueError, IndexError):
            # If conversion fails, append None or a default value like 0
            cleaned_areas.append(None)
    return pd.Series(cleaned_areas, index=area_series.index)


def load_data(data_path, params_path):
    """Loads, cleans, and splits the data."""
    with open(params_path, 'r') as f:
        params = yaml.safe_load(f)

    # Use the correct column names from the dataset
    # You might need to adjust these if your CSV has different headers
    df = pd.read_csv(data_path)
    df.rename(columns={
        'province_name': 'province',
        'locality_name': 'locality',
        'city_name': 'city',
        'property_type': 'property',
    }, inplace=True, errors='ignore')

    # Define features and target based on common columns in such datasets
    # Ensure these columns exist in your CSV: 'bedrooms', 'bathrooms', 'area', 'city', 'price'
    features = ['bedrooms', 'baths', 'area', 'city']
    target = 'price'

    # Check for essential columns
    required_cols = features + [target]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Essential column '{col}' not found in the dataset.")

    df = df[required_cols]

    # --- NEW DATA CLEANING STEP ---
    df['area'] = clean_area(df['area'])
    # --- END OF NEW STEP ---

    df.dropna(inplace=True)

    X = df[features]
    y = df[target]

    # Convert city to a dummy variable
    X = pd.get_dummies(X, columns=['city'], drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=params['data']['test_size'], random_state=params['base']['random_seed']
    )

    os.makedirs('data/processed', exist_ok=True)
    X_train.to_csv('data/processed/X_train.csv', index=False)
    X_test.to_csv('data/processed/X_test.csv', index=False)
    y_train.to_csv('data/processed/y_train.csv', index=False)
    y_test.to_csv('data/processed/y_test.csv', index=False)
    print("Data loading and processing complete.")

if __name__ == '__main__':
    # Adjust the data path if you are using a different filename
    load_data('data/zameen-updated.csv', 'params.yaml')