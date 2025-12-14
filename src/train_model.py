import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib
import json
import os
import numpy as np  # <--- IMPORT NUMPY

def train_model(params_path):
    """Trains the model and saves it."""
    with open(params_path, 'r') as f:
        params = yaml.safe_load(f)

    X_train = pd.read_csv('data/processed/X_train.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').values.ravel()
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_test = pd.read_csv('data/processed/y_test.csv').values.ravel()

    model_params = params['model']['params']
    model = RandomForestRegressor(
        n_estimators=model_params['n_estimators'],
        max_depth=model_params['max_depth'],
        random_state=params['base']['random_seed']
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # --- MODIFIED PART ---
    # Calculate MSE first, then take the square root for RMSE
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    # --- END OF MODIFICATION ---

    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/model.pkl')

    metrics = {'rmse': rmse}
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f)
    print("Model training complete.")

if __name__ == '__main__':
    train_model('params.yaml')