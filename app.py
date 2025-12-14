from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import os

app = Flask(__name__)

# --- Load Model and Training Columns ---
# Ensure the model is available locally before starting the app
model_path = 'models/model.pkl'
if not os.path.exists(model_path):
    # This command will pull the model from DVC remote storage if it's not present
    # Make sure you have DVC initialized and configured
    os.system('dvc pull models/model.pkl.dvc')

model = joblib.load(model_path)

# Load the training columns to ensure input consistency
# This is crucial for one-hot encoding
try:
    X_train = pd.read_csv('data/processed/X_train.csv')
    training_columns = X_train.columns
except FileNotFoundError:
    print("Training data not found. Please run the DVC pipeline first.")
    # Create a dummy structure if file not found to avoid crashing on start
    training_columns = ['bedrooms', 'baths', 'area', 'city_Karachi', 'city_Lahore', 'city_Islamabad']


# --- Web Interface Route ---
@app.route('/', methods=['GET', 'POST'])
def home():
    prediction_text = ""
    if request.method == 'POST':
        try:
            # Get data from the form
            bedrooms = int(request.form['bedrooms'])
            baths = int(request.form['baths'])
            area = float(request.form['area'])
            city = request.form['city']

            # Create a dictionary for the input
            input_data = {
                'bedrooms': [bedrooms],
                'baths': [baths],
                'area': [area],
                'city': [city]
            }
            
            # Convert to DataFrame
            input_df = pd.DataFrame(input_data)
            
            # One-hot encode the categorical features
            input_df = pd.get_dummies(input_df)
            
            # Align columns with the training data
            input_aligned = input_df.reindex(columns=training_columns, fill_value=0)

            # Make prediction
            prediction = model.predict(input_aligned)
            
            # Format the output for display
            output = round(prediction[0], 2)
            prediction_text = f'Predicted Price: PKR {output:,.2f}'

        except Exception as e:
            prediction_text = f'Error: {e}'
    
    # Render the main page, passing the prediction result to the template
    return render_template('index.html', prediction_text=prediction_text)


# --- API Endpoint (Kept for programmatic access) ---
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        input_df = pd.DataFrame([data])
        
        # One-hot encode and align columns
        input_df = pd.get_dummies(input_df)
        input_aligned = input_df.reindex(columns=training_columns, fill_value=0)

        prediction = model.predict(input_aligned)
        return jsonify({'predicted_price': prediction[0]})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)