from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
from joblib import load
import numpy as np
import pandas as pd
import os
from datetime import datetime
import warnings
import shap

warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = 'airline_satisfaction_secret_key_2024'

# Load models and preprocessing objects
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    model = load(os.path.join(BASE_DIR, '../models/random_forest_model.joblib'))
    scaler = load(os.path.join(BASE_DIR, '../models/scaler.joblib'))
    label_encoders = load(os.path.join(BASE_DIR, '../models/label_encoders.joblib'))
    explainer = shap.TreeExplainer(model)
    print("✓ Models loaded successfully!")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    model = None
    scaler = None
    label_encoders = None
    explainer = None

# Feature columns in correct order (must match training data)
FEATURE_COLUMNS = [
    'Gender', 'Customer Type', 'Age', 'Type of Travel', 'Class',
    'Flight Distance', 'Inflight wifi service', 'Departure/Arrival time convenient',
    'Ease of Online booking', 'Gate location', 'Food and drink', 'Online boarding',
    'Seat comfort', 'Inflight entertainment', 'On-board service', 'Leg room service',
    'Baggage handling', 'Checkin service', 'Inflight service', 'Cleanliness',
    'Departure Delay in Minutes', 'Arrival Delay in Minutes'
]

# Categorical mappings for validation
CATEGORY_MAPPINGS = {
    'Gender': ['Male', 'Female'],
    'Customer Type': ['Loyal Customer', 'disloyal Customer'],
    'Type of Travel': ['Personal Travel', 'Business travel'],
    'Class': ['Eco Plus', 'Business', 'Eco']
}

# Numeric ranges for validation
NUMERIC_RANGES = {
    'Age': (1, 80),
    'Flight Distance': (0, 5000),
    'Departure Delay in Minutes': (-200, 1600),
    'Arrival Delay in Minutes': (0, 1600)
}

# Likert scale features (1-5)
LIKERT_FEATURES = [
    'Inflight wifi service', 'Departure/Arrival time convenient', 'Ease of Online booking',
    'Gate location', 'Food and drink', 'Online boarding', 'Seat comfort',
    'Inflight entertainment', 'On-board service', 'Leg room service',
    'Baggage handling', 'Checkin service', 'Inflight service', 'Cleanliness'
]


def validate_input(data):
    """Validate user input data"""
    errors = []

    # Check if all required fields are present
    for field in FEATURE_COLUMNS:
        if field not in data or data[field] == '':
            errors.append(f"{field} is required")

    # Check categorical fields
    for field, valid_values in CATEGORY_MAPPINGS.items():
        if field in data:
            if data[field] not in valid_values:
                errors.append(f"{field} must be one of: {', '.join(valid_values)}")

    # Check numeric ranges
    for field, (min_val, max_val) in NUMERIC_RANGES.items():
        if field in data:
            try:
                val = float(data[field])
                if not (min_val <= val <= max_val):
                    errors.append(f"{field} must be between {min_val} and {max_val}")
            except ValueError:
                errors.append(f"{field} must be a number")

    # Check Likert scale features (1-5)
    for field in LIKERT_FEATURES:
        if field in data:
            try:
                val = int(data[field])
                if not (1 <= val <= 5):
                    errors.append(f"{field} must be between 1 and 5")
            except ValueError:
                errors.append(f"{field} must be an integer between 1 and 5")

    return errors


def preprocess_input(data):
    """Preprocess user input for prediction"""
    try:
        # Convert to DataFrame
        df = pd.DataFrame([data])

        # Handle missing values (Arrival Delay)
        if 'Arrival Delay in Minutes' in df.columns and pd.isna(df['Arrival Delay in Minutes'].iloc[0]):
            df['Arrival Delay in Minutes'] = df['Arrival Delay in Minutes'].fillna(0)  # Use 0 for missing

        # Apply label encoding to categorical variables
        for col in ['Gender', 'Customer Type', 'Type of Travel', 'Class']:
            if col in df.columns and col in label_encoders:
                df[col] = label_encoders[col].transform(df[col].astype(str))

        # Ensure all columns are in correct order and present
        df = df[FEATURE_COLUMNS]

        # Convert to numeric and handle any invalid values
        df = df.apply(pd.to_numeric, errors='coerce').fillna(0)

        # Apply scaling
        if scaler:
            df_scaled = scaler.transform(df)
        else:
            df_scaled = df.values

        return df_scaled, None

    except Exception as e:
        return None, str(e)


def get_prediction_confidence(prediction_proba):
    """Get prediction confidence and class"""
    prediction_proba = np.array(prediction_proba)
    if prediction_proba.ndim == 1:
        prediction_proba = prediction_proba.reshape(1, -1)
    
    confidence = float(np.max(prediction_proba[0]))
    predicted_class = int(np.argmax(prediction_proba[0]))

    # Handle NaN values
    if np.isnan(confidence):
        confidence = 0.5

    # Get the actual class label
    actual_class = model.classes_[predicted_class]
    
    # Convert to human readable
    prediction_text = "Satisfied" if actual_class == 1 else "Dissatisfied"

    # Handle probabilities based on number of classes
    if prediction_proba.shape[1] == 1:
        if actual_class == 1:
            probabilities = {'dissatisfied': 0.0, 'satisfied': 1.0}
        else:
            probabilities = {'dissatisfied': 1.0, 'satisfied': 0.0}
    else:
        prob_diss = float(prediction_proba[0][0])
        prob_sat = float(prediction_proba[0][1])
        if np.isnan(prob_diss):
            prob_diss = 0.5
        if np.isnan(prob_sat):
            prob_sat = 0.5
        probabilities = {
            'dissatisfied': prob_diss,
            'satisfied': prob_sat
        }

    return {
        'prediction': prediction_text,
        'confidence': confidence,
        'probabilities': probabilities
    }


def get_key_drivers(input_data):
    """Get key drivers based on feature importance"""
    # This is a simplified version - in production you'd use actual feature importance
    key_features = [
        {'feature': 'Cleanliness', 'importance': 0.154},
        {'feature': 'Inflight entertainment', 'importance': 0.128},
        {'feature': 'On-board service', 'importance': 0.098},
        {'feature': 'Seat comfort', 'importance': 0.092},
        {'feature': 'Leg room service', 'importance': 0.085}
    ]
    return key_features


@app.route('/')
def home():
    """Home page with prediction form"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Get form data
        data = {}
        for key in request.form:
            if key in FEATURE_COLUMNS:
                data[key] = request.form[key]

        # Validate input
        errors = validate_input(data)
        if errors:
            for error in errors:
                flash(error, 'error')
            return redirect(url_for('home'))

        # Preprocess input
        processed_data, error = preprocess_input(data)
        if error:
            flash(f"Preprocessing error: {error}", 'error')
            return redirect(url_for('home'))

        # Make prediction
        if model is None:
            flash("Model not loaded. Please check model files.", 'error')
            return redirect(url_for('home'))

        prediction_proba = model.predict_proba(processed_data)
        result = get_prediction_confidence(prediction_proba)

        # Compute SHAP explanations
        try:
            if explainer:
                shap_values = explainer.shap_values(processed_data)
                if isinstance(shap_values, list):
                    # Binary classification case
                    shap_explanations = []
                    for i, feature in enumerate(FEATURE_COLUMNS):
                        shap_val = shap_values[1][0][i]  # for satisfied class
                        shap_explanations.append({
                            'feature': feature,
                            'shap_value': float(shap_val),
                            'contribution': 'positive' if shap_val > 0 else 'negative'
                        })
                else:
                    # Single class case
                    shap_explanations = []
                    for i, feature in enumerate(FEATURE_COLUMNS):
                        shap_val = shap_values[0][i]
                        shap_explanations.append({
                            'feature': feature,
                            'shap_value': float(shap_val),
                            'contribution': 'positive' if shap_val > 0 else 'negative'
                        })
                # Sort by absolute shap value for importance
                key_drivers = sorted(shap_explanations, key=lambda x: abs(x['shap_value']), reverse=True)[:10]
            else:
                key_drivers = get_key_drivers(data)
                shap_explanations = []
        except Exception as e:
            print(f"SHAP error: {e}")
            key_drivers = get_key_drivers(data)
            shap_explanations = []

        # Generate actionable recommendations
        recommendations = []
        if result['prediction'] == 'Dissatisfied':
            # Suggest improving features that contributed negatively
            negative_features = [feat for feat in shap_explanations if feat['shap_value'] < 0]
            negative_features.sort(key=lambda x: x['shap_value'])  # most negative first
            for feat in negative_features[:5]:
                current_rating = data.get(feat['feature'], 'N/A')
                if feat['feature'] in LIKERT_FEATURES:
                    rec = f"Improve {feat['feature']} (currently rated {current_rating}/5)"
                else:
                    rec = f"Consider adjusting {feat['feature']} (current: {current_rating})"
                recommendations.append(rec)
        else:
            # Highlight positive factors
            positive_features = [feat for feat in shap_explanations if feat['shap_value'] > 0]
            positive_features.sort(key=lambda x: x['shap_value'], reverse=True)
            recommendations = [f"Great job on {feat['feature']}!" for feat in positive_features[:5]]

        # Store prediction for results page
        prediction_data = {
            'result': result,
            'key_drivers': key_drivers,
            'shap_explanations': shap_explanations,
            'recommendations': recommendations,
            'input_data': data,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        return render_template('result.html', **prediction_data)

    except Exception as e:
        flash(f"Prediction error: {str(e)}", 'error')
        return redirect(url_for('home'))


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.get_json()

        # Validate input
        errors = validate_input(data)
        if errors:
            return jsonify({'error': 'Validation failed', 'details': errors}), 400

        # Preprocess and predict
        processed_data, error = preprocess_input(data)
        if error:
            return jsonify({'error': f'Preprocessing failed: {error}'}), 500

        prediction_proba = model.predict_proba(processed_data)
        result = get_prediction_confidence(prediction_proba)

        # Compute SHAP explanations
        try:
            if explainer:
                shap_values = explainer.shap_values(processed_data)
                if isinstance(shap_values, list):
                    # Binary classification case
                    shap_explanations = []
                    for i, feature in enumerate(FEATURE_COLUMNS):
                        shap_val = shap_values[1][0][i]  # for satisfied class
                        shap_explanations.append({
                            'feature': feature,
                            'shap_value': float(shap_val),
                            'contribution': 'positive' if shap_val > 0 else 'negative'
                        })
                else:
                    # Single class case
                    shap_explanations = []
                    for i, feature in enumerate(FEATURE_COLUMNS):
                        shap_val = shap_values[0][i]
                        shap_explanations.append({
                            'feature': feature,
                            'shap_value': float(shap_val),
                            'contribution': 'positive' if shap_val > 0 else 'negative'
                        })
                key_drivers = sorted(shap_explanations, key=lambda x: abs(x['shap_value']), reverse=True)[:10]
            else:
                key_drivers = get_key_drivers(data)
                shap_explanations = []
        except Exception as e:
            print(f"SHAP error: {e}")
            key_drivers = get_key_drivers(data)
            shap_explanations = []

        # Generate actionable recommendations
        recommendations = []
        if result['prediction'] == 'Dissatisfied':
            negative_features = [feat for feat in shap_explanations if feat['shap_value'] < 0]
            negative_features.sort(key=lambda x: x['shap_value'])
            for feat in negative_features[:5]:
                current_rating = data.get(feat['feature'], 'N/A')
                if feat['feature'] in LIKERT_FEATURES:
                    rec = f"Improve {feat['feature']} (currently rated {current_rating}/5)"
                else:
                    rec = f"Consider adjusting {feat['feature']} (current: {current_rating})"
                recommendations.append(rec)
        else:
            positive_features = [feat for feat in shap_explanations if feat['shap_value'] > 0]
            positive_features.sort(key=lambda x: x['shap_value'], reverse=True)
            recommendations = [f"Great job on {feat['feature']}!" for feat in positive_features[:5]]

        return jsonify({
            'prediction': result['prediction'],
            'confidence': result['confidence'],
            'probabilities': result['probabilities'],
            'key_drivers': key_drivers,
            'shap_explanations': shap_explanations,
            'recommendations': recommendations
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/about')
def about():
    """About page with model information"""
    return render_template('about.html')


@app.route('/features')
def features():
    """Feature importance visualization"""
    return render_template('features.html')


@app.route('/api/docs')
def api_docs():
    """API documentation"""
    return render_template('api_docs.html')


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)