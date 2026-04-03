# Airline Passenger Satisfaction - Web App Components Analysis

## Overview
This document outlines all important components from the Jupyter notebook that should be incorporated into a Flask web application for predicting airline passenger satisfaction.

---

## 1. DATA PIPELINE COMPONENTS

### 1.1 Input Data
- **Training Dataset**: `train.csv` (103,904 rows × 25 columns)
- **Test Dataset**: `test_df` (25,976 rows × 25 columns)

### 1.2 Key Features to Collect from User
```python
Categorical Features:
- Gender (2 classes: Male, Female)
- Customer Type (2 classes: Loyal, Disloyal)
- Type of Travel (2 classes: Personal, Business)
- Class (3 classes: Economy, Business, First Class)

Numeric Features (Service Ratings - Likert Scale 1-5):
- Inflight wifi service
- Departure/Arrival time convenient
- Ease of Online booking
- Gate location
- Food and drink
- Online boarding
- Seat comfort
- Inflight entertainment
- On-board service
- Leg room service
- Baggage handling
- Checkin service
- Inflight service
- Cleanliness

Numeric Features (Operational):
- Age
- Flight Distance
- Departure Delay in Minutes
- Arrival Delay in Minutes
```

### 1.3 Target Variable
- **Satisfaction**: 2 classes (Satisfied/Dissatisfied after label encoding)

---

## 2. DATA PREPROCESSING STEPS

### 2.1 Missing Value Handling
```python
# Arrival Delay in Minutes - Fill with median
median_arrival_delay = train_df['Arrival Delay in Minutes'].median()
```

### 2.2 Outlier Handling (IQR Method)
```python
# For each numeric column:
Q1 = data[col].quantile(0.25)
Q3 = data[col].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
# Cap values to bounds
data[col] = data[col].clip(lower_bound, upper_bound)
```

### 2.3 Label Encoding
```python
from sklearn.preprocessing import LabelEncoder

# Categorical columns requiring encoding:
categorical_cols = ['Gender', 'Customer Type', 'Type of Travel', 'Class']

label_encoders = {}  # Store for later predictions
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col].astype(str))
    label_encoders[col] = le  # Save encoder for new predictions
```

### 2.4 Feature Dropping (Non-predictive)
```python
columns_to_drop = ['id', 'Unnamed: 0']
data = data.drop(columns=columns_to_drop)
```

### 2.5 Feature Scaling
```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # Store scaler for prediction
```

---

## 3. MODELS TRAINED & PERFORMANCE

### 3.1 Best Model: Random Forest
```python
from sklearn.ensemble import RandomForestClassifier

best_model = RandomForestClassifier(
    max_depth=16,
    min_samples_leaf=1,
    min_samples_split=2,
    n_estimators=100,
    random_state=12345
)

# Performance:
# ROC_AUC: ~0.96
# Processing Time: Reasonable & acceptable
```

### 3.2 Alternative Models Trained
1. **Logistic Regression**
   - Params: penalty='elasticnet', l1_ratio=0.5, solver='saga'
   - Pros: Fast, interpretable
   - Cons: Lower ROC_AUC

2. **Decision Tree**
   - Params: max_depth=12, max_features='sqrt'
   - Pros: Fast, interpretable
   - Cons: Lower ROC_AUC

3. **XGBoost**
   - Params: n_estimators=500, max_depth=16
   - Pros: Good accuracy
   - Cons: Complex, longer training

4. **SVM**
   - Params: kernel='rbf', C=1, gamma='scale'
   - Pros: Good accuracy
   - Cons: Slowest processing time

---

## 4. IMPORTANT ARTIFACTS FOR FLASK APP

### 4.1 Trained Model & Transformer Files (joblib) Needed
```python
import joblib

# Load these in flask_app/app.py:
model = joblib.load('../models/random_forest_model.joblib')
scaler = joblib.load('../models/scaler.joblib')
label_encoders = joblib.load('../models/label_encoders.joblib')
```

### 4.2 Label Encoder Mappings (as stored in joblib)
```python
# Required for inverse transform and request preprocessing:
label_encoders = {
    'Gender': LabelEncoder,           # Male/Female
    'Customer Type': LabelEncoder,    # Loyal customer/Disloyal customer
    'Type of Travel': LabelEncoder,   # Personal travel/Business travel
    'Class': LabelEncoder,            # Economy/Business/First
    'satisfaction': LabelEncoder      # Dissatisfied/Satisfied
}
```

### 4.3 File locations in repository
- `models/random_forest_model.joblib` (trained classifier)
- `models/scaler.joblib` (StandardScaler fitted on training data)
- `models/label_encoders.joblib` (LabelEncoder objects for categorical fields)


### 4.3 Feature Importance Information
```python
# Top features driving prediction (from Random Forest):
# 1. Cleanliness
# 2. Inflight entertainment
# 3. On-board service
# 4. Seat comfort
# 5. Leg room service
# ... (and 18 more features)
```

---

## 5. FLASK WEB APP STRUCTURE

### 5.1 Prediction Function Template
```python
def predict_satisfaction(user_input):
    """
    Takes user input, preprocesses, and returns satisfaction prediction
    
    Input: Dictionary with 23 features
    Output: Satisfaction prediction (Satisfied/Dissatisfied) + probability
    """
    # 1. Validate input
    # 2. Encode categorical variables
    # 3. Handle outliers (cap if needed)
    # 4. Scale numeric features
    # 5. Make prediction with best_model
    # 6. Return result with confidence
```

### 5.2 API Endpoints Needed
```
1. GET  /                       - Home page with form
2. POST /predict                - Accept form data & return prediction
3. GET  /about                  - Information about the model
4. GET  /features               - Feature importance visualization
5. GET  /api/predict            - API endpoint (JSON input/output)
```

### 5.3 Input Validation Rules
```python
# Numeric ranges:
Age: 1-80
Flight Distance: 0-5000
Departure Delay: -200 to 1600 minutes
Arrival Delay: 0-1600 minutes

# Likert scales (Service ratings):
1-5 scale for all service features

# Categorical validation:
Gender: ['Male', 'Female']
Customer Type: ['Loyal Customer', 'disloyal Customer']
Type of Travel: ['Personal Travel', 'Business travel']
Class: ['Business', 'Economy', 'First Class']
```

### 5.4 Output Format
```json
{
    "prediction": "Satisfied",
    "confidence": 0.96,
    "probability_satisfied": 0.96,
    "probability_dissatisfied": 0.04,
    "key_drivers": [
        {"feature": "Cleanliness", "importance": 0.154},
        {"feature": "Inflight entertainment", "importance": 0.128},
        {"feature": "On-board service", "importance": 0.098}
    ]
}
```

---

## 6. STATISTICAL INFO FOR DISPLAY

### 6.1 Dataset Statistics
- **Total Passengers Analyzed**: 103,904
- **Satisfaction Distribution**: 
  - Dissatisfied: ~54%
  - Satisfied: ~46%

### 6.2 Feature Correlations with Satisfaction
```python
# Strong positive correlations are important to highlight in UI
# Features most predictive of satisfaction should be emphasized
```

### 6.3 Model Accuracy Metrics
```python
# Display on dashboard:
- Accuracy: ~96%
- ROC_AUC Score: ~0.96
- Precision, Recall, F1-Score for each class
```

---

## 7. PREPROCESSING PARAMETERS TO TRACK

### 7.1 Numeric Bounds (For IQR Capping)
```python
# Store these for consistency when processing new predictions:
bounds = {
    'Age': (Q1, Q3, lower_bound, upper_bound),
    'Flight Distance': (Q1, Q3, lower_bound, upper_bound),
    'Departure Delay in Minutes': (Q1, Q3, lower_bound, upper_bound),
    'Arrival Delay in Minutes': (Q1, Q3, lower_bound, upper_bound),
    # ... and other numeric columns
}
```

### 7.2 Median Values
```python
# For handling missing values:
arrival_delay_median = train_df['Arrival Delay in Minutes'].median()
```

---

## 8. REQUIRED LIBRARIES FOR FLASK APP

```python
# Core
flask
pandas
numpy
scikit-learn
xgboost

# Data handling
pickle
json

# Validation
wtforms
email-validator

# Visualization (optional)
matplotlib
seaborn
plotly

# Development
python-dotenv
gunicorn (for production)
```

---

## 9. CONFIGURATION MANAGEMENT

### 9.1 Model Paths
```python
MODEL_PATH = 'models/model_rf.pkl'
SCALER_PATH = 'models/scaler.pkl'
ENCODERS_PATH = 'models/label_encoders.pkl'
```

### 9.2 Constants
```python
FEATURE_COLUMNS = ['Gender', 'Customer Type', 'Age', ...]
LIKERT_SCALE_MIN = 1
LIKERT_SCALE_MAX = 5
CATEGORIES = {
    'Gender': ['Male', 'Female'],
    'Customer Type': ['Loyal Customer', 'disloyal Customer'],
    'Type of Travel': ['Personal Travel', 'Business travel'],
    'Class': ['Business', 'Economy', 'First Class']
}
```

---

## 10. ERROR HANDLING & EDGE CASES

- **Missing values**: Fill with median (Arrival Delay)
- **Out-of-range values**: Cap using IQR bounds
- **Invalid categorical values**: Validate against known categories
- **Model errors**: Return user-friendly error message
- **Prediction confidence threshold**: Flag low-confidence predictions

---

## 11. DATABASE CONSIDERATIONS (Optional)

### 9.1 Store Prediction History
```sql
CREATE TABLE predictions (
    id INTEGER PRIMARY KEY,
    timestamp DATETIME,
    user_features JSON,
    prediction VARCHAR(50),
    confidence FLOAT,
    actual_outcome VARCHAR(50)  -- For model improvement
)
```

### 9.2 Feedback Collection
```sql
CREATE TABLE feedback (
    id INTEGER PRIMARY KEY,
    prediction_id INTEGER,
    user_rating VARCHAR(50),
    feedback_text TEXT
)
```

---

## 12. SECURITY CONSIDERATIONS

1. **Input validation** - Sanitize all user inputs
2. **Rate limiting** - Prevent API abuse
3. **CSRF protection** - Use Flask-WTF for forms
4. **Data privacy** - Don't store sensitive passenger data
5. **HTTPS** - Use SSL certificates in production

---

## SUMMARY FOR WEB APP DEVELOPMENT

**Key Items to Implement:**
1. ✅ Load & serve Random Forest model
2. ✅ Implement preprocessing pipeline (encoding, scaling, outlier handling)
3. ✅ Create user input form with 23 features
4. ✅ Build prediction endpoint
5. ✅ Display results with confidence & key drivers
6. ✅ Show model performance metrics
7. ✅ Add feature importance visualization
8. ✅ Implement error handling & validation
9. ✅ Store prediction history (optional)
10. ✅ Create API documentation

**Best Model to Deploy**: Random Forest (ROC_AUC: 0.96)
