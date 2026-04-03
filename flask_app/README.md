# Airline Passenger Satisfaction Predictor

A comprehensive web application that predicts airline passenger satisfaction using machine learning. Built with Flask, featuring an attractive Bootstrap UI and a REST API for integration.

## 🚀 Features

- **Real-time Predictions**: Get instant satisfaction predictions based on passenger survey data
- **High Accuracy**: Random Forest model with 96.16% accuracy and 0.9596 ROC-AUC score
- **Web Interface**: Beautiful, responsive Bootstrap UI for easy interaction
- **REST API**: JSON API for programmatic access
- **Feature Importance**: Visual analysis of what drives passenger satisfaction
- **Input Validation**: Comprehensive validation with helpful error messages
- **Confidence Scores**: Prediction confidence and probability distributions

## 📊 Model Performance

- **Algorithm**: Random Forest Classifier
- **Accuracy**: 96.16%
- **ROC-AUC**: 0.9596
- **Features**: 23 passenger survey variables
- **Training Data**: 103,904 passenger surveys

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- pip package manager

### Setup
1. Clone or download the project
2. Navigate to the flask_app directory:
   ```bash
   cd flask_app
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Ensure model files are in place:
   - `models/random_forest_model.joblib`
   - `models/scaler.joblib`
   - `models/label_encoders.joblib`

## 🚀 Running the Application

### Development Mode
```bash
python app.py
```
The application will be available at `http://localhost:5000`

### Production Mode
```bash
gunicorn --bind 0.0.0.0:8000 app:app
```

## 📁 Project Structure

```
flask_app/
├── app.py                    # Main Flask application
├── requirements.txt          # Python dependencies
├── models/                   # Saved ML models and preprocessors
│   ├── random_forest_model.joblib
│   ├── scaler.joblib
│   └── label_encoders.joblib
└── templates/                # HTML templates
    ├── base.html            # Base template with navigation
    ├── index.html           # Home page with prediction form
    ├── result.html          # Prediction results page
    ├── about.html           # Model information page
    ├── features.html        # Feature importance visualization
    └── api_docs.html        # API documentation
```

## 🔧 API Usage

### Endpoint
```
POST /api/predict
```

### Request Format
```json
{
  "Gender": "Female",
  "Age": 35,
  "Customer Type": "Loyal Customer",
  "Type of Travel": "Business travel",
  "Class": "Business",
  "Flight Distance": 2500,
  "Inflight wifi service": 4,
  "Departure/Arrival time convenient": 4,
  "Ease of Online booking": 5,
  "Gate location": 4,
  "Food and drink": 4,
  "Online boarding": 5,
  "Seat comfort": 4,
  "Inflight entertainment": 4,
  "On-board service": 5,
  "Leg room service": 4,
  "Baggage handling": 4,
  "Checkin service": 5,
  "Inflight service": 4,
  "Cleanliness": 5,
  "Departure Delay in Minutes": 15,
  "Arrival Delay in Minutes": 10
}
```

### Response Format
```json
{
  "prediction": "Satisfied",
  "confidence": 0.96,
  "probabilities": {
    "dissatisfied": 0.04,
    "satisfied": 0.96
  },
  "key_drivers": [
    {
      "feature": "Cleanliness",
      "importance": 0.154
    }
  ]
}
```

### Python Example
```python
import requests
import json

url = "http://localhost:5000/api/predict"
headers = {"Content-Type": "application/json"}

data = {
    "Gender": "Female",
    "Age": 35,
    "Customer Type": "Loyal Customer",
    "Type of Travel": "Business travel",
    "Class": "Business",
    "Flight Distance": 2500,
    "Inflight wifi service": 4,
    "Departure/Arrival time convenient": 4,
    "Ease of Online booking": 5,
    "Gate location": 4,
    "Food and drink": 4,
    "Online boarding": 5,
    "Seat comfort": 4,
    "Inflight entertainment": 4,
    "On-board service": 5,
    "Leg room service": 4,
    "Baggage handling": 4,
    "Checkin service": 5,
    "Inflight service": 4,
    "Cleanliness": 5,
    "Departure Delay in Minutes": 15,
    "Arrival Delay in Minutes": 10
}

response = requests.post(url, headers=headers, data=json.dumps(data))
result = response.json()
```

## 🎯 Input Features

### Personal Information
- **Gender**: Male, Female
- **Age**: 1-80 years
- **Customer Type**: Loyal Customer, disloyal Customer

### Travel Information
- **Type of Travel**: Business travel, Personal Travel
- **Class**: Business, Economy, First Class
- **Flight Distance**: 0-5000 km

### Service Ratings (1-5 scale)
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

### Operational Factors
- **Departure Delay in Minutes**: -200 to 1600 minutes
- **Arrival Delay in Minutes**: 0 to 1600 minutes

## 🚀 Deployment Options

### Heroku
1. Create a Heroku app
2. Set buildpack to Python
3. Deploy the flask_app directory
4. Ensure model files are included in deployment

### Docker
```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 5000

CMD ["python", "app.py"]
```

### AWS/GCP/Azure
Deploy as a containerized application or use their serverless functions.

## 📈 Model Training

The model was trained on airline passenger satisfaction survey data with the following preprocessing:

1. **Label Encoding**: Categorical variables (Gender, Customer Type, etc.)
2. **Standard Scaling**: Numeric features
3. **Feature Selection**: All 23 survey features included
4. **Class Balancing**: Handled imbalanced satisfaction classes

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 📞 Support

For questions or issues:
- Check the API documentation at `/api/docs`
- Review the model information at `/about`
- Examine feature importance at `/features`

## 🔄 Updates

- **v1.0**: Initial release with Random Forest model
- Complete web interface and REST API
- Comprehensive input validation and error handling
- Feature importance visualization
- Production-ready deployment configuration