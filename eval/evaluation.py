import pandas as pd
import joblib

# Load trained model and label encoder
model = joblib.load("models/crop_recommendation_model.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

# Five sample input examples
users = pd.DataFrame([
    [90, 42, 43, 20.5, 82.0, 6.5, 202.9],
    [85, 58, 41, 21.0, 80.0, 6.8, 210.0],
    [60, 55, 44, 25.0, 75.0, 6.2, 150.0],
    [40, 60, 30, 28.0, 65.0, 6.7, 100.0],
    [100, 40, 40, 22.0, 85.0, 6.0, 190.0]
], columns=[
    'N', 'P', 'K', 'temperature',
    'humidity', 'ph', 'rainfall'
])

# Generate predictions
predictions = model.predict(users)

# Calculate prediction probabilities
probabilities = model.predict_proba(users)

# Decode predicted crop names
recommended_crops = label_encoder.inverse_transform(predictions)

# Get confidence scores
confidence = probabilities.max(axis=1) * 100

# Display results
results = pd.DataFrame({
    'User': ['User 1', 'User 2', 'User 3', 'User 4', 'User 5'],
    'Recommended Crop': recommended_crops,
    'Confidence (%)': confidence.round(2)
})

print(results)