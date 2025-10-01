import pickle
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd

# Load the model and encoders
with open('best_churn_model_hybrid.pkl', 'rb') as f:
    model = pickle.load(f)

with open('encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)

app = FastAPI()

# Define the input data structure
class ChurnPredictRequest(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

@app.get("/")
def read_root():
    return {"message": "Customer Churn Prediction API"}

@app.post("/predict")
def predict_churn(request: ChurnPredictRequest):
    # Convert input data to DataFrame
    input_data = request.model_dump()
    input_df = pd.DataFrame([input_data])

    # Encode categorical features
    for column, encoder in encoders.items():
        # Handle potential unseen data during inference (though with limited categories, less likely)
        try:
            input_df[column] = encoder.transform(input_df[column])
        except ValueError as e:
            return {"error": f"Encoding error for column {column}: {e}"}


    # Make prediction
    prediction = model.predict(input_df)[0]
    pred_proba = model.predict_proba(input_df)[0].tolist()

    return {
        "prediction": int(prediction),
        "prediction_probability_no_churn": pred_proba[0],
        "prediction_probability_churn": pred_proba[1]
    }
