from fastapi import FastAPI
import pickle
import numpy as np

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Create API app
app = FastAPI()

# Home route
@app.get("/")

def home():

    return {
        "message": "Credit Risk Prediction API Running"
    }

# Prediction route
@app.post("/predict")

def predict(

    LIMIT_BAL: float,
    SEX: int,
    EDUCATION: int,
    MARRIAGE: int,
    AGE: int,
    PAY_0: int,
    PAY_2: int,
    PAY_3: int,
    PAY_4: int,
    PAY_5: int,
    PAY_6: int,
    BILL_AMT1: float,
    BILL_AMT2: float,
    BILL_AMT3: float,
    BILL_AMT4: float,
    BILL_AMT5: float,
    BILL_AMT6: float,
    PAY_AMT1: float,
    PAY_AMT2: float,
    PAY_AMT3: float,
    PAY_AMT4: float,
    PAY_AMT5: float,
    PAY_AMT6: float

):

    input_data = np.array([[

        LIMIT_BAL,
        SEX,
        EDUCATION,
        MARRIAGE,
        AGE,
        PAY_0,
        PAY_2,
        PAY_3,
        PAY_4,
        PAY_5,
        PAY_6,
        BILL_AMT1,
        BILL_AMT2,
        BILL_AMT3,
        BILL_AMT4,
        BILL_AMT5,
        BILL_AMT6,
        PAY_AMT1,
        PAY_AMT2,
        PAY_AMT3,
        PAY_AMT4,
        PAY_AMT5,
        PAY_AMT6

    ]])

    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)

    result = (

        "High Risk"

        if prediction[0] == 1

        else "Low Risk"

    )

    return {

        "Prediction": result,

        "Default Probability":
        round(float(probability[0][1] * 100), 2)

    }