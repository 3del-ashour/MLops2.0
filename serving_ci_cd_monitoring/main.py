import os
import logging
from typing import Dict, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import mlflow.pyfunc
import pandas as pd

from .feature_transformer import transform_raw_input

# --- Configuration ---
MODEL_NAME = "sales-quantity-classifier"
MODEL_STAGE = "Production"

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Model Loading ---
class ModelLoader:
    """Handles loading and storing the ML model."""
    def __init__(self):
        self.model = None
        self.load_model()

    def load_model(self):
        """Loads the model from MLflow Model Registry."""
        try:
            logger.info(f"Attempting to load model '{MODEL_NAME}' from stage '{MODEL_STAGE}'...")
            model_uri = f"models:/{MODEL_NAME}/{MODEL_STAGE}"
            self.model = mlflow.pyfunc.load_model(model_uri)
            logger.info("Model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load model from MLflow: {e}")
            raise RuntimeError(f"Critical: Could not load model. Check MLflow server and model registration. Error: {e}")

    def predict(self, features: pd.DataFrame) -> Any:
        """Performs prediction using the loaded model."""
        if self.model is None:
            raise RuntimeError("Model is not loaded.")
        return self.model.predict(features)

# --- API Schema (Serving Contract) ---
class TransactionInput(BaseModel):
    """
    Defines the expected raw input schema for the /predict endpoint,
    matching the raw transaction fields defined in the shared contract.
    """
    Date: str
    BranchID: str
    BranchName: str
    InvoiceNumber: str
    ItemCode: str
    ItemName: str
    QuantitySold: int

class PredictionOutput(BaseModel):
    """Defines the output schema for the /predict endpoint."""
    prediction: str
    confidence: float

# --- Application Initialization ---
app = FastAPI(
    title="MLOps Sales Quantity Classifier Serving API",
    description="Serves the production-ready sales quantity prediction model.",
    version="1.0.0"
)

# Load the model on startup
try:
    model_loader = ModelLoader()
except RuntimeError as e:
    logger.critical(f"Application startup failed: {e}")
    model_loader = None

@app.get("/health")
def health_check():
    """Endpoint to check the health of the API and model loading status."""
    status = {"api_status": "ok"}
    if model_loader and model_loader.model:
        status["model_status"] = "loaded"
    else:
        status["model_status"] = "failed to load"
        status["message"] = "Check logs for MLflow connection or model registration errors."
    return status

@app.post("/predict", response_model=PredictionOutput)
def predict_quantity_class(input_data: TransactionInput):
    """
    Predicts the sales quantity class (LOW, MEDIUM, HIGH) based on raw transaction data.
    """
    if model_loader is None or model_loader.model is None:
        raise HTTPException(status_code=503, detail="Model service is unavailable.")

    try:
        # 1. Convert Pydantic model to dictionary
        raw_data = input_data.model_dump()

        # 2. Apply feature transformation (Must match training logic)
        features_df = transform_raw_input(raw_data)

        # 3. Get prediction
        predictions = model_loader.predict(features_df)

        # 4. Process prediction output
        predicted_class = predictions[0]
        
        # Placeholder for confidence extraction
        confidence = 0.95 

        # 5. Return the result matching the Serving Contract
        return PredictionOutput(
            prediction=predicted_class,
            confidence=confidence
        )

    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error during prediction: {e}")
