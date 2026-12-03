
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram, Gauge

import json

from database import get_db_connection


app = FastAPI(
    title="Advanced Sentiment Analysis API",
    description="DistilBERT-based three-class sentiment prediction API",
    version="1.0"
)


# ==========================================
# CORS CONFIGURATION
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# PROMETHEUS CUSTOM METRICS
# ==========================================

sentiment_predictions = Counter(
    "sentiment_predictions_total",
    "Total number of sentiment predictions",
    ["sentiment"]
)

prediction_confidence = Histogram(
    "sentiment_prediction_confidence_percent",
    "Distribution of sentiment prediction confidence percentages",
    buckets=[10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
)

model_last_confidence = Gauge(
    "model_last_prediction_confidence_percent",
    "Confidence percentage of the latest prediction"
)

sentiment_history = Gauge(
    "sentiment_predictions_history",
    "Total historical predictions stored in MySQL",
    ["sentiment"]
)

average_confidence_history = Gauge(
    "sentiment_average_confidence_history",
    "Average confidence of all historical predictions"
)

sentiments = ["Negative", "Neutral", "Positive"]


# ==========================================
# REFRESH HISTORICAL METRICS FROM MYSQL
# ==========================================

def refresh_sentiment_metrics():

    connection = None
    cursor = None

    try:
        connection = get_db_connection()
        cursor = connection.cursor()

        counts = {
            sentiment: 0
            for sentiment in sentiments
        }

        cursor.execute("""
            SELECT sentiment, COUNT(*)
            FROM predictions
            GROUP BY sentiment
        """)

        records = cursor.fetchall()

        for sentiment, count in records:
            if sentiment in counts:
                counts[sentiment] = count

        for sentiment, count in counts.items():
            sentiment_history.labels(
                sentiment=sentiment
            ).set(count)

        cursor.execute("""
            SELECT AVG(confidence)
            FROM predictions
        """)

        result = cursor.fetchone()

        avg_confidence = (
            result[0]
            if result and result[0] is not None
            else 0
        )

        average_confidence_history.set(
            float(avg_confidence)
        )

        print("Historical sentiment metrics updated:", counts)
        print("Historical average confidence:", avg_confidence)

    except Exception as error:
        print("Historical metrics error:", error)
        raise

    finally:
        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()


# ==========================================
# LOAD DISTILBERT MODEL LAZILY
# ==========================================

MODEL_PATH = "models/distilbert-sentiment-balanced"

tokenizer = None
model = None


def load_model():

    global tokenizer, model

    if tokenizer is None or model is None:

        # Heavy libraries are imported only when a prediction is requested
        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification
        )

        print("Loading sentiment model...")

        tokenizer = AutoTokenizer.from_pretrained(
            "distilbert-base-uncased"
        )

        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_PATH
        )

        model.eval()

        print("Sentiment model loaded successfully!")


# ==========================================
# REQUEST FORMAT
# ==========================================

class ReviewRequest(BaseModel):
    text: str


# ==========================================
# STARTUP EVENT
# ==========================================

@app.on_event("startup")
def startup_event():

    try:
        refresh_sentiment_metrics()
        print("Historical metrics loaded successfully!")

    except Exception as error:
        print("Unable to load historical metrics:", error)


# ==========================================
# HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Sentiment Analysis API is running!",
        "status": "healthy"
    }


# ==========================================
# PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
def predict(request: ReviewRequest):

    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Review text cannot be empty"
        )

    # Load model only when prediction is requested
    load_model()

    # Import PyTorch only when prediction is requested
    import torch
    import torch.nn.functional as F

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = F.softmax(
            outputs.logits,
            dim=1
        )

        predicted_class = torch.argmax(
            probabilities,
            dim=1
        ).item()

    confidence = probabilities[0][predicted_class].item()

    sentiment = sentiments[predicted_class]

    confidence_percentage = round(
        confidence * 100,
        2
    )

    probability_data = {
        sentiments[i]: round(
            probabilities[0][i].item() * 100,
            2
        )
        for i in range(3)
    }

    connection = None
    cursor = None

    try:
        connection = get_db_connection()
        cursor = connection.cursor()

        query = """
            INSERT INTO predictions
            (review, sentiment, confidence, probabilities)
            VALUES (%s, %s, %s, %s)
        """

        values = (
            text,
            sentiment,
            confidence_percentage,
            json.dumps(probability_data)
        )

        cursor.execute(query, values)
        connection.commit()

        # ==================================
        # UPDATE PROMETHEUS METRICS
        # ==================================

        sentiment_predictions.labels(
            sentiment=sentiment
        ).inc()

        prediction_confidence.observe(
            confidence_percentage
        )

        model_last_confidence.set(
            confidence_percentage
        )

        print("Prediction recorded:", sentiment)
        print("Confidence recorded:", confidence_percentage)

        # Refresh historical database metrics
        refresh_sentiment_metrics()

    except Exception as error:

        if connection:
            connection.rollback()

        print("Database Error:", error)

        raise HTTPException(
            status_code=500,
            detail="Prediction generated, but database saving failed."
        )

    finally:

        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()

    return {
        "review": text,
        "sentiment": sentiment,
        "confidence": confidence_percentage,
        "probabilities": probability_data
    }


# ==========================================
# HISTORY ENDPOINT
# ==========================================

@app.get("/history")
def get_history():

    connection = None
    cursor = None

    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)

        query = """
            SELECT id, review, sentiment, confidence,
                   probabilities, created_at
            FROM predictions
            ORDER BY created_at DESC
        """

        cursor.execute(query)
        records = cursor.fetchall()

        for record in records:

            if isinstance(record["probabilities"], str):
                record["probabilities"] = json.loads(
                    record["probabilities"]
                )

            record["created_at"] = str(
                record["created_at"]
            )

        return {
            "total": len(records),
            "history": records
        }

    except Exception as error:

        print("History Error:", error)

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve prediction history"
        )

    finally:

        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()


# ==========================================
# DELETE PREDICTION ENDPOINT
# ==========================================

@app.delete("/history/{prediction_id}")
def delete_prediction(prediction_id: int):

    connection = None
    cursor = None

    try:
        connection = get_db_connection()
        cursor = connection.cursor()

        cursor.execute(
            "DELETE FROM predictions WHERE id = %s",
            (prediction_id,)
        )

        connection.commit()

        if cursor.rowcount == 0:
            raise HTTPException(
                status_code=404,
                detail="Prediction not found"
            )

        refresh_sentiment_metrics()

        return {
            "message": "Prediction deleted successfully!",
            "deleted_id": prediction_id
        }

    except HTTPException:
        raise

    except Exception as error:

        if connection:
            connection.rollback()

        print("Delete Error:", error)

        raise HTTPException(
            status_code=500,
            detail="Unable to delete prediction"
        )

    finally:

        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()


# ==========================================
# PROMETHEUS INSTRUMENTATION
# ==========================================

Instrumentator().instrument(app).expose(app)
