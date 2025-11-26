from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import numpy as np
from PIL import Image
import io, json, os
import tensorflow as tf
from contextlib import asynccontextmanager
from datetime import datetime

# Get absolute paths based on this file's location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # src/api/
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))  # plant_disease_detection/
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
UI_DIR = os.path.join(PROJECT_ROOT, "src", "ui")

print(f"📁 Project root: {PROJECT_ROOT}")
print(f"📁 Models directory: {MODELS_DIR}")
print(f"📁 UI directory: {UI_DIR}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model during application startup
    try:
        load_model()
    except Exception as e:
        print(f"⚠️ Error during model load in lifespan: {e}")
    yield
    # No shutdown actions for now

app = FastAPI(title="Plant Disease Classification API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, 
    allow_origins=["*"], 
    allow_methods=["*"], 
    allow_headers=["*"]
)

# Serve static files
if os.path.exists(UI_DIR):
    app.mount("/static", StaticFiles(directory=UI_DIR), name="static")

# Global
model = None
idx_to_class = {}
start_time = datetime.now()
prediction_count = 0
retrain_status = {"status": "idle"}


def load_model():
    global model, idx_to_class
    
    # List all files in models directory
    if os.path.exists(MODELS_DIR):
        print(f"📂 Files in models folder: {os.listdir(MODELS_DIR)}")
    else:
        print(f"❌ Models directory not found: {MODELS_DIR}")
        return
    
  
    
    model_files = [
    "fixed_model.keras",      
    "fixed_model.h5",
    "best_model.keras", 
    "plant_disease_model.h5"
    ]
    for filename in model_files:
        path = os.path.join(MODELS_DIR, filename)
        if os.path.exists(path):
            try:
                print(f"🔄 Attempting to load: {path}")
                model = tf.keras.models.load_model(path, compile=False)
                print(f"✅ Model loaded: {path}")
                break
            except Exception as e:
                print(f"❌ Failed to load {path}: {e}")
                continue
    
    if model is None:
        print("⚠️ No model could be loaded!")
    
    # Load class mapping
    class_mapping_path = os.path.join(MODELS_DIR, "class_mapping.json")
    if os.path.exists(class_mapping_path):
        with open(class_mapping_path) as f:
            data = json.load(f)
            # Handle different possible formats
            if 'idx_to_class' in data:
                idx_to_class.update({int(k): v for k, v in data['idx_to_class'].items()})
            else:
                # Maybe the file is directly a mapping
                idx_to_class.update({int(k): v for k, v in data.items()})
        print(f"✅ Class mapping loaded: {len(idx_to_class)} classes")
    else:
        print(f"⚠️ Class mapping not found: {class_mapping_path}")


# Note: `@app.on_event("startup")` is deprecated in favor of the lifespan handler above.


@app.get("/")
def serve_frontend():
    index_path = os.path.join(UI_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    
    return {
        "message": "Plant Disease Classification API",
        "version": "1.0.0",
        "model_loaded": model is not None,
        "endpoints": {"docs": "/docs", "health": "/health", "predict": "/predict"}
    }


@app.get("/health")
def health():
    return {
        "status": "healthy" if model else "degraded", 
        "model_loaded": model is not None,
        "classes_loaded": len(idx_to_class)
    }


@app.get("/metrics")
def metrics():
    return {
        "predictions": prediction_count,
        "uptime_seconds": (datetime.now() - start_time).total_seconds(),
        "retrain_status": retrain_status["status"],
        "model_loaded": model is not None
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    global prediction_count
    
    if model is None:
        raise HTTPException(503, "Model not loaded")
    
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")
    
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert('RGB').resize((224, 224))
        img_array = np.expand_dims(np.array(img) / 255.0, axis=0)
        
        preds = model.predict(img_array, verbose=0)[0]
        top_idx = np.argsort(preds)[-5:][::-1]
        prediction_count += 1
        
        return {
            "predicted_class": idx_to_class.get(top_idx[0], f"Class_{top_idx[0]}"),
            "confidence": float(preds[top_idx[0]]),
            "top_predictions": [
                {
                    "class": idx_to_class.get(i, f"Class_{i}"), 
                    "confidence": float(preds[i])
                } 
                for i in top_idx
            ]
        }
    except Exception as e:
        raise HTTPException(500, f"Prediction failed: {str(e)}")


@app.get("/classes")
def get_classes():
    return {
        "total_classes": len(idx_to_class),
        "classes": idx_to_class
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)