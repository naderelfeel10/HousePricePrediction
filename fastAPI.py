from fastapi import FastAPI, UploadFile, File
import pandas as pd
import pickle
import numpy as np
from io import BytesIO

from predict_module import predict_new_data  # خلي الفنكشن اللي عندك في ملف منفصل predict_module.py

app = FastAPI(title="House Price Predictor API")

@app.post("/predict_csv/")
async def predict_csv(file: UploadFile = File(...)):
    # قراءة CSV
    content = await file.read()
    new_data = pd.read_csv(BytesIO(content))
    
    # توقع الأسعار
    preds, submission = predict_new_data(new_data)
    
    # رجّع النتائج كـ JSON
    return submission.to_dict(orient="records")