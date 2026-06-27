"""
FastAPI приложение для предсказания влияния ИИ на успеваемость
"""

import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import os

# Создаем приложение
app = FastAPI(
    title="AI Student Impact Predictor",
    description="Предсказание влияния ИИ на успеваемость студентов",
    version="1.0"
)

# Загружаем модель
MODEL_PATH = 'best_model.pkl'

try:
    model = joblib.load(MODEL_PATH)
    print("✅ Модель загружена успешно!")
except Exception as e:
    print(f"❌ Ошибка загрузки модели: {e}")
    model = None


# Модель данных для запроса
class StudentData(BaseModel):
    Weekly_GenAI_Hours: float
    Tool_Diversity: int
    Traditional_Study_Hours: float
    Perceived_AI_Dependency: int
    Anxiety_Level_During_Exams: int
    Major_Category: str
    Year_of_Study: str
    Primary_Use_Case: str
    Prompt_Engineering_Skill: str
    Institutional_Policy: str
    Paid_Subscription: bool
    
    class Config:
        json_schema_extra = {
            "example": {
                "Weekly_GenAI_Hours": 15,
                "Tool_Diversity": 3,
                "Traditional_Study_Hours": 10,
                "Perceived_AI_Dependency": 3,
                "Anxiety_Level_During_Exams": 4,
                "Major_Category": "Arts",
                "Year_of_Study": "Senior",
                "Primary_Use_Case": "Copywriting/Drafting",
                "Prompt_Engineering_Skill": "Advanced",
                "Institutional_Policy": "Allowed_With_Citation",
                "Paid_Subscription": True
            }
        }


# Корневой эндпоинт
@app.get("/")
def root():
    return {
        "message": "AI Student Impact Predictor API",
        "docs": "/docs",
        "status": "ready" if model else "no_model"
    }


# Эндпоинт для предсказания
@app.post("/predict")
def predict(student: StudentData):
    """
    Предсказание: улучшит ли студент GPA при использовании ИИ
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Модель не загружена")
    
    try:
        # Преобразуем данные в DataFrame
        data = pd.DataFrame([student.dict()])
        
        # Делаем предсказание
        prediction = model.predict(data)[0]
        probability = model.predict_proba(data)[0][1]
        
        return {
            "prediction": int(prediction),
            "probability": float(probability),
            "result": "✅ Улучшит GPA" if prediction == 1 else "❌ Не улучшит GPA",
            "confidence": f"{probability*100:.1f}%"
        }
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# Эндпоинт для проверки здоровья
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)