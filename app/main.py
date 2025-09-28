from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from typing import List, Optional

app = FastAPI(
    title="Flight Revenue Prediction API",
    description="API для прогнозирования доходности авиарейсов и оптимизации расписания",
    version="1.0.0"
)

# Модель и кодировщики
rf_model = None
le_airport_dep = LabelEncoder()
le_airport_arr = LabelEncoder()
le_aircraft = LabelEncoder()
le_cabin = LabelEncoder()

# Данные для энкодеров из JSON
ENCODER_DATA = {
    "airport_dep": [
        "ABA", "AER", "AYT", "DEL", "DXB", "HKT", "KGD", "KHV", "KJA", "KZN",
        "LED", "MCX", "MLE", "PVG", "RGK", "SSH", "SVO", "SVX", "SYX", "VVO"
    ],
    "airport_arr": [
        "ABA", "AYT", "DXB", "HKT", "KGD", "KHV", "KJA", "KZN", "LED", "MCX",
        "REN", "RGK", "SVO", "SYX"
    ],
    "aircraft": [
        "319", "320", "321", "32A", "32B", "32N", "32Q", "333", "359", "73H",
        "77W", "SU9"
    ],
    "cabin": ["C", "W", "Y"]
}


# Pydantic модели для валидации входных данных
class FlightPredictionRequest(BaseModel):
    airport_departure: str
    airport_arrival: str
    aircraft_type: str
    cabin_code: str
    month: int
    day_of_week: int
    departure_hour: int
    arrival_hour: int
    flight_duration: float
    cabin_capacity: int


class OptimizationRequest(BaseModel):
    airport_departure: str
    airport_arrival: str
    aircraft_type: str
    cabin_code: str
    month: int
    day_of_week: int
    current_departure_hour: int
    arrival_hour: int
    flight_duration: float
    cabin_capacity: int


class OptimizationResult(BaseModel):
    hour: int
    predicted_revenue: float
    is_current: bool


class PredictionResponse(BaseModel):
    predicted_revenue: float
    features_used: dict


class OptimizationResponse(BaseModel):
    current_revenue: float
    best_time: int
    best_revenue: float
    improvement_percent: float
    all_hours: List[OptimizationResult]


class EncoderInfoResponse(BaseModel):
    airport_departure: List[str]
    airport_arrival: List[str]
    aircraft_types: List[str]
    cabin_codes: List[str]


def initialize_encoders():
    """Инициализирует энкодеры с данными из JSON"""
    global le_airport_dep, le_airport_arr, le_aircraft, le_cabin

    # Обучаем энкодеры на предоставленных данных
    le_airport_dep.fit(ENCODER_DATA["airport_dep"])
    le_airport_arr.fit(ENCODER_DATA["airport_arr"])
    le_aircraft.fit(ENCODER_DATA["aircraft"])
    le_cabin.fit(ENCODER_DATA["cabin"])

    print("Энкодеры инициализированы")
    print(f"Аэропорты вылета: {len(le_airport_dep.classes_)}")
    print(f"Аэропорты прилета: {len(le_airport_arr.classes_)}")
    print(f"Типы ВС: {len(le_aircraft.classes_)}")
    print(f"Коды кабин: {len(le_cabin.classes_)}")


def validate_input(data: dict) -> dict:
    """Валидация входных данных"""
    errors = []

    if data['airport_departure'] not in ENCODER_DATA["airport_dep"]:
        errors.append(f"Аэропорт вылета '{data['airport_departure']}' не поддерживается")

    if data['airport_arrival'] not in ENCODER_DATA["airport_arr"]:
        errors.append(f"Аэропорт прилета '{data['airport_arrival']}' не поддерживается")

    if data['aircraft_type'] not in ENCODER_DATA["aircraft"]:
        errors.append(f"Тип ВС '{data['aircraft_type']}' не поддерживается")

    if data['cabin_code'] not in ENCODER_DATA["cabin"]:
        errors.append(f"Код кабины '{data['cabin_code']}' не поддерживается")

    if not (1 <= data['month'] <= 12):
        errors.append("Месяц должен быть от 1 до 12")

    if not (0 <= data['day_of_week'] <= 6):
        errors.append("День недели должен быть от 0 до 6")

    if not (0 <= data['departure_hour'] <= 23):
        errors.append("Час вылета должен быть от 0 до 23")

    if not (0 <= data['arrival_hour'] <= 23):
        errors.append("Час прилета должен быть от 0 до 23")

    if data['flight_duration'] <= 0:
        errors.append("Длительность полета должна быть положительной")

    if data['cabin_capacity'] <= 0:
        errors.append("Емкость кабины должна быть положительной")

    if errors:
        raise HTTPException(status_code=400, detail={"errors": errors})

    return data


def prepare_features(data: dict) -> pd.Series:
    """Подготавливает признаки для модели"""
    # Кодируем категориальные переменные
    airport_dep_code = le_airport_dep.transform([data['airport_departure']])[0]
    airport_arr_code = le_airport_arr.transform([data['airport_arrival']])[0]
    aircraft_type_code = le_aircraft.transform([data['aircraft_type']])[0]
    cabin_code_code = le_cabin.transform([data['cabin_code']])[0]

    # Создаем дополнительные признаки
    weekend = 1 if data['day_of_week'] in [5, 6] else 0
    morning_flight = 1 if 6 <= data['departure_hour'] <= 10 else 0
    evening_flight = 1 if 18 <= data['departure_hour'] <= 22 else 0
    night_flight = 1 if data['departure_hour'] <= 5 else 0

    features = pd.Series({
        'Аэропорт вылета_код': airport_dep_code,
        'Аэропорт прилета_код': airport_arr_code,
        'Тип ВС_код': aircraft_type_code,
        'Код кабины_код': cabin_code_code,
        'Месяц': data['month'],
        'День недели': data['day_of_week'],
        'Час вылета': data['departure_hour'],
        'Час прилета': data['arrival_hour'],
        'Длительность полета': data['flight_duration'],
        'Емкость кабины': data['cabin_capacity'],
        'Выходной': weekend,
        'Утренний_рейс': morning_flight,
        'Вечерний_рейс': evening_flight,
        'Ночной_рейс': night_flight
    })

    return features


# Загрузка модели при старте приложения
@app.on_event("startup")
async def load_model():
    global rf_model
    initialize_encoders()

    # Здесь загрузите вашу обученную модель
    # rf_model = joblib.load('random_forest_model.pkl')

    # Для примера создаем заглушку
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)

    # Инициализируем модель с dummy данными (в продакшене загрузите реальную модель)
    X_dummy = np.random.rand(10, 14)  # 14 features
    y_dummy = np.random.rand(10) * 100000
    rf_model.fit(X_dummy, y_dummy)

    print("Модель инициализирована")


# Эндпоинт для предсказания дохода
@app.post("/predict", response_model=PredictionResponse)
async def predict_revenue(request: FlightPredictionRequest):
    try:
        data = validate_input(request.dict())
        features = prepare_features(data)
        prediction = rf_model.predict([features.values])[0]

        return PredictionResponse(
            predicted_revenue=float(prediction),
            features_used=features.to_dict()
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка предсказания: {str(e)}")


# Эндпоинт для оптимизации времени вылета
# Более безопасная версия функции оптимизации
@app.post("/optimize", response_model=OptimizationResponse)
async def optimize_departure_time(request: OptimizationRequest):
    try:
        # Создаем базовый словарь с правильными ключами
        base_data = {
            'airport_departure': request.airport_departure,
            'airport_arrival': request.airport_arrival,
            'aircraft_type': request.aircraft_type,
            'cabin_code': request.cabin_code,
            'month': request.month,
            'day_of_week': request.day_of_week,
            'departure_hour': request.current_departure_hour,  # Начальное значение
            'arrival_hour': request.arrival_hour,
            'flight_duration': request.flight_duration,
            'cabin_capacity': request.cabin_capacity
        }

        # Валидируем базовые данные
        validate_input(base_data)

        optimization_results = []
        current_hour = request.current_departure_hour

        for hour in range(24):
            # Создаем новый словарь для каждого часа
            test_data = base_data.copy()
            test_data['departure_hour'] = hour

            features = prepare_features(test_data)
            predicted_revenue = rf_model.predict([features.values])[0]

            optimization_results.append(OptimizationResult(
                hour=hour,
                predicted_revenue=float(predicted_revenue),
                is_current=(hour == current_hour)
            ))

        # Остальная логика без изменений...
        best_result = max(optimization_results, key=lambda x: x.predicted_revenue)
        current_result = next(r for r in optimization_results if r.is_current)

        improvement = ((best_result.predicted_revenue - current_result.predicted_revenue)
                       / current_result.predicted_revenue * 100) if current_result.predicted_revenue > 0 else 0

        return OptimizationResponse(
            current_revenue=current_result.predicted_revenue,
            best_time=best_result.hour,
            best_revenue=best_result.predicted_revenue,
            improvement_percent=float(improvement),
            all_hours=optimization_results
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка оптимизации: {str(e)}")


# Эндпоинт для получения информации о поддерживаемых значениях
@app.get("/encoders", response_model=EncoderInfoResponse)
async def get_encoders_info():
    return EncoderInfoResponse(
        airport_departure=ENCODER_DATA["airport_dep"],
        airport_arrival=ENCODER_DATA["airport_arr"],
        aircraft_types=ENCODER_DATA["aircraft"],
        cabin_codes=ENCODER_DATA["cabin"]
    )


# Эндпоинт для проверки здоровья API
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": rf_model is not None,
        "encoders_initialized": True
    }


# Эндпоинт для получения информации о модели
@app.get("/model-info")
async def model_info():
    return {
        "model_type": "RandomForestRegressor",
        "n_estimators": 100,
        "max_depth": 10,
        "supported_airports_departure": len(ENCODER_DATA["airport_dep"]),
        "supported_airports_arrival": len(ENCODER_DATA["airport_arr"]),
        "supported_aircraft": len(ENCODER_DATA["aircraft"]),
        "supported_cabins": len(ENCODER_DATA["cabin"])
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)