# bm_bert_inference.py

"""
Модуль для инференса на новых данных с использованием BERT эмбеддингов.
Модель: bert-base-multilingual-cased (из ba_config.BERT_MODEL_NAME)
Размерность эмбеддинга: 768
"""
import os
import logging
import numpy as np
import torch
import joblib
from transformers import AutoTokenizer, AutoModel
from catboost import CatBoostClassifier

from . import ba_config
from .bc_preprocessing import preprocess_text

logger = logging.getLogger(__name__)

# Глобальная инициализация BERT модели
# Загружаем ОДИН раз при импорте модуля, чтобы не тратить время на каждый запрос
logger.info("Инициализация BERT модели")

# Определяем устройство (CPU или GPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"BERT модель будет работать на устройстве: {device.type.upper()}")

tokenizer = AutoTokenizer.from_pretrained(ba_config.BERT_MODEL_NAME)
bert_model = AutoModel.from_pretrained(ba_config.BERT_MODEL_NAME).to(device)
bert_model.eval()

logger.info(f"- BERT модель готова к работе ({ba_config.BERT_MODEL_NAME})")

def extract_bert_embedding(text: str, max_length: int = 128) -> np.ndarray:
    """
    Извлекает BERT эмбеддинг для одного текста.
    Использует [CLS] токен БЕЗ нормализации (как при обучении).
    
    Args:
        text: Очищенный текст
        max_length: Максимальная длина последовательности
        
    Returns:
        np.ndarray: Вектор эмбеддинга (768,)
    """
    # Токенизация с паддингом и обрезкой
    encoded = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors='pt'
    ).to(device)
    
    # Пропускаем через модель
    with torch.inference_mode():
        outputs = bert_model(**encoded)
        
    # Берем [CLS] токен (первый токен) БЕЗ нормализации
    cls_embeddings = outputs.last_hidden_state[0, 0, :].cpu().numpy()  # (hidden_size,)
    
    return cls_embeddings

def predict_single_text_bert(raw_text: str, model_type: str = 'logistic_regression'):
    """
    Принимает сырой текст, векторизует через BERT и делает предсказание.
    
    Args:
        raw_text: Исходный текст
        model_type: 'logistic_regression' или 'catboost'
        
    Returns:
        tuple: (predicted_category, confidence_score)
    """
    if not raw_text or not isinstance(raw_text, str):
        return "Ошибка: пустой или некорректный текст", 0.0
    
    # 1. Препроцессинг
    clean_text = preprocess_text(raw_text)
    if not clean_text.strip():
        return "Неизвестно (текст полностью состоит из стоп-слов)", 0.0
    
    # 2. Векторизация через BERT ([CLS] без нормализации)
    embeddings = extract_bert_embedding(clean_text)
    
    # Модели sklearn/catboost ожидают 2D массив (batch_size, n_features)
    X = embeddings.reshape(1, -1)
    
    # 3. Определение путей и загрузка модели
    if model_type == 'logistic_regression':
        model_path = os.path.join(ba_config.MODELS_PATH, "logistic_regression_bert.joblib")
        model = joblib.load(model_path)
    elif model_type == 'catboost':
        model_path = os.path.join(ba_config.MODELS_PATH, "catboost_model_bert.cbm")
        model = CatBoostClassifier()
        model.load_model(model_path)
    else:
        raise ValueError(f"Неизвестный тип модели: {model_type}")
    
    # 4. Предсказание и расчет уверенности
    probabilities = model.predict_proba(X)[0]
    pred_idx = np.argmax(probabilities)
    
    predicted_category = model.classes_[pred_idx]
    confidence = probabilities[pred_idx]
    
    return predicted_category, confidence




