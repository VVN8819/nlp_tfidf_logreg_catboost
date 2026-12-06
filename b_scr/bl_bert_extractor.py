# bl_bert_extractor.py

"""
Модуль для извлечения эмбеддингов из текста с использованием BERT.

Модель: cointegrated/rubert-tiny2
Размерность эмбеддинга: 312

Модель: bert-base-multilingual-cased (из ba_config.BERT_MODEL_NAME)
Размерность эмбеддинга: 768
"""

import logging
import os
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

from . import ba_config

# Настраиваем логирование
logger = logging.getLogger(__name__)

def load_bert_model(model_name: str = None):
    """
    Загружает предобученную модель BERT и tokenizer.
    
    Args:
        model_name: Название модели (по умолчанию из конфига)
        
    Returns:
        tuple: (tokenizer, model, device, embedding_dim)
    """
    if model_name is None:
        model_name = ba_config.BERT_MODEL_NAME
        
    logger.info(f"Загрузка модели {model_name}")
    
    # Определяем устройство
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Используется устройство: {device}")
    
    # Загружаем tokenizer и модель
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()  # Режим оценки
    
    embedding_dim = model.config.hidden_size
    logger.info(f"- Модель загружена. Размерность эмбеддинга: {embedding_dim}")
    
    return tokenizer, model, device, embedding_dim

def extract_bert_embeddings_batch(
    tokenizer,
    model,
    texts,
    device,
    batch_size=32,
    max_length=128,
    show_progress=True
) -> np.ndarray:
    """
    Извлекает BERT эмбеддинги из списка текстов батчами.
    Использует [CLS] токен как представление всего текста.
    
    Args:
        tokenizer: BERT tokenizer
        model: BERT модель
        texts: Список текстов
        device: Устройство (cpu/cuda)
        batch_size: Размер батча
        max_length: Максимальная длина последовательности
        show_progress: Показывать прогресс-бар
        
    Returns:
        np.ndarray: Матрица эмбеддингов формы (len(texts), 768)
    """
    logger.info(f"Начало извлечения эмбеддингов для {len(texts)} текстов")
    logger.info(f"Размер батча: {batch_size}, max_length: {max_length}")
    
    embeddings = []
    
    # Обрабатываем тексты батчами
    iterator = tqdm(
        range(0, len(texts), batch_size),
        desc="Извлечение BERT эмбеддингов",
        unit="batch",
        disable= not show_progress
    )
    
    for i in iterator:
        batch_texts = texts[i:i + batch_size]
        
        # Токенизация с паддингом и обрезкой
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        ).to(device)
        
        # Пропускаем через модель
        with torch.inference_mode():
            outputs = model(**encoded)
            
        # MEAN POOLING вместо [CLS] для rubert-tiny2
        #token_embeddings = outputs.last_hidden_state  # (batch, seq_len, hidden)
        #attention_mask = encoded['attention_mask']  # (batch, seq_len)
        
        # Маскируем padding токены
        #input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        
        # Суммируем и делим на количество ненулевых токенов
        #sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        #sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        #mean_embeddings = sum_embeddings / sum_mask
        
        # Нормализация
        #mean_embeddings = torch.nn.functional.normalize(mean_embeddings, p=2, dim=1)
        
        #embeddings.append(mean_embeddings.cpu().numpy())
        
        # [CLS] токена (первый токен) для bert-base-multilingual-cased
        cls_embeddings = outputs.last_hidden_state[:, 0, :]  # (batch_size, hidden_size)

        # Нормализация
        #cls_embeddings = torch.nn.functional.normalize(cls_embeddings, p=2, dim=1)

        embeddings.append(cls_embeddings.cpu().numpy())
        
    # Объединяем все батчи
    embeddings_matrix = np.vstack(embeddings)
    logger.info(f" Извлечено эмбеддингов: {embeddings_matrix.shape}")
    
    return embeddings_matrix

def create_and_save_bert_embeddings(
    input_csv_path: str,
    output_csv_path: str,
    model_name: str = None,
    batch_size: int = 32,
    max_length: int = 128
):
    """
    Полный пайплайн: загрузка данных - извлечение BERT эмбеддингов - сохранение.
    
    Args:
        input_csv_path: Путь к файлу с очищенными текстами
        output_csv_path: Путь для сохранения файла с эмбеддингами
        model_name: Название модели (по умолчанию из конфига)
        batch_size: Размер батча
        max_length: Максимальная длина последовательности
        
    Returns:
        pd.DataFrame: DataFrame с эмбеддингами
    """
    logger.info("Извлечение BERT эмбеддингов")
    
    # 1. Загружаем очищенные данные
    logger.info(f"Загрузка данных из: {input_csv_path}")
    df = pd.read_csv(input_csv_path)
    logger.info(f"Загружено строк: {len(df)}")
    
    # Проверяем наличие нужных колонок
    if ba_config.TEXT_COL not in df.columns:
        raise ValueError(f"Колонка '{ba_config.TEXT_COL}' не найдена в файле!")
    
    # 2. Загружаем BERT модель
    tokenizer, model, device,embedding_dim = load_bert_model(model_name)
    
    # 3. Извлекаем эмбеддинги
    embeddings_matrix = extract_bert_embeddings_batch(
        tokenizer=tokenizer,
        model=model,
        texts=df[ba_config.TEXT_COL].tolist(),
        device=device,
        batch_size=batch_size,
        max_length=max_length,
        show_progress=True
    )
    
    # 4. Создаем DataFrame с эмбеддингами
    # Формат: oid, category, bert_0, bert_1, ..., bert_768
    embedding_cols = [f"bert_{i}" for i in range(embedding_dim)]
    embeddings_df = pd.DataFrame(embeddings_matrix, columns=embedding_cols)
    
    # Добавляем метаданные (oid и category)
    result_df = pd.concat([
        df[[ba_config.ID_COL, ba_config.TARGET_COL]].reset_index(drop=True),
        embeddings_df.reset_index(drop=True)
    ], axis=1)
    
    # 5. Сохраняем результат
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    result_df.to_csv(output_csv_path, index=False, encoding='utf-8')
    logger.info(f"- BERT эмбеддинги сохранены в: {output_csv_path}")
    logger.info(f"Размер файла: {os.path.getsize(output_csv_path) / 1024 / 1024:.2f} МБ")
    
    # 6. Статистика
    logger.info("\n- Статистика:")
    logger.info(f"  Количество текстов: {len(result_df)}")
    logger.info(f"  Размерность эмбеддинга: {embedding_dim}")
    logger.info(f"  Колонки: {ba_config.ID_COL}, {ba_config.TARGET_COL}, bert_0...bert_{embedding_dim-1}")
    
    return result_df
    

