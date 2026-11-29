# ep_run_inference_w2v.py

"""
Скрипт для инференса Word2Vec + Logistic Regression.
Тестирование на новых текстах + OOD-детекция.
"""
import sys
import os
import logging
import numpy as np
import joblib
from gensim.models import Word2Vec

# Добавляем корень проекта в пути
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from b_scr import ba_config
from b_scr.bc_preprocessing import preprocess_text

# Настраиваем логирование
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def text_to_w2v_embedding(text, model_w2v):
    """
    Превращает текст в 128-мерный вектор Word2Vec.
    Усредняет только известные слова (как при обучении).
    """
    # 1. Препроцессинг
    clean_text = preprocess_text(text)
    if not clean_text.strip():
        return None
    
    # 2. Токенизация
    words = clean_text.split()
    
    # 3. Берем векторы только для слов из словаря Word2Vec
    vectors = [model_w2v.wv[word] for word in words if word in model_w2v.wv]
    
    if len(vectors) == 0:
        # Ни одного известного слова - не можем сделать предсказание
        return None
    
    # 4. Усредняем
    return np.mean(vectors, axis=0)

def main():
    logger.info("Инференс Word2Vec + Logistic Regression")
    
    # 1. Загружаем модель Word2Vec
    logger.info("\n- Загрузка модели Word2Vec")
    w2v_model_path = os.path.join(ba_config.MODELS_PATH, "word2vec_sports.model")
    
    if not os.path.exists(w2v_model_path):
        logger.error(f"- Word2Vec модель не найдена: {w2v_model_path}")
        return
    
    model_w2v = Word2Vec.load(w2v_model_path)
    logger.info(f"- Word2Vec загружена. Словарь: {len(model_w2v.wv.index_to_key)} слов")
    logger.info(f"   Размерность векторов: {model_w2v.vector_size}")
    
    # 2. Загружаем Logistic Regression
    logger.info("\n- Загрузка Logistic Regression")
    lr_model_path = os.path.join(ba_config.MODELS_PATH, "w2v_logistic_regression.joblib")
    
    if not os.path.exists(lr_model_path):
        logger.error(f"- LR модель не найдена: {lr_model_path}")
        logger.error("   Сначала запустите eo_train_w2v_lr.py")
        return
    
    model_lr = joblib.load(lr_model_path)
    logger.info(f"- Logistic Regression загружена")
    
    # 3. Тестовые тексты (та же сетка, что и для других моделей)
    test_texts = [
        "Футбольный матч завершился победой сборной России со счетом 3:1",
        "Теннисист выиграл турнир Большого шлема в упорной борьбе",
        "Новый болид Формулы-1 показал рекордную скорость на трассе",
        "Лыжник занял первое место на зимних соревнованиях в Сочи",
        "Вчера играл в настольную игру с друзьями, было весело",
        "Вчера сделали с друзьями заказ в этом кафе, было весело, еда вкусная, обслуживание хорошее",
        "33 33 33"
    ]
    
    # 4. Делаем предсказания
    logger.info("\n- Тестирование модели")
    
    results = []
    
    for i, text in enumerate(test_texts, 1):
        logger.info(f"\n- Текст {i}: \"{text[:60]}{'...' if len(text) > 60 else ''}\"")
        
        # Превращаем текст в эмбеддинг
        embedding = text_to_w2v_embedding(text, model_w2v)
        
        if embedding is None:
            logger.info(f"- Категория: Неизвестно (текст не содержит известных слов)")
            logger.info(f"- Уверенность: 0.00%")
            results.append((text, "Rejected", 0.0))
            continue
        
        # Модель ожидает 2D массив (batch_size, n_features)
        embedding_2d = embedding.reshape(1, -1)
        
        # Предсказание и расчет уверенности
        prediction = model_lr.predict(embedding_2d)[0]
        probabilities = model_lr.predict_proba(embedding_2d)[0]
        confidence = max(probabilities)
        
        logger.info(f"- Категория: {prediction}")
        logger.info(f"- Уверенность: {confidence:.2%}")

        results.append((text, prediction, confidence))
    
    logger.info("\n Инференс завершен!")

if __name__ == "__main__":
    main()




