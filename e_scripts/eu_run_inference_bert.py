# eu_run_inference_bert.py

"""
Скрипт для тестирования инференса моделей, обученных на BERT эмбеддингах.
Модель: bert-base-multilingual-cased
"""
import sys
import os
import logging

# Добавляем корень проекта в пути
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from b_scr.bm_bert_inference import predict_single_text_bert

# Настраиваем логирование
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def main():
    logger.info("Инференс на BERT эмбеддингах (bert-base-multilingual-cased)")
    
    # Тестовые тексты (та же сетка, что и для других моделей)
    test_texts = [
        "Футбольный матч завершился победой сборной России со счетом 3:1",
        "Теннисист выиграл турнир Большого шлема в упорной борьбе",
        "Новый болид Формулы-1 показал рекордную скорость на трассе",
        "Лыжник занял первое место на зимних соревнованиях в Сочи",
        "Вчера играл в настольную игру с друзьями, было весело",
        "Вчера сделали с друзьями заказ в этом кафе, было весело, еда вкусная, обслуживание хорошее",
        "33 33 33"  # Тест на мусорный ввод
    ]
    
    models_to_test = ['logistic_regression', 'catboost']
    
    for model_type in models_to_test:
        logger.info(f"\n- Тестирование: {model_type.upper().replace('_', ' ')} на BERT эмбеддингах")
        
        for text in test_texts:
            try:
                category, confidence = predict_single_text_bert(text, model_type=model_type)
                logger.info(f" Текст: \"{text[:60]}{'...' if len(text)>60 else ''}\"")
                logger.info(f" Категория: {category} | Уверенность: {confidence:.2%}\n")
            except Exception as e:
                logger.error(f"Ошибка при обработке текста: {e}")
                
    logger.info("- Инференс на BERT эмбеддингах завершен")        

if __name__ == "__main__":
    main()








