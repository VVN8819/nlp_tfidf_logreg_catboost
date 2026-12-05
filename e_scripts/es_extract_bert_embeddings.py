# es_extract_bert_embeddings.py

"""
Скрипт для извлечения BERT эмбеддингов из очищенных текстов.
"""
import sys
import os
import logging

# Добавляем корень проекта в пути
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from b_scr import ba_config
from b_scr.bl_bert_extractor import create_and_save_bert_embeddings

# Настраиваем логирование
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    logger.info("Извлечение BERT эмбеддингов")
    
    input_path = ba_config.PROCESSED_DATA_PATH
    output_path = os.path.join(
        os.path.dirname(ba_config.PROCESSED_DATA_PATH),
        "bert_embedded_train.csv"
    )
    
    logger.info(f"Вход: {input_path}")
    logger.info(f"Выход: {output_path}")
    
    df = create_and_save_bert_embeddings(
        input_csv_path=input_path,
        output_csv_path=output_path,
        model_name=ba_config.BERT_MODEL_NAME,
        batch_size=ba_config.BERT_BATCH_SIZE,
        max_length=ba_config.BERT_MAX_LENGTH
    )
    
    logger.info("- Извлечение BERT эмбеддингов завершено")

if __name__ == "__main__":
    main()



