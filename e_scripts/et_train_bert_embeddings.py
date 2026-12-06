# et_train_bert_embeddings.py

"""
Скрипт для обучения моделей на BERT эмбеддингах (rubert-tiny2 или bert-base-multilingual-cased).
Аналогично ee_train_embeddings.py, но использует BERT вместо E5.
"""
import sys
import os
import pandas as pd
import logging

# Добавляем корень проекта в пути
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from b_scr import ba_config
from b_scr.be_models import train_logistic_regression_bert, train_catboost_bert

# Настраиваем логирование
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    logger.info(" Обучение моделей на BERT эмбеддингах")
    
    # 1. Загружаем данные с BERT эмбеддингами
    embeddings_path = os.path.join(
        os.path.dirname(ba_config.PROCESSED_DATA_PATH),
        "bert_embedded_train.csv"
    )
    logger.info(f"- Загрузка данных из: {embeddings_path}")
    
    if not os.path.exists(embeddings_path):
        logger.error(f"- Файл bert_embedded_train.csv не найден!")
        logger.error("   Сначала запустите es_extract_bert_embeddings.py")
        return
    
    df = pd.read_csv(embeddings_path)
    logger.info(f"- Загружено строк: {len(df)}")
    
    # 2. Разделяем на train/val
    from sklearn.model_selection import train_test_split
    train_df, val_df = train_test_split(
        df,
        test_size=ba_config.TEST_SIZE,
        random_state=ba_config.RANDOM_SEED,
        stratify=df[ba_config.TARGET_COL]
    )
    
    # 3. Формируем X и y
    # X - это все колонки, начинающиеся с 'bert_' (их ровно 312)
    emb_cols = [col for col in df.columns if col.startswith('bert_')]
    logger.info(f"- Количество признаков (BERT эмбеддингов): {len(emb_cols)}")
    
    X_train = train_df[emb_cols].values
    y_train = train_df[ba_config.TARGET_COL].values
    
    X_val = val_df[emb_cols].values
    y_val = val_df[ba_config.TARGET_COL].values
    
    logger.info(f"- Train: {len(X_train)}, Val: {len(X_val)}")
    
    # 4. Обучаем Logistic Regression
    logger.info("\n- 1. Обучение Logistic Regression на BERT эмбеддингах")
    lr_model, lr_acc = train_logistic_regression_bert(X_train, y_train, X_val, y_val)
    
    # 5. Обучаем CatBoost
    logger.info("\n- 2. Обучение CatBoost на BERT эмбеддингах")
    cb_model, cb_acc = train_catboost_bert(X_train, y_train, X_val, y_val)
    
    # 6. Финальный вывод
    logger.info(" Итоговые результаты на эмбеддингах:")
    logger.info(f"Logistic Regression + BERT Accuracy: {lr_acc:.4f} ({lr_acc*100:.2f}%)")
    logger.info(f"CatBoost + BERT Accuracy:            {cb_acc:.4f} ({cb_acc*100:.2f}%)")
    
    if cb_acc > lr_acc:
        logger.info("- CatBoost превзошел Logistic Regression на BERT эмбеддингах!")
    else:
        logger.info("- LR показал себя не хуже или лучше на BERT эмбеддингах.")

if __name__ == "__main__":
    main()




