# eq_train_w2v_lstm.py

"""
Скрипт для обучения BiLSTM с ЗАМОРОЖЕННЫМИ эмбеддингами Word2Vec.
Сравниваем: обучаемые эмбеддинги (TextBiLSTM) vs замороженные (TextLSTMFrozen).
"""
import sys
import os
import torch
import torch.nn as nn
import logging
import matplotlib.pyplot as plt
from gensim.models import Word2Vec

# Добавляем корень проекта в пути
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from b_scr import ba_config
from b_scr.bi_data_loader_dl import create_dataloaders, load_data_for_dl
from b_scr.bj_models_dl import TextLSTMFrozen
from b_scr.bk_training_utils import train_with_early_stopping

# Настраиваем логирование
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_pretrained_embeddings_matrix(vocabulary, model_w2v):
    """
    Создает матрицу эмбеддингов (vocab_size × 128) из Word2Vec модели.
    
    Для каждого слова из словаря DataLoader ищем его вектор в Word2Vec.
    Если слово не найдено - используем нулевой вектор.
    """
    vocab_size = len(vocabulary.word2idx)
    embedding_dim = ba_config.W2V_VECTOR_SIZE
    
    # Инициализируем матрицу нулями
    pretrained_embeddings = torch.zeros(vocab_size, embedding_dim)
    
    # Счетчики для статистики
    found_count = 0
    not_found_count = 0
    
    # Заполняем матрицу
    for word, idx in vocabulary.word2idx.items():
        if word in model_w2v.wv:
            # Нашли слово в Word2Vec - берем его вектор
            pretrained_embeddings[idx] = torch.tensor(model_w2v.wv[word])
            found_count += 1
        else:
            # Слово не найдено - оставляем нулевой вектор
            not_found_count += 1
        
    # Особый случай: PAD и UNK должны быть нулевыми
    pretrained_embeddings[ba_config.PAD_IDX] = torch.zeros(embedding_dim)
    pretrained_embeddings[ba_config.UNK_IDX] = torch.zeros(embedding_dim)
    
    logger.info(f"- Матрица эмбеддингов создана: {pretrained_embeddings.shape}")
    logger.info(f"   Найдено в Word2Vec: {found_count} слов ({found_count/vocab_size*100:.1f}%)")
    logger.info(f"   Не найдено (нули): {not_found_count} слов ({not_found_count/vocab_size*100:.1f}%)")
    
    return pretrained_embeddings

def main():
    logger.info("Обучение BiLSTM с ЗАМОРОЖЕННЫМИ эмбеддингами Word2Vec")
    
    # 1. Определяем устройство (GPU или CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"\nИспользуем устройство: {device}")
    
    # 2. Загружаем данные и создаем DataLoader
    logger.info("Загрузка данных и создание DataLoader'ов")
    train_texts, train_labels, val_texts, val_labels = load_data_for_dl()
    vocabulary, train_loader, val_loader = create_dataloaders(
        train_texts, train_labels,
        val_texts, val_labels,
        batch_size=ba_config.DL_BATCH_SIZE
    )
    
    # 3. Получаем параметры для модели
    vocab_size = len(vocabulary)
    num_classes = len(train_loader.dataset.label_classes)
    logger.info(f"Размер словаря: {vocab_size}")
    logger.info(f"Количество классов: {num_classes}")
    
    # 4. Загружаем Word2Vec модель
    logger.info("\n- Загрузка Word2Vec модели")
    w2v_model_path = os.path.join(ba_config.MODELS_PATH, "word2vec_sports.model")
    
    if not os.path.exists(w2v_model_path):
        logger.error(f"- Word2Vec модель не найдена: {w2v_model_path}")
        logger.error("   Сначала запустите em_train_word2vec.py")
        return
    
    model_w2v = Word2Vec.load(w2v_model_path)
    logger.info(f"- Word2Vec загружена. Словарь: {len(model_w2v.wv.index_to_key)} слов")
    logger.info(f"   Размерность векторов: {model_w2v.vector_size}")
    
    # 5. Создаем матрицу эмбеддингов
    logger.info("\n- Создание матрицы эмбеддингов")
    pretrained_embeddings = create_pretrained_embeddings_matrix(vocabulary, model_w2v)
    
    # 6. Инициализация модели с замороженными эмбеддингами
    logger.info("\n- Инициализация модели TextLSTMFrozen")
    torch.manual_seed(42)
    
    model = TextLSTMFrozen(
        vocab_size=vocab_size,
        embedding_dim=ba_config.W2V_VECTOR_SIZE, # 128 (из Word2Vec)
        hidden_dim=ba_config.DL_HIDDEN_DIM,
        num_layers=ba_config.DL_NUM_LAYERS,
        num_classes=num_classes,
        dropout_rate=ba_config.DL_DROPOUT,
        pretrained_embeddings=pretrained_embeddings
    )
    model = model.to(device)
    
    # Подсчитываем количество параметров
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    logger.info(f"\n- Статистика параметров:")
    logger.info(f"   Всего параметров: {total_params:,}")
    logger.info(f"   Обучаемых параметров: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")
    logger.info(f"   Замороженных параметров: {frozen_params:,} ({frozen_params/total_params*100:.1f}%)")
    logger.info(f"   (Заморожен embedding слой: {vocab_size} × {ba_config.W2V_VECTOR_SIZE} = {vocab_size * ba_config.W2V_VECTOR_SIZE:,})")
    
    # 7. Оптимизатор и функция потерь
    optimizer = torch.optim.Adam(model.parameters(), lr=ba_config.DL_LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    
    logger.info(f"\n- Гиперпараметры:")
    logger.info(f"   Optimizer: Adam")
    logger.info(f"   Learning Rate: {ba_config.DL_LEARNING_RATE}")
    logger.info(f"   Batch Size: {ba_config.DL_BATCH_SIZE}")
    logger.info(f"   Max Epochs: {ba_config.DL_EPOCHS}")
    logger.info(f"   Patience (Early Stopping): 3")
    logger.info(f"   Embedding Dim: {ba_config.W2V_VECTOR_SIZE} (Word2Vec)")
    
    # 8. Запуск обучения
    logger.info("\n Запуск обучения")
    trained_model, train_losses, val_losses, train_accs, val_accs = train_with_early_stopping(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        num_epochs=ba_config.DL_EPOCHS,
        patience=3,
        device=device
    )
    
    # 9. Сохранение модели и артефактов
    logger.info("\n Сохранение модели и артефактов")
    
    os.makedirs(ba_config.MODELS_PATH, exist_ok=True)
    
    # Сохраняем веса модели (уникальное имя для Word2Vec + LSTM)
    model_save_path = os.path.join(ba_config.MODELS_PATH, "w2v_lstm_model.pt")
    torch.save(trained_model.state_dict(), model_save_path)
    logger.info(f"- Веса модели сохранены в: {model_save_path}")
    
    # Сохраняем словарь и маппинг классов
    vocab_save_path = os.path.join(ba_config.MODELS_PATH, "w2v_lstm_vocabulary.pt")
    torch.save({
        'word2idx': vocabulary.word2idx,
        'idx2word': vocabulary.idx2word,
        'label2idx': train_loader.dataset.label2idx,
        'idx2label': train_loader.dataset.idx2label
    }, vocab_save_path)
    logger.info(f"- Словарь и маппинг классов сохранены в: {vocab_save_path}")
    
    # 10. Сохраняем графики обучения
    logger.info("\n Сохраняем графики обучения")
    
    os.makedirs(ba_config.PLOTS_PATH, exist_ok=True)
    plot_save_path = os.path.join(ba_config.PLOTS_PATH, "w2v_lstm_training_history.png")
    
    # Создаем фигуру с двумя графиками
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # График 1: Loss
    ax1.plot(train_losses, label='Train Loss', marker='o', markersize=4, linewidth=2)
    ax1.plot(val_losses, label='Val Loss', marker='s', markersize=4, linewidth=2)
    ax1.set_title('Cross-Entropy Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    # График 2: Accuracy
    ax2.plot(train_accs, label='Train Accuracy', marker='o', markersize=4, linewidth=2)
    ax2.plot(val_accs, label='Val Accuracy', marker='s', markersize=4, linewidth=2)
    ax2.set_title('Classification Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(plot_save_path, dpi=300, bbox_inches='tight')
    logger.info(f"- График обучения сохранен в: {plot_save_path}")
    plt.close()
    
    # 11. Финальный отчет
    logger.info("\n Финальный отчет")
    logger.info(f"Лучшая точность на валидации: {max(val_accs):.4f} ({max(val_accs)*100:.2f}%)")
    logger.info(f"Лучший loss на валидации: {min(val_losses):.4f}")
    logger.info(f"Обучение завершено! Модель и графики готовы.")
    
    logger.info("\n- Сравнение с TextBiLSTM (обучаемые эмбеддинги):")
    logger.info(f"   TextBiLSTM: 79.72% (все параметры обучаются)")
    logger.info(f"   TextLSTMFrozen: {max(val_accs)*100:.2f}% (embedding заморожен)")

if __name__ == "__main__":
    main()



