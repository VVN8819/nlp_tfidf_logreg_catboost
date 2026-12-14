# ev_train_bert_finetune.py

"""
Скрипт для Fine-tuning BERT (bert-base-multilingual-cased) для классификации.
Использует легкую предобработку и правильный токенизатор Hugging Face.
"""
import sys
import os
import logging
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from torch.optim import AdamW

# Добавляем корень проекта в пути
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from b_scr import ba_config
from b_scr.bj_models_dl import BertClassifier
from b_scr.bi_data_loader_dl import load_data_for_dl
from b_scr.bc_preprocessing import light_preprocess_for_bert

# Настраиваем логирование
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class BertDataset(Dataset):
    """
    Кастомный Dataset для BERT. Токенизирует тексты "на лету" с помощью AutoTokenizer.
    """
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        # AutoTokenizer сам добавит [CLS], [SEP] и создаст attention_mask!
        encoding = self.tokenizer(
            self.texts[idx],
            padding = 'max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }

def collate_fn(batch):
    """
    Формирует батч из словарей для корректной передачи в модель BERT.
    """
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    return {"input_ids": input_ids, "attention_mask": attention_mask}, labels

def main():
    logger.info("Fine-tuning BERT (bert-base-multilingual-cased)")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Используем устройство: {device}")
    
    # 1. Загрузка данных
    logger.info("Загрузка данных")
    train_texts_raw, train_labels, val_texts_raw, val_labels = load_data_for_dl()
    
    # 2. Легкая предобработка специально для BERT
    logger.info("Применение легкой предобработки для BERT (сохраняем морфологию)")
    train_texts = [light_preprocess_for_bert(text) for text in train_texts_raw]
    val_texts = [light_preprocess_for_bert(text) for text in val_texts_raw]
    
    # Создаем маппинг меток
    unique_labels = sorted(list(set(train_labels)))
    label2idx = {label: idx for idx, label in enumerate(unique_labels)}
    idx2label = {idx: label for label, idx in label2idx.items()}
    
    # Преобразуем текстовые метки в числа
    train_labels_idx = [label2idx[label] for label in train_labels]
    val_labels_idx = [label2idx[label] for label in val_labels]
    
    logger.info(f"Train: {len(train_texts)}, Val: {len(val_texts)}")
    
    # 3. Инициализация токенизатора BERT
    logger.info("Загрузка токенизатора BERT")
    tokenizer = AutoTokenizer.from_pretrained(ba_config.BERT_MODEL_NAME)
    
    # 4. Создание Datasets и DataLoaders (BERT)
    logger.info("Создание DataLoader'ов")
    train_dataset = BertDataset(train_texts, train_labels_idx, tokenizer, ba_config.MAX_SEQ_LENGTH)
    val_dataset = BertDataset(val_texts, val_labels_idx, tokenizer, ba_config.MAX_SEQ_LENGTH)
    
    train_loader = DataLoader(train_dataset, batch_size=ba_config.BERT_BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=ba_config.BERT_BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    # 5. Инициализация модели
    logger.info("Инициализация модели BertClassifier")
    torch.manual_seed(42)
    model = BertClassifier(
        model_name=ba_config.BERT_MODEL_NAME,
        num_classes=len(unique_labels)
    ).to(device)
    
    # Подсчитываем количество параметров
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.info(f"\n- Статистика параметров:")
    logger.info(f"   Всего параметров: {total_params:,}")
    logger.info(f"   Обучаемых параметров: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")
    
    # 6. Оптимизатор и функция потерь
    # Для fine-tuning BERT используется AdamW с очень маленьким learning rate (2e-5)
    optimizer = AdamW(model.parameters(), lr=ba_config.BERT_LEARNING_RATE, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss()
    
    logger.info(f"\n- Гиперпараметры:")
    logger.info(f"   Optimizer: AdamW")
    logger.info(f"   Learning Rate: {ba_config.BERT_LEARNING_RATE}")
    logger.info(f"   Batch Size: {ba_config.BERT_BATCH_SIZE}")
    
    # 7. Кастомный цикл обучения (необходим из-за dict на входе модели)
    logger.info("\n Запуск обучения")
    
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    # пустые списки, чтобы записывать в них результаты после каждой эпохи
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    for epoch in range(ba_config.DL_EPOCHS):
        # ============ TRAIN ==============
        model.train() # Включаем режим обучения
        epoch_train_loss = 0.0
        correct_train = 0
        total_train = 0
        
        # tqdm для train_loader
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]", leave=False)
        
        for batch_x, batch_y in train_pbar:
            batch_x = {k: v.to(device) for k, v in batch_x.items()}
            batch_y = batch_y.to(device)
            
            # 1. обнуляем градиенты
            optimizer.zero_grad()
            
            # 2. Модель делает предсказание
            outputs = model(**batch_x)
            
            # 3. Сравниваем предсказание модели с правильным ответом и считаем, насколько она ошиблась (Loss)
            loss = loss_fn(outputs, batch_y)
            
            # 4. PYTORCH: Вычисляем, в какую сторону нужно изменить веса модели, чтобы ошибка уменьшилась
            loss.backward()
            
            # обрезка градиентов
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # 5. обновляем веса модели согласно вычислениям выше
            optimizer.step()
            
            # 6. Копим статистику для отчетов в конце эпохи
            epoch_train_loss += loss.item()
            
            # Находим, какой класс модель выбрала как наиболее вероятный (argmax)
            preds = torch.argmax(outputs, dim=1)
            # Считаем, сколько раз она угадала правильно
            correct_train += (preds == batch_y).sum().item()
            total_train += batch_y.size(0)
            
            # Обновляем прогресс-бар, показывая текущий loss батча
            train_pbar.set_postfix(loss=loss.item())
            
        avg_train_loss = epoch_train_loss / len(train_loader)
        train_acc = correct_train / total_train
        train_losses.append(avg_train_loss)
        train_accs.append(train_acc)
        
        # =========== VALIDATION ===========
        model.eval()
        epoch_val_loss = 0
        correct_val = 0
        total_val = 0
        
        # tqdm для val_loader
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]  ", leave=False)
        
        # torch.inference_mode() говорит PyTorch: "Мы только смотрим, не учимся. 
        with torch.inference_mode():
            for batch_x, batch_y in val_pbar:
                batch_x = {k: v.to(device) for k, v in batch_x.items()}#
                batch_y = batch_y.to(device)
                
                # 1. Модель делает предсказание
                outputs = model(**batch_x)
                
                # 2. Сравниваем предсказание модели с правильным ответом и считаем, насколько она ошиблась (Loss)
                loss = loss_fn(outputs, batch_y)
                
                # Копим статистику
                epoch_val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                correct_val += (preds == batch_y).sum().item()
                total_val += batch_y.size(0)
                
                # Обновляем прогресс-бар валидации
                val_pbar.set_postfix(loss=loss.item())
            
        avg_val_loss = epoch_val_loss / len(val_loader)
        val_acc = correct_val / total_val
        val_losses.append(avg_val_loss)
        val_accs.append(val_acc)
        
        logger.info(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                    f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # ============ Early Stopping ================
        # Если текущая ошибка МЕНЬШЕ, чем самая лучшая за все время...
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = model.state_dict()
            patience_counter = 0
            logger.info(f"  - Новый рекорд! Сохраняем веса")
        else:
            patience_counter += 1
            logger.info(f"  - Нет улучшений ({patience_counter}/3)")
        
        if patience_counter >= 3:
            logger.info("- Early Stopping triggered!")
            break
        
    # 8. Сохранение лучшей модели
    logger.info("\n- Сохранение модели")
    os.makedirs(ba_config.MODELS_PATH, exist_ok=True)
    
    # откатываем модель назад во времени к моменту ее максимальной эффективности
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        
    model_save_path = os.path.join(ba_config.MODELS_PATH, "bert_finetuned_model.pt")
    torch.save(model.state_dict(), model_save_path)
    logger.info(f"- Веса модели сохранены в: {model_save_path}")
    
    vocab_save_path = os.path.join(ba_config.MODELS_PATH, "bert_finetuned_classes.pt")
    torch.save({'label2idx': label2idx, 'idx2label': idx2label}, vocab_save_path)
    logger.info(f"- Маппинг классов сохранен в: {vocab_save_path}")
    
    # 10. Сохраняем графики обучения
    logger.info("\n Сохраняем графики обучения")
    
    os.makedirs(ba_config.PLOTS_PATH, exist_ok=True)
    plot_save_path = os.path.join(ba_config.PLOTS_PATH, "bert_finetuned_training_history.png")
    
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
    
    # 10. Финальный отчет
    logger.info("\n Финальный отчет")
    logger.info(f"Лучшая точность на валидации: {max(val_accs):.4f} ({max(val_accs)*100:.2f}%)")
    logger.info(f"Лучший loss на валидации: {min(val_losses):.4f}")
    logger.info(f"Обучение завершено! Модель и графики готовы.")
    
if __name__ == "__main__":
    main()





