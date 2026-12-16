# nlp_tfidf_logreg_catboost

![Status](https://img.shields.io/badge/Status-Work%20done-green?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge)

## Содержание

- [Roadmap](#roadmap)
- [Sports Text Classifier](#sports-text-classifier)
- [Fast start](#fast-start)
- [Project Architecture](#project-architecture)
  - [Architecture TF-IDF + TruncatedSVD](#architecture-tf-idf--truncatedsvd)
  - [Architecture Pretrained Embeddings (E5)](#architecture-pretrained-embeddings-e5)
  - [Architecture Deep Learning (FCN, BiLSTM + Attention, CNN-1D)](#architecture-deep-learning-fcn-bilstm--attention-cnn-1d)
  - [Architecture Word2Vec (LR + BiLSTM)](#architecture-word2vec-lr--bilstm)
  - [Architecture BERT as a Feature Extractor (LR + BiLSTM)](#architecture-bert-as-a-feature-extractor-lr--bilstm)
- [Project structure](#project-structure)
- [Part 1. EDA for TF-IDF and Embeddings](#part-1-eda-for-tf-idf-and-embeddings)
  - [1.1. Analysis of the target variable (Classes)](#11-analysis-of-the-target-variable-classes)
  - [1.2. TF-IDF. Model training and comparison (Logistic Regression vs CatBoost vs CatBoost + TruncatedSVD)](#12-tf-idf-model-training-and-comparison-logistic-regression-vs-catboost-vs-catboost-truncatedsvd)
  - [1.3. Inference Results on Test Texts](#13-inference-results-on-test-texts)
  - [1.4. Pretrained Embeddings. Model training and comparison (Logistic Regression vs CatBoost)](#14-pretrained-embeddings-model-training-and-comparison-logistic-regression-vs-catboost)
- [Part 2. EDA for Deep Learning (FCN, RNN, CNN)](#part-2-eda-for-deep-learning-fcn-rnn-cnn)
  - [2.1. Analysis of text lengths](#21-analysis-of-text-lengths)
  - [2.2. Analysis of results after training FCN on text data](#22-analysis-of-results-after-training-fcn-on-text-data)
  - [2.3. Analysis of results after training RNN on text data](#23-analysis-of-results-after-training-rnn-on-text-data)
  - [2.4. Analysis of results after training CNN on text data](#24-analysis-of-results-after-training-cnn-on-text-data)
- [Part 3. Word2Vec](#part-3-word2vec)
  - [3.1. Analysis of Word2Vec training results](#31-analysis-of-word2vec-training-results)
  - [3.2. Exploratory Data Analysis (EDA) for Word2Vec, visualization with PCA, t-SNE and UMAP](#32-exploratory-data-analysis-eda-for-word2vec-visualization-with-pca-t-sne-and-umap)
  - [3.3. Word2Vec Embeddings. Model training and comparison (Logistic Regression)](#33-word2vec-embeddings-model-training-and-comparison-logistic-regression)
  - [3.4. Word2Vec Embeddings. Model training and comparison (LSTM (frozen embeddings))](#34-word2vec-embeddings-model-training-and-comparison-lstm-frozen-embeddings)
- [Part 4. BERT](#part-4-bert)
  - [4.1. BERT as feature extractor (rubert-tiny2)](#41-bert-as-feature-extractor-rubert-tiny2)
  - [4.2. BERT as feature extractor (bert-base-multilingual-cased)](#42-bert-as-feature-extractor-bert-base-multilingual-cased)
  - [4.3. BERT Fine-tuning: Architecture and Proof of Concept (bert-base-multilingual-cased)](#43-bert-fine-tuning-architecture-and-proof-of-concept-bert-base-multilingual-cased)
- [Tech](#tech)

## Roadmap

- [x] Project structure creating
- [x] Raw data uploading and validation (`bb_data_loader.py`)
- [x] Exploratory Data Analysis (EDA) for TF-IDF and Embeddings
- [x] Text pre-processing (`bc_preprocessing.py`)
- [x] Features creation (TF-IDF)
- [x] Model training and comparison (Logistic Regression vs CatBoost)
- [x] Increasing the number of components (CatBoost + TruncatedSVD)
- [x] Inference (`ec_run_inference.py` Logistic Regression and CatBoost + TruncatedSVD)
- [x] Pretrained Embeddings extraction (`bg_embedding_extractor.py`)
- [x] Pretrained Embeddings training (`ee_train_embeddings.py` Logistic Regression and CatBoost)
- [x] Pretrained Embeddings Inference (`ef_run_inference_embeddings.py` Logistic Regression and CatBoost)
- [x] Exploratory Data Analysis (EDA) for Deep Learning (FCN, RNN, CNN)
- [x] DataLoader for Deep Learning models (`bi_data_loader_dl.py`)
- [x] Fully connected network (FCN) class with Dropout (`bj_models_dl.py`)
- [x] Unified training function with Early Stopping (FCN, RNN, CNN) (`bk_training_utils.py`)
- [x] Model training and comparison (FCN vs TF-IDF vs E5 Embeddings) (`eg_train_fcn.py`)
- [x] Inference Deep Learning (FCN) (`eh_run_inference_dl.py`)
- [x] Recurrent neural network (RNN) class with Dropout and Attention (`bj_models_dl.py`)
- [x] Model training and comparison (RNN vs TF-IDF vs E5 Embeddings) (`ei_train_bilstm_rnn.py`)
- [x] Inference Deep Learning (RNN) (`ej_run_inference_rnn.py`)
- [x] Convolutional Neural Network (CNN) class with Dropout (`bj_models_dl.py`)
- [x] Model training and comparison (CNN vs TF-IDF vs E5 Embeddings) (`ek_train_cnn.py`)
- [x] Inference Deep Learning (CNN) (`el_run_inference_cnn.py`)
- [x] Word2Vec model training (`em_train_word2vec.py`)
- [x] EDA for Word2Vec embeddings
- [x] Word2Vec visualization with PCA
- [x] Word2Vec visualization with t-SNE
- [x] Word2Vec visualization with UMAP
- [x] Word2Vec embeddings extraction (`en_extract_w2v_embeddings.py`)
- [x] Word2Vec + Logistic Regression training (`eo_train_w2v_lr.py`)
- [x] Word2Vec + Logistic Regression inference (`ep_run_inference_w2v.py`)
- [x] Word2Vec + LSTM (frozen embeddings) training (`eq_train_w2v_lstm.py`)
- [x] Word2Vec + LSTM (frozen embeddings) inference (`er_run_inference_w2v_lstm.py`)
- [x] BERT Embeddings extraction (`bl_bert_extractor.py` -> `es_extract_bert_embeddings.py`)
- [x] BERT training (`et_train_bert_embeddings.py`)
- [x] BERT Inference (`bm_bert_inference.py` -> `eu_run_inference_bert.py`)
- [x] Fine-tuning BERT (`ev_train_bert_finetune.py`)
- [x] Final documentation

# Sports Text Classifier 

Sports news classifier with 13 categories: **winter_sport**, **football**, **tennis**, **autosport** and so on.
**Dataset URL:** https://www.kaggle.com/datasets/mikhailma/russian-social-media-text-classification

Implemented models:
- TF-IDF (Logistic Regression, CatBoost, CatBoost + TruncatedSVD)
- Pretrained Embeddings (Logistic Regression, CatBoost)
- Deep Learning (FCN, RNN, CNN)
- Word2Vec (Logistic Regression, LSTM (frozen embeddings))
- BERT Embeddings (Logistic Regression, CatBoost)

## Fast start

```bash
# Clone the repository
git clone <repo-url>
cd sports-classifier-tfidf

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
python -m spacy download ru_core_news_sm

# Model training
# Logistic Regression (baseline)
python e_scripts/ea_train_logistic_regression.py

# CatBoost with SVD
python e_scripts/eb_train_catboost.py

# Training models using dense embeddings (multilingual-e5-small)
# Extracting embeddings from cleaned texts
# The result will be saved to a_data/ab_processed/embedded_train.csv
python e_scripts/ed_extract_embeddings.py
# Training
python e_scripts/ee_train_embeddings.py

# Training LR and CatBoost models using the 384 features obtained
python e_scripts/ee_train_embeddings.py

# Training FCN
python e_scripts/eg_train_fcn.py

# Training RNN
python e_scripts/ei_train_bilstm_rnn.py

# Training CNN
python e_scripts/ek_train_cnn.py

# Training models using BERT embeddings (rubert-tiny2/bert-base-multilingual-cased)
# Extracting embeddings from cleaned texts
# The result will be saved to a_data/ab_processed/bert_embedded_train.csv
python e_scripts/es_extract_bert_embeddings.py
# Training
python e_scripts/et_train_bert_embeddings.py

# Training Fine-tuning BERT (GPU is a must have)
python e_scripts/ev_train_bert_finetune.py

# Testing inference (prediction on new data)
# Testing the TF-IDF pipeline
python e_scripts/ec_run_inference.py

# Testing the pipeline using embeddings (including checks for OOD data)
python e_scripts/ef_run_inference_embeddings.py

# Testing Deep Learning (FCN) model inference
python e_scripts/eh_run_inference_dl.py

# Testing Deep Learning (RNN) model inference
python e_scripts/ej_run_inference_rnn.py

# Testing Deep Learning (CNN) model inference
python e_scripts/el_run_inference_cnn.py

# Testing BERT model inference
python e_scripts/eu_run_inference_bert.py

# Training Word2Vec + Logistic Regression:
# 1. Train Word2Vec model on sports texts
python e_scripts/em_train_word2vec.py

# 2. Extract embeddings (mean pooling)
python e_scripts/en_extract_w2v_embeddings.py

# 3. Training Word2Vec + Logistic Regression
python e_scripts/eo_train_w2v_lr.py

# 4. Training Word2Vec + LSTM (frozen embeddings) training
python e_scripts/eq_train_w2v_lstm.py

# 5. Testing Word2Vec + Logistic Regression model inference
python e_scripts/ep_run_inference_w2v.py

# 6. Testing Word2Vec + LSTM (frozen embeddings) model inference
python e_scripts/er_run_inference_w2v_lstm.py
```

## Project Architecture
During the study, 10 different pipelines were tested, ranging from classical machine learning, modern deep learning architectures and frozen embeddings to BERT which are compared based on Accuracy, Training speed, and Inference quality.

## Architecture TF-IDF + TruncatedSVD
```mermaid
graph TD
    %% Стили
    classDef data fill:#f9f2f4,stroke:#c7254e,stroke-width:2px,rx:5,ry:5
    classDef module fill:#e8f4f8,stroke:#2980b9,stroke-width:2px,rx:5,ry:5
    classDef script fill:#fff2cc,stroke:#d6b656,stroke-width:2px,rx:5,ry:5
    classDef model fill:#e2f0d9,stroke:#548235,stroke-width:2px,rx:5,ry:5
    classDef notebook fill:#f0e6ff,stroke:#8e44ad,stroke-width:2px,rx:5,ry:5

    %% Узлы: Данные
    RawData[(" a_data/aa_raw/<br/>train.csv<br/>(38,740 rows)")]:::data
    ProcessedData[(" a_data/ab_processed/<br/>preprocessed_train.csv")]:::data

    %% Узлы: Модули (b_scr)
    DataLoader[" b_scr/bb_data_loader.py<br/>Loading and validation"]:::module
    Preprocessing[" b_scr/bc_preprocessing.py<br/>Cleaning + lemmatization<br/>(spaCy + NLTK)"]:::module
    FeatureExtraction[" b_scr/bd_feature_extraction.py<br/>TF-IDF + TruncatedSVD<br/>(10,000 → 150 features)"]:::module
    Models[" b_scr/be_models.py<br/>Logistic Regression<br/>CatBoost"]:::module
    Inference[" b_scr/bf_inference.py<br/>Prediction on new data"]:::module

    %% Узлы: Скрипты (e_scripts)
    TrainLR[" e_scripts/ea_train_logistic_regression.py"]:::script
    TrainCB[" e_scripts/eb_train_catboost.py"]:::script
    RunInference["️ e_scripts/ec_run_inference.py"]:::script

    %% Узлы: Артефакты (d_models)
    SavedModels[(" d_models/<br/>logistic_regression.joblib<br/>catboost_model.cbm<br/>catboost_model_svd.cbm<br/>tfidf_vectorizer.joblib<br/>tfidf_svd_pipeline.joblib")]:::model

    %% Узлы: Ноутбуки (c_notebooks)
    EDA[" c_notebooks/cb_eda.ipynb<br/>EDA + cleaning"]:::notebook

    %% ===== ПОТОК ДАННЫХ: ОБУЧЕНИЕ =====
    RawData -->|"1. Loading raw data"| DataLoader
    DataLoader -->|"2. DataFrame"| Preprocessing
    Preprocessing -->|"3. Saving the cleaned text"| ProcessedData
    
    ProcessedData -->|"4. Reading preprocessed_train.csv"| TrainLR
    ProcessedData -->|"4. Reading preprocessed_train.csv"| TrainCB
    
    TrainLR -->|"5. TF-IDF (10,000 features)"| FeatureExtraction
    TrainCB -->|"5. TF-IDF + SVD (150 features)"| FeatureExtraction
    
    FeatureExtraction -->|"6. Feature matrix"| Models
    Models -->|"7. Training + assessment"| SavedModels

    %% ===== ПОТОК ДАННЫХ: ИНФЕРЕНС =====
    RunInference -.->|"Receives new text"| Inference
    Inference -.->|"8. preprocess_text()"| Preprocessing
    Inference -.->|"9. Pipeline loading"| SavedModels
    SavedModels -.->|"10. transform()"| Inference
    Inference -.->|"11. predict_proba()"| Models
    Models -.->|"12. Category + Confidence"| RunInference

    %% ===== EDA (исследовательский процесс) =====
    RawData -.->|"EDA"| EDA
    EDA -.->|"Cleaning rules"| Preprocessing
```

## Architecture Pretrained Embeddings (E5)
```mermaid
graph TD
    %% Стили
    classDef data fill:#f9f2f4,stroke:#c7254e,stroke-width:2px,rx:5,ry:5
    classDef module fill:#e8f4f8,stroke:#2980b9,stroke-width:2px,rx:5,ry:5
    classDef script fill:#fff2cc,stroke:#d6b656,stroke-width:2px,rx:5,ry:5
    classDef model fill:#e2f0d9,stroke:#548235,stroke-width:2px,rx:5,ry:5
    classDef notebook fill:#f0e6ff,stroke:#8e44ad,stroke-width:2px,rx:5,ry:5

    %% Узлы: Данные
    ProcessedData[(" a_data/ab_processed/<br/>preprocessed_train.csv")]:::data
    EmbeddedData[(" a_data/ab_processed/<br/>embedded_train.csv<br/>(384 features)")]:::data

    %% Узлы: Модули (b_scr)
    Preprocessing[" b_scr/bc_preprocessing.py<br/>Cleaning + lemmatization<br/>(spaCy + NLTK)"]:::module
    EmbeddingExtractor[" b_scr/bg_embedding_extractor.py<br/>SentenceTransformer<br/>(multilingual-e5-small)"]:::module
    Models[" b_scr/be_models.py<br/>Logistic Regression<br/>CatBoost"]:::module
    InferenceEmb[" b_scr/bh_inference_embeddings.py<br/>Prediction with E5<br/>(GPU/CPU auto-detect)"]:::module

    %% Узлы: Скрипты (e_scripts)
    ExtractEmb[" e_scripts/ed_extract_embeddings.py"]:::script
    TrainEmb[" e_scripts/ee_train_embeddings.py"]:::script
    RunInferenceEmb[" e_scripts/ef_run_inference_embeddings.py"]:::script

    %% Узлы: Артефакты (d_models)
    SavedModelsEmb[(" d_models/<br/>logistic_regression.joblib<br/>catboost_model.cbm")]:::model

    %% ===== ПОТОК ДАННЫХ: ИЗВЛЕЧЕНИЕ ЭМБЕДДИНГОВ =====
    ProcessedData -->|"1. Reading cleaned texts"| ExtractEmb
    ExtractEmb -->|"2. Extracting embeddings<br/>(batch processing)"| EmbeddingExtractor
    EmbeddingExtractor -->|"3. Saving embeddings"| EmbeddedData

    %% ===== ПОТОК ДАННЫХ: ОБУЧЕНИЕ =====
    EmbeddedData -->|"4. Reading embedded_train.csv"| TrainEmb
    TrainEmb -->|"5. Splitting train/val<br/>(384 features)"| Models
    Models -->|"6. Training LR & CatBoost<br/>on dense embeddings"| SavedModelsEmb

    %% ===== ПОТОК ДАННЫХ: ИНФЕРЕНС =====
    RunInferenceEmb -.->|"Receives new text"| InferenceEmb
    InferenceEmb -.->|"7. preprocess_text()"| Preprocessing
    InferenceEmb -.->|"8. E5 encoding<br/>(passage: prefix)"| EmbeddingExtractor
    EmbeddingExtractor -.->|"9. 384-dim vector"| InferenceEmb
    InferenceEmb -.->|"10. Model loading"| SavedModelsEmb
    SavedModelsEmb -.->|"11. predict_proba()"| InferenceEmb
    InferenceEmb -.->|"12. Category + Confidence"| RunInferenceEmb
```

## Architecture Deep Learning (FCN, BiLSTM + Attention, CNN-1D)
```mermaid
graph TD
    %% Стили
    classDef data fill:#f9f2f4,stroke:#c7254e,stroke-width:2px,rx:5,ry:5
    classDef module fill:#e8f4f8,stroke:#2980b9,stroke-width:2px,rx:5,ry:5
    classDef script fill:#fff2cc,stroke:#d6b656,stroke-width:2px,rx:5,ry:5
    classDef model fill:#e2f0d9,stroke:#548235,stroke-width:2px,rx:5,ry:5
    classDef notebook fill:#f0e6ff,stroke:#8e44ad,stroke-width:2px,rx:5,ry:5

    %% ===== ОБЩИЕ УЗЛЫ =====
    ProcessedData[(" a_data/ab_processed/<br/>preprocessed_train.csv")]:::data

    Preprocessing[" b_scr/bc_preprocessing.py<br/>Cleaning + lemmatization<br/>(spaCy + NLTK)"]:::module
    DataLoader[" b_scr/bi_data_loader_dl.py<br/>Vocabulary, Padding, Truncation<br/>(Text → Tensors)"]:::module
    Models[" b_scr/bj_models_dl.py<br/>TextFCN: Embedding → Masked Pooling → FC<br/>TextBiLSTM: Embedding → BiLSTM → Attention → FC<br/>TextCNN: Embedding → Multi-scale Conv1d → MaxPool → FC"]:::module
    TrainingUtils[" b_scr/bk_training_utils.py<br/>Universal training loop + Early Stopping"]:::module

    %% ===== СКРИПТЫ ОБУЧЕНИЯ =====
    TrainFCN[" e_scripts/eg_train_fcn.py"]:::script
    TrainRNN[" e_scripts/ei_train_bilstm_rnn.py"]:::script
    TrainCNN[" e_scripts/ek_train_cnn.py"]:::script

    %% ===== СКРИПТЫ ИНФЕРЕНСА =====
    RunInferenceFCN[" e_scripts/eh_run_inference_dl.py"]:::script
    RunInferenceRNN[" e_scripts/ej_run_inference_rnn.py"]:::script
    RunInferenceCNN[" e_scripts/el_run_inference_cnn.py"]:::script

    %% ===== АРТЕФАКТЫ: FCN =====
    FCNModels[(" d_models/<br/>fcn_model.pt<br/>fcn_vocabulary.pt")]:::model
    FCNPlots[(" plots/<br/>fcn_training_history.png")]:::model

    %% ===== АРТЕФАКТЫ: BiLSTM =====
    BiLSTMModels[(" d_models/<br/>bilstm_model.pt<br/>bilstm_vocabulary.pt")]:::model
    BiLSTMPlots[(" plots/<br/>bilstm_training_history.png")]:::model

    %% ===== АРТЕФАКТЫ: CNN =====
    CNNModels[(" d_models/<br/>cnn_model.pt<br/>cnn_vocabulary.pt")]:::model
    CNNPlots[(" plots/<br/>cnn_training_history.png")]:::model

    %% ===== ПОТОК ДАННЫХ: ОБУЧЕНИЕ FCN =====
    ProcessedData -->|"1. Reading cleaned texts"| TrainFCN
    TrainFCN -->|"2. Building Vocabulary &<br/>Padding/Truncation"| DataLoader
    DataLoader -->|"3. Creating PyTorch DataLoaders"| TrainFCN
    TrainFCN -->|"4. Initializing TextFCN"| Models
    Models -->|"5. Forward/Backward pass"| TrainingUtils
    TrainingUtils -->|"6. Saving best weights & vocab"| FCNModels
    TrainingUtils -->|"7. Saving training plots"| FCNPlots

    %% ===== ПОТОК ДАННЫХ: ОБУЧЕНИЕ BiLSTM =====
    ProcessedData -->|"1. Reading cleaned texts"| TrainRNN
    TrainRNN -->|"2. Building Vocabulary &<br/>Padding/Truncation"| DataLoader
    DataLoader -->|"3. Creating PyTorch DataLoaders"| TrainRNN
    TrainRNN -->|"4. Initializing TextBiLSTM<br/>+ Attention"| Models
    Models -->|"5. Forward/Backward pass"| TrainingUtils
    TrainingUtils -->|"6. Saving best weights & vocab"| BiLSTMModels
    TrainingUtils -->|"7. Saving training plots"| BiLSTMPlots

    %% ===== ПОТОК ДАННЫХ: ОБУЧЕНИЕ CNN =====
    ProcessedData -->|"1. Reading cleaned texts"| TrainCNN
    TrainCNN -->|"2. Building Vocabulary &<br/>Padding/Truncation"| DataLoader
    DataLoader -->|"3. Creating PyTorch DataLoaders"| TrainCNN
    TrainCNN -->|"4. Initializing TextCNN<br/>(filter_sizes=[3,4,5])"| Models
    Models -->|"5. Forward/Backward pass"| TrainingUtils
    TrainingUtils -->|"6. Saving best weights & vocab"| CNNModels
    TrainingUtils -->|"7. Saving training plots"| CNNPlots

    %% ===== ПОТОК ДАННЫХ: ИНФЕРЕНС FCN =====
    RunInferenceFCN -.->|"Receives new raw text"| Preprocessing
    Preprocessing -.->|"8. Cleaned text"| RunInferenceFCN
    RunInferenceFCN -.->|"9. Load fcn_vocabulary.pt"| FCNModels
    FCNModels -.->|"10. Word2Idx mapping"| RunInferenceFCN
    RunInferenceFCN -.->|"11. Tokenize, Pad, Truncate<br/>(to MAX_SEQ_LENGTH)"| DataLoader
    DataLoader -.->|"12. PyTorch Tensor [1, 128]"| RunInferenceFCN
    RunInferenceFCN -.->|"13. Load fcn_model.pt"| FCNModels
    FCNModels -.->|"14. model.forward() + Softmax"| RunInferenceFCN
    RunInferenceFCN -.->|"15. Category + Confidence"| RunInferenceFCN

    %% ===== ПОТОК ДАННЫХ: ИНФЕРЕНС BiLSTM =====
    RunInferenceRNN -.->|"Receives new raw text"| Preprocessing
    Preprocessing -.->|"8. Cleaned text"| RunInferenceRNN
    RunInferenceRNN -.->|"9. Load bilstm_vocabulary.pt"| BiLSTMModels
    BiLSTMModels -.->|"10. Word2Idx mapping"| RunInferenceRNN
    RunInferenceRNN -.->|"11. Tokenize, Pad, Truncate<br/>(to MAX_SEQ_LENGTH)"| DataLoader
    DataLoader -.->|"12. PyTorch Tensor [1, 128]"| RunInferenceRNN
    RunInferenceRNN -.->|"13. Load bilstm_model.pt"| BiLSTMModels
    BiLSTMModels -.->|"14. model.forward() + Softmax"| RunInferenceRNN
    RunInferenceRNN -.->|"15. Category + Confidence"| RunInferenceRNN

    %% ===== ПОТОК ДАННЫХ: ИНФЕРЕНС CNN =====
    RunInferenceCNN -.->|"Receives new raw text"| Preprocessing
    Preprocessing -.->|"8. Cleaned text"| RunInferenceCNN
    RunInferenceCNN -.->|"9. Load cnn_vocabulary.pt"| CNNModels
    CNNModels -.->|"10. Word2Idx mapping"| RunInferenceCNN
    RunInferenceCNN -.->|"11. Tokenize, Pad, Truncate<br/>(to MAX_SEQ_LENGTH)"| DataLoader
    DataLoader -.->|"12. PyTorch Tensor [1, 128]"| RunInferenceCNN
    RunInferenceCNN -.->|"13. Load cnn_model.pt"| CNNModels
    CNNModels -.->|"14. model.forward() + Softmax"| RunInferenceCNN
    RunInferenceCNN -.->|"15. Category + Confidence"| RunInferenceCNN
```

## Architecture Word2Vec (LR + BiLSTM)
```mermaid
graph TD
    %% Стили
    classDef data fill:#f9f2f4,stroke:#c7254e,stroke-width:2px,rx:5,ry:5
    classDef module fill:#e8f4f8,stroke:#2980b9,stroke-width:2px,rx:5,ry:5
    classDef script fill:#fff2cc,stroke:#d6b656,stroke-width:2px,rx:5,ry:5
    classDef model fill:#e2f0d9,stroke:#548235,stroke-width:2px,rx:5,ry:5
    classDef notebook fill:#f0e6ff,stroke:#8e44ad,stroke-width:2px,rx:5,ry:5

    %% ===== УЗЛЫ: ДАННЫЕ =====
    ProcessedData[(" a_data/ab_processed/<br/>preprocessed_train.csv")]:::data
    W2VModel[(" d_models/<br/>word2vec_sports.model<br/>(18,719 words, 128-dim)")]:::model
    EmbeddedDataLR[(" a_data/ab_processed/<br/>w2v_embedded_train.csv<br/>(128 features)")]:::data

    %% ===== УЗЛЫ: МОДУЛИ (b_scr) =====
    Preprocessing[" b_scr/bc_preprocessing.py<br/>Cleaning + lemmatization<br/>(spaCy + NLTK)"]:::module
    DataLoader[" b_scr/bi_data_loader_dl.py<br/>Vocabulary, Padding, Truncation<br/>(Text → Tensors)"]:::module
    ModelsLR[" b_scr/be_models.py<br/>Logistic Regression<br/>(train_logistic_regression_w2v)"]:::module
    ModelsDL[" b_scr/bj_models_dl.py<br/>TextLSTMFrozen:<br/>Frozen Embeddings → BiLSTM<br/>→ Attention → FC"]:::module
    TrainingUtils[" b_scr/bk_training_utils.py<br/>Universal training loop<br/>+ Early Stopping"]:::module

    %% ===== УЗЛЫ: СКРИПТЫ (e_scripts) =====
    TrainW2V[" e_scripts/em_train_word2vec.py"]:::script
    ExtractW2V[" e_scripts/en_extract_w2v_embeddings.py"]:::script
    TrainLR[" e_scripts/eo_train_w2v_lr.py"]:::script
    TrainBiLSTM[" e_scripts/eq_train_w2v_lstm.py"]:::script
    RunInferenceLR[" e_scripts/ep_run_inference_w2v.py"]:::script
    RunInferenceBiLSTM[" e_scripts/er_run_inference_w2v_lstm.py"]:::script

    %% ===== УЗЛЫ: АРТЕФАКТЫ (d_models) =====
    SavedModelsLR[(" d_models/<br/>w2v_logistic_regression.joblib")]:::model
    SavedModelsBiLSTM[(" d_models/<br/>w2v_lstm_model.pt<br/>w2v_lstm_vocabulary.pt")]:::model

    %% ===== ПОТОК 1: ОБУЧЕНИЕ WORD2VEC (общий для обоих пайплайнов) =====
    ProcessedData -->|"1. Reading cleaned texts"| TrainW2V
    TrainW2V -->|"2. Training Word2Vec<br/>(Skip-Gram, window=5)"| W2VModel
    W2VModel -->|"3. Saving model<br/>(18,719 words)"| W2VModel

    %% ===== ПОТОК 2А: WORD2VEC + LOGISTIC REGRESSION =====
    ProcessedData -->|"4. Reading cleaned texts"| ExtractW2V
    W2VModel -->|"5. Loading Word2Vec<br/>(lookup table)"| ExtractW2V
    ExtractW2V -->|"6. Mean pooling<br/>(word vectors → text vector)"| EmbeddedDataLR
    EmbeddedDataLR -->|"7. Reading w2v_embedded_train.csv<br/>(128 features)"| TrainLR
    TrainLR -->|"8. Splitting train/val<br/>(stratified)"| ModelsLR
    ModelsLR -->|"9. Training Logistic Regression<br/>on dense embeddings"| SavedModelsLR

    %% ===== ПОТОК 2Б: WORD2VEC + BiLSTM (ЗАМОРОЖЕННЫЕ ЭМБЕДДИНГИ) =====
    ProcessedData -->|"10. Reading cleaned texts"| TrainBiLSTM
    TrainBiLSTM -->|"11. Loading Word2Vec<br/>(for embeddings)"| W2VModel
    W2VModel -->|"12. Creating embedding matrix<br/>(vocab_size × 128)"| TrainBiLSTM
    TrainBiLSTM -->|"13. Building Vocabulary &<br/>Padding/Truncation"| DataLoader
    DataLoader -->|"14. Creating PyTorch DataLoaders"| TrainBiLSTM
    TrainBiLSTM -->|"15. Initializing TextLSTMFrozen<br/>(frozen embeddings)"| ModelsDL
    ModelsDL -->|"16. Forward/Backward pass<br/>(only LSTM + Attention + FC)"| TrainingUtils
    TrainingUtils -->|"17. Saving best weights & vocab"| SavedModelsBiLSTM

    %% ===== ПОТОК 3А: ИНФЕРЕНС WORD2VEC + LR =====
    RunInferenceLR -.->|"Receives new raw text"| Preprocessing
    Preprocessing -.->|"18. preprocess_text()"| RunInferenceLR
    RunInferenceLR -.->|"19. Load word2vec_sports.model"| W2VModel
    W2VModel -.->|"20. Word vectors<br/>(mean pooling)"| RunInferenceLR
    RunInferenceLR -.->|"21. 128-dim vector"| RunInferenceLR
    RunInferenceLR -.->|"22. Load w2v_logistic_regression.joblib"| SavedModelsLR
    SavedModelsLR -.->|"23. predict_proba()"| RunInferenceLR
    RunInferenceLR -.->|"24. Category + Confidence"| RunInferenceLR

    %% ===== ПОТОК 3Б: ИНФЕРЕНС WORD2VEC + BiLSTM =====
    RunInferenceBiLSTM -.->|"Receives new raw text"| Preprocessing
    Preprocessing -.->|"25. preprocess_text()"| RunInferenceBiLSTM
    RunInferenceBiLSTM -.->|"26. Load word2vec_sports.model<br/>(for embedding matrix)"| W2VModel
    W2VModel -.->|"27. Create embedding matrix<br/>(vocab_size × 128)"| RunInferenceBiLSTM
    RunInferenceBiLSTM -.->|"28. Load w2v_lstm_vocabulary.pt"| SavedModelsBiLSTM
    SavedModelsBiLSTM -.->|"29. Tokenize, Pad, Truncate<br/>(to MAX_SEQ_LENGTH)"| DataLoader
    DataLoader -.->|"30. PyTorch Tensor [1, 128]"| RunInferenceBiLSTM
    RunInferenceBiLSTM -.->|"31. Load w2v_lstm_model.pt"| SavedModelsBiLSTM
    SavedModelsBiLSTM -.->|"32. model.forward() + Softmax"| RunInferenceBiLSTM
    RunInferenceBiLSTM -.->|"33. Category + Confidence"| RunInferenceBiLSTM
```

## Architecture BERT as a Feature Extractor (LR + BiLSTM)
```mermaid
graph TD
    %% Стили
    classDef data fill:#f9f2f4,stroke:#c7254e,stroke-width:2px,rx:5,ry:5
    classDef module fill:#e8f4f8,stroke:#2980b9,stroke-width:2px,rx:5,ry:5
    classDef script fill:#fff2cc,stroke:#d6b656,stroke-width:2px,rx:5,ry:5
    classDef model fill:#e2f0d9,stroke:#548235,stroke-width:2px,rx:5,ry:5
    classDef notebook fill:#f0e6ff,stroke:#8e44ad,stroke-width:2px,rx:5,ry:5

    %% ===== УЗЛЫ: ДАННЫЕ =====
    ProcessedData[(" a_data/ab_processed/<br/>preprocessed_train.csv")]:::data
    BertModel[(" HuggingFace:<br/>bert-base-multilingual-cased<br/>(178M params, 768-dim)")]:::model
    EmbeddedData[(" a_data/ab_processed/<br/>bert_embedded_train.csv<br/>(768 features)")]:::data

    %% ===== УЗЛЫ: МОДУЛИ (b_scr) =====
    Preprocessing[" b_scr/bc_preprocessing.py<br/>Cleaning + lemmatization<br/>(spaCy + NLTK)"]:::module
    BertExtractor[" b_scr/bl_bert_extractor.py<br/>AutoTokenizer + AutoModel<br/>[CLS] token, NO normalization"]:::module
    BertInference[" b_scr/bm_bert_inference.py<br/>Global BERT model loaded<br/>+ predict_single_text_bert()"]:::module
    Models[" b_scr/be_models.py<br/>Logistic Regression<br/>+ CatBoost (isinstance check)"]:::module

    %% ===== УЗЛЫ: СКРИПТЫ (e_scripts) =====
    ExtractBert[" e_scripts/es_extract_bert_embeddings.py"]:::script
    TrainBert[" e_scripts/et_train_bert_embeddings.py"]:::script
    RunInferenceBert[" e_scripts/eu_run_inference_bert.py"]:::script

    %% ===== УЗЛЫ: АРТЕФАКТЫ (d_models) =====
    SavedModelsLR[(" d_models/<br/>logistic_regression_bert.joblib")]:::model
    SavedModelsCB[(" d_models/<br/>catboost_model_bert.cbm")]:::model

    %% ===== ПОТОК 1: ИЗВЛЕЧЕНИЕ BERT ЭМБЕДДИНГОВ (OFFLINE) =====
    ProcessedData -->|"1. Reading cleaned texts"| ExtractBert
    ExtractBert -->|"2. Loading BERT model<br/>(AutoTokenizer + AutoModel)"| BertModel
    BertModel -->|"3. [CLS] token extraction<br/>(NO normalization, 768-dim)"| ExtractBert
    ExtractBert -->|"4. Saving embeddings<br/>(batch processing)"| EmbeddedData

    %% ===== ПОТОК 2А: ОБУЧЕНИЕ LOGISTIC REGRESSION =====
    EmbeddedData -->|"5. Reading bert_embedded_train.csv<br/>(768 features)"| TrainBert
    TrainBert -->|"6. Splitting train/val<br/>(stratified)"| Models
    Models -->|"7. Training Logistic Regression<br/>on dense embeddings"| SavedModelsLR

    %% ===== ПОТОК 2Б: ОБУЧЕНИЕ CATBOOST =====
    EmbeddedData -->|"8. Reading bert_embedded_train.csv<br/>(768 features)"| TrainBert
    TrainBert -->|"9. Splitting train/val<br/>(stratified)"| Models
    Models -->|"10. Training CatBoost<br/>on dense embeddings"| SavedModelsCB

    %% ===== ПОТОК 3А: ИНФЕРЕНС BERT + LOGISTIC REGRESSION =====
    RunInferenceBert -.->|"Receives new raw text"| BertInference
    BertInference -.->|"11. preprocess_text()"| Preprocessing
    Preprocessing -.->|"12. Cleaned text"| BertInference
    BertInference -.->|"13. Global BERT model<br/>(loaded once at import)"| BertModel
    BertModel -.->|"14. [CLS] token extraction<br/>(NO normalization)"| BertInference
    BertInference -.->|"15. 768-dim vector"| BertInference
    BertInference -.->|"16. Load logistic_regression_bert.joblib"| SavedModelsLR
    SavedModelsLR -.->|"17. predict_proba()"| BertInference
    BertInference -.->|"18. Category + Confidence"| RunInferenceBert

    %% ===== ПОТОК 3Б: ИНФЕРЕНС BERT + CATBOOST =====
    RunInferenceBert -.->|"Receives new raw text"| BertInference
    BertInference -.->|"19. preprocess_text()"| Preprocessing
    Preprocessing -.->|"20. Cleaned text"| BertInference
    BertInference -.->|"21. Global BERT model<br/>(loaded once at import)"| BertModel
    BertModel -.->|"22. [CLS] token extraction<br/>(NO normalization)"| BertInference
    BertInference -.->|"23. 768-dim vector"| BertInference
    BertInference -.->|"24. Load catboost_model_bert.cbm"| SavedModelsCB
    SavedModelsCB -.->|"25. predict_proba()"| BertInference
    BertInference -.->|"26. Category + Confidence"| RunInferenceBert
```

## Project structure
```bash
nlp_tfidf_logreg_catboost/
│
├── a_data/                          # Project data
│   ├── aa_raw/                      # Raw, original data
│   │   └── train.csv                   # Original dataset from Kaggle (38,740 rows)
│   ├── ab_processed/                # Processed data
│   │   ├── preprocessed_train.csv      # Cleaned text after preprocessing
│   │   ├── embedded_train.csv          # E5 embeddings (384 features)
│   │   ├── w2v_embedded_train.csv      # Word2Vec embeddings (128 features)
│   │   └── bert_embedded_train.csv     # BERT embeddings (768 features)
│   └── ac_eda_data/                 # Distribution analysis
│       ├── text_category_counts.csv    # Text distribution by categories
│       └── word_category_counts.csv    # Word distribution by categories
│
├── b_scr/                           # Source code
│   ├── ba_config.py                    # Configuration: paths, constants, parameters
│   ├── bb_data_loader.py               # Raw data loading and validation
│   ├── bc_preprocessing.py             # Text cleaning and lemmatization (spaCy + NLTK)
│   ├── bd_feature_extraction.py        # Feature extraction (TF-IDF + TruncatedSVD)
│   ├── be_models.py                    # Model training (Logistic Regression, CatBoost, Word2Vec)
│   ├── bf_inference.py                 # Inference: making predictions on new data
│   ├── bg_embedding_extractor.py       # Extracting embeddings in batches
│   ├── bh_inference_embeddings.py      # Embeddings Inference: making predictions on new data
│   ├── bi_data_loader_dl.py            # DataLoader for Deep Learning model
│   ├── bj_models_dl.py                 # Deep Learning Model Architectures for Text Classification
│   ├── bk_training_utils.py            # Utilities for training deep learning models
│   ├── bl_bert_extractor.py            # Extracting BERT embeddings
│   └── bm_bert_inference.py            # BERT Embeddings Inference
│
├── c_notebooks/                     #  Jupyter-notebooks for research
│   ├── logs/                        # Script execution logs
│   │   └── data_loader_20261013.log
│   ├── ca_check_data.ipynb             # Data loader verification
│   ├── cb_eda.ipynb                    # Exploratory Data Analysis (EDA)
│   ├── cc_deep_learning_exploration.ipynb # Exploratory Data Analysis (EDA) for Deep Learning
│   └── cd_word2vec_exploration.ipynb   # Exploratory Data Analysis (EDA) for Word2Vec
│
├── d_models/                        # Trained models and artifacts
│   ├── logistic_regression.joblib      # Best-performing model from the TF-IDF
│   ├── catboost_model.cbm              # CatBoost model trained on raw TF-IDF features
│   ├── catboost_model_svd.cbm          # CatBoost trained on features after SVD (150 components)
│   ├── tfidf_vectorizer.joblib         # TF-IDF vectorizer for inference
│   ├── tfidf_svd_pipeline.joblib       # TF-IDF + SVD pipeline for inference
│   ├── fcn_model.pt                    # Deep Learning (FCN) model weights
│   ├── dl_vocabulary.pt                # Deep Learning (FCN) mode dictionary and class mapping
│   ├── bilstm_model.pt                 # Deep Learning (RNN) model weights
│   ├── bilstm_vocabulary.pt            # Deep Learning (RNN) mode dictionary and class mapping
│   ├── cnn_model.pt                    # Deep Learning (CNN) model weights
│   ├── cnn_vocabulary.pt               # Deep Learning (CNN) mode dictionary and class mapping
│   ├── word2vec_sports.model           # Word2Vec model trained
│   ├── w2v_logistic_regression.joblib  # Word2Vec + LR model trained for inference
│   ├── w2v_lstm_model.pt               # Word2Vec + LSTM model weights
│   ├── w2v_lstm_vocabulary.pt          # Word2Vec + LSTM mode dictionary and class mapping
│   ├── logistic_regression_bert.joblib # BERT + LR model trained for inference
│   └── catboost_model_bert.cbm         # BERT + CatBoost model trained for inference
│
├──  e_scripts/                       # Entry points
│   ├── ea_train_logistic_regression.py # Training Logistic Regression
│   ├── eb_train_catboost.py            # Training CatBoost (with optional SVD)
│   ├── ec_run_inference.py             # Testing inference using examples
│   ├── ed_extract_embeddings.py        # Extracting embeddings from cleaned texts
│   ├── ee_train_embeddings.py          # training LR and CatBoost on embeddings
│   ├── ef_run_inference_embeddings.py  # inference on embeddings + OOD check
│   ├── eg_train_fcn.py                 # training FCN on text data
│   ├── eh_run_inference_dl.py          # inference FCN
│   ├── ei_train_bilstm_rnn.py          # training RNN on text data
│   ├── ej_run_inference_rnn.py         # inference RNN
│   ├── ek_train_cnn.py                 # training CNN on text data
│   ├── el_run_inference_cnn.py         # inference CNN
│   ├── em_train_word2vec.py            # training Word2Vec
│   ├── en_extract_w2v_embeddings.py    # Extracting embeddings from cleaned texts
│   ├── eo_train_w2v_lr.py              # training Word2Vec + LR
│   ├── ep_run_inference_w2v.py         # inference Word2Vec + LR
│   ├── eq_train_w2v_lstm.py            # training Word2Vec + LSTM
│   ├── er_run_inference_w2v_lstm.py    # inference Word2Vec + LSTM
│   ├── es_extract_bert_embeddings.py   # Extracting BERT embeddings from cleaned texts
│   ├── et_train_bert_embeddings.py     # training LR and CatBoost on BERT embeddings
│   ├── eu_run_inference_bert.py        # inference on BERT embeddings + OOD check
│   └── ev_train_bert_finetune.py       # Fine-tuning BERT
│
├── plots/                           #  Visualizations from EDA
│   ├── dl_text_lengths.png             # Text lengths for Deep Learning
│   ├── dl_vocabulary.png               # Vocabulary Analysis for Deep Learning
│   ├── fcn_training_history.png        # Cross-Entropy Loss and Classification Accuracy (FCN)
│   ├── bilstm_training_history.png     # Cross-Entropy Loss and Classification Accuracy (RNN)
│   ├── cnn_training_history.png        # Cross-Entropy Loss and Classification Accuracy (CNN)
│   ├── image-1.png                     # Text lengths (before cleaning)
│   ├── image-2.png                     # Top 20 words (before cleaning)
│   ├── image-3.png                     # Top 15 words in the 'football' category
│   ├── image-4.png                     # Top 20 words (after cleaning)
│   ├── image-5.png                     # Text lengths (after cleaning)
│   ├── image.png                       # Category distribution
│   ├── w2v_pca_2d.html                 # Word2Vec Embeddings: PCA Visualization
│   ├── w2v_pca_2d.png                  # Word2Vec Embeddings: PCA Visualization
│   ├── w2v_tsne_2d.html                # Word2Vec Embeddings: t-SNE Visualization
│   ├── w2v_tsne_2d.png                 # Word2Vec Embeddings: t-SNE Visualization
│   ├── w2v_umap_2d.html                # Word2Vec Embeddings: UMAP Visualization
│   ├── w2v_umap_2d.png                 # Word2Vec Embeddings: UMAP Visualization
│   ├── w2v_vs_tfidf_distribution.png   # Distribution and Lexical uniqueness coefficient
│   └── w2v_lstm_training_history.png   # Cross-Entropy Loss and Classific Accuracy (Word2Vec + LSTM)
│
├── .gitignore                          # Git exclusions (data, cache, logs)
├── LICENSE
├── README.md                           # Project documentation
└── requirements.txt
```

## Part 1. EDA for TF-IDF and Embeddings
### 1.1. Analysis of the target variable (Classes)
1. Perfect balance – All 13 categories have roughly the same number of posts (1,962–2,412). This means we won't have to deal with class imbalance when training the models.
2. Duplicates removed: 2,966 duplicates (almost 8% of the data) – a good cleaning result.

![Распределение категорий в обучающей выборке](plots/image.png)

#### Text length statistics
Strong right skew:
1. Most texts are short (0–100 words)
2. There is a long tail of infrequent long texts (up to 504 words)
3. This is typical for social media: many short posts, few long articles
Key figures:
1. min = 4 words – very low; 4-word texts are almost useless for classification
2. median = 35 words – half of all texts are shorter than 35 words
3. mean = 61 words – average length (higher than the median due to long texts)
4. max = 504 words – includes full-length articles

![Статистика длины текста](plots/image-1.png)

#### Number of texts with a length of ≤ 10 words: 2,484
2,484 texts (8.7% of the total) is not a large number. And most importantly: they are meaningful.
Examples:
- "Пожалуй празднования гола лучше в этом сезоне уже не будет"
- "Даниил Медведев передает привет из солнечного Монако"
- "Фабрицио Романо сообщает что Тен Хаг подписал контракт с МЮ"
Short texts do not need to be deleted. They contain information, and the model can classify them.

#### Frequency analysis (searching for noise and patterns)
Analysis of the top 20 words and the top 15 category words revealed:
- Many stop words – we will handle this using NLTK
- "33" is an artifact – we will remove it
- There are standalone digits that carry no meaning – we will remove them

![Топ-20 слов](plots/image-2.png)
![Топ-15 слов категории](plots/image-3.png)

#### Frequency analysis and text length distribution AFTER cleaning and lemmatization
Filler words (should be added to the stop-word list):
- Pronouns and particles
    'я', 'мы', 'все', 'это', 'тот', 'та', 'так', 'же', 'бы', 'ли',
    'свой', 'наш', 'ваш', 'его', 'её', 'их', 'мой', 'твой',
- Adverbs and adjectives (too general)
    'очень', 'хороший', 'новый', 'первый', 'последний', 'большой',
- Linking verbs
    'стать', 'быть', 'являться',
- Common nouns
    'день', 'время', 'место', 'год', 'раз', 'часть', 'сторона'

![Топ-20 слов ПОСЛЕ очистки и лемматизации](plots/image-4.png)
![Статистика длины текста ПОСЛЕ очистки и лемматизации](plots/image-5.png)

#### Final cleaning
- The words "свой", "наш", "хороший", "стать", "первый", "быть", "новый" have disappeared from the top list.
- The average text length decreased from 38.68 to 36.89 words
- There are now more sports terms among the top entries: "команда", "игра", "матч", "сезон", "турнир", "чемпионат", "игрок", "гонка", "победа", "чемпион"

### 1.2. TF-IDF. Model training and comparison (Logistic Regression vs CatBoost vs CatBoost + TruncatedSVD)

#### Logistic Regression on TF-IDF features
```bash
2026-10-18 03:00:48,507 - INFO -  - Logistic Regression - Accuracy: 0.8129 (81.29%)
2026-10-18 03:00:48,654 - INFO - Classification Report:
              precision    recall  f1-score   support

   athletics       0.93      0.85      0.89       415
   autosport       0.88      0.82      0.85       482
  basketball       0.88      0.80      0.84       392
  boardgames       0.89      0.94      0.91       404
      esport       0.64      0.75      0.69       434
     extreme       0.54      0.76      0.64       441
    football       0.82      0.74      0.78       446
      hockey       0.84      0.81      0.82       464
martial_arts       0.77      0.73      0.75       462
   motosport       0.88      0.82      0.85       435
      tennis       0.97      0.92      0.94       469
  volleyball       0.90      0.79      0.84       443
winter_sport       0.81      0.84      0.83       437

    accuracy                           0.81      5724
   macro avg       0.83      0.81      0.82      5724
weighted avg       0.83      0.81      0.82      5724
```
**Champions** (F1 > 0.85):
- `tennis` (0.94), `board games` (0.91), `athletics` (0.89), `volleyball` (0.84), `autosport` (0.85), and `motorsports` (0.85).
- These categories have a very specific vocabulary. Terms such as `шлем`, `трасса`, `шайба`, `настольная` and `спринт` appear almost exclusively within their respective categories. TF-IDF assigns them very high weights, making them easy for the model to detect.

**Underperformers** (F1 < 0.75):
- `extreme` (0.64), `esport` (0.69), `martial arts` (0.75), and `football` (0.78).
- Overlapping vocabulary: Words like `игра`, `матч`, `победа`, `команда`, and `турнир` are used across all these categories. TF-IDF identifies these as high-frequency terms and lowers their weight.
- Class similarity: `extreme` and `martial arts` may describe similar actions (e.g., `удар`, `тренировка`, `соревнование`). `esport` may employ terminology similar to that used for conventional games.

#### CatBoost on TF-IDF features
```bash
2026-10-18 22:11:49,079 - INFO -  - CatBoost - Accuracy: 0.6890 (68.90%)
2026-10-18 22:11:49,215 - INFO - Classification Report:
              precision    recall  f1-score   support

   athletics       0.94      0.71      0.81       415
   autosport       0.86      0.75      0.80       482
  basketball       0.97      0.58      0.73       392
  boardgames       0.75      0.79      0.77       404
      esport       0.60      0.57      0.58       434
     extreme       0.27      0.78      0.41       441
    football       0.72      0.60      0.65       446
      hockey       0.72      0.71      0.71       464
martial_arts       0.82      0.52      0.64       462
   motosport       0.84      0.71      0.77       435
      tennis       0.88      0.86      0.87       469
  volleyball       0.91      0.67      0.77       443
winter_sport       0.76      0.71      0.73       437

    accuracy                           0.69      5724
   macro avg       0.77      0.69      0.71      5724
weighted avg       0.77      0.69      0.71      5724
```
When comparing `Logistic Regression` and `CatBoost`, accuracy dropped from 81.29% (Logistic Regression) to 68.90% (CatBoost).

1. **Nature of the data (Sparsity)**: The `X_train` matrix has dimensions (22895, 10000). This means there are 10,000 features, approximately 99% of which are zeros (since any single text uses only a tiny fraction of the 10,000 available words).
2. **Logistic Regression** performs well with sparse data. A linear model simply assigns a high weight to relevant words (for example, `шайба` might be associated with `hockey`) and ignores the zeros.
3. **Decision trees (such as CatBoost)** do not handle sparse data well. At each step, a tree attempts to find a single feature that best splits the data. When 99% of the features are zeros, the tree ends up `guessing` and constructing overly complex, convoluted rules, which leads to overfitting on noise.

In the experiments, `Logistic Regression` (81.3%) outperformed `CatBoost` (68.9%) when using raw TF-IDF features. This result is expected, given the high sparsity of the feature matrix (10,000 columns, ~99% zeros) - a condition that linear models handle better than tree-based ensembles. To improve CatBoost's performance, the use of dimensionality reduction (**TruncatedSVD**) is recommended.

#### CatBoost on TF-IDF features + TruncatedSVD
**Hypothesis**: Increasing the number of components from 150 to 500 will provide the model with new, useful information and increase Accuracy up to 78-83%.
```bash
2026-10-19 02:08:09,897 - INFO -  - CatBoost (SVD) - Accuracy: 0.6941 (69.41%)
2026-10-19 02:08:10,022 - INFO - Classification Report:
              precision    recall  f1-score   support

   athletics       0.86      0.80      0.83       415
   autosport       0.81      0.74      0.77       482
  basketball       0.72      0.67      0.70       392
  boardgames       0.80      0.80      0.80       404
      esport       0.52      0.55      0.54       434
     extreme       0.39      0.64      0.49       441
    football       0.68      0.58      0.63       446
      hockey       0.71      0.72      0.72       464
martial_arts       0.68      0.59      0.63       462
   motosport       0.81      0.74      0.77       435
      tennis       0.87      0.88      0.87       469
  volleyball       0.76      0.58      0.66       443
winter_sport       0.66      0.73      0.69       437

    accuracy                           0.69      5724
   macro avg       0.71      0.69      0.70      5724
weighted avg       0.71      0.69      0.70      5724
```
- **Accuracy**: 69.04% to 69.41% (a change within the margin of statistical error, meaning no actual improvement).
- **Training time**: 1.5 minutes to 4.5 minutes (a 3-fold increase).
**Conclusion**: The hypothesis was not supported. Increasing the number of components from 150 to 500 did not provide the model with any new, useful information; instead, it merely added computational noise. The first 150 SVD components already captured ~85–90% of the meaningful variance (semantic topics) in this dataset. The remaining 350 components consist primarily of noise and infrequent, unstable word combinations, which only hinder the decision trees from establishing clear rules.

#### Comparison of models using TF-IDF features:
In our experiments, `Logistic Regression` (81.3%) significantly outperformed `CatBoost` (~69%).
We tested the hypothesis that decision trees are hindered by high data sparsity (10,000 features). To investigate this, we applied dimensionality reduction to obtain dense features using TruncatedSVD (with 150 and 500 components).

**Result**: Compressing the data accelerated CatBoost training by a factor of 6, but did not yield any improvement in performance. This confirms that for text classification tasks based on word frequencies (TF-IDF), linear models serve as an optimal baseline, as they are better suited for handling sparse, discrete signals.

### 1.3. Inference Results on Test Texts

Following the training of both models, a blind test was conducted using 7 texts (including out-of-domain samples and "garbage" input).

**Key Findings:**
- **Logistic Regression** demonstrated higher accuracy and better-calibrated confidence scores.
- **CatBoost + SVD** misclassified an obvious text about football (predicting "hockey" instead), which suggests a loss of information during feature compression.
- For an **out-of-domain text** (about a café), `Logistic Regression (LR) returned a confidence score of 16%`, while `CatBoost returned 34%`. This makes LR a safer choice for production environments, where a threshold for filtering out "non-sports" content is essential.

**Decision:** `Logistic Regression` is selected for the TF-IDF-based production pipeline, as it serves as a more reliable and interpretable baseline.

### 1.4. Pretrained Embeddings. Model training and comparison (Logistic Regression vs CatBoost)

#### Embeddings extraction
```bash
2026-10-25 22:40:30,526 - INFO -  Embeddings extracted: (28619, 384)
2026-10-25 22:40:41,442 - INFO -  Embeddings are saved in: a_data\ab_processed\embedded_train.csv
2026-10-25 22:40:41,442 - INFO - File size: 127.95 МБ
2026-10-25 22:40:41,442 - INFO - 
 Statistics:
2026-10-25 22:40:41,442 - INFO -   Number of texts: 28619
2026-10-25 22:40:41,442 - INFO -   Embedding dimension: 384
2026-10-25 22:40:41,442 - INFO -   Columns: oid, category, emb_0...emb_383
```
**Analysis of the result**
1. File size:
- 127.95 MB for 28,619 rows and 384 features - this is highly compact and efficient.
2. Structure of `embedded_train.csv`:
- It contains an `oid`, a `category`, and 384 columns (`emb_0` ... `emb_383`).
Each of these 384 columns is not merely a random number, but a coordinate representing meaning within a multidimensional space. Texts with similar meanings now have coordinates that are close to one another across all 384 of these axes.

#### Pretrained Embeddings + Logistic Regression
```bash
2026-10-27 02:04:23,317 - INFO -  - Logistic Regression - Accuracy: 0.7572 (75.72%)
2026-10-27 02:04:23,456 - INFO - Classification Report:
              precision    recall  f1-score   support

   athletics       0.79      0.81      0.80       415
   autosport       0.86      0.74      0.79       482
  basketball       0.75      0.71      0.73       392
  boardgames       0.86      0.88      0.87       404
      esport       0.65      0.76      0.70       434
     extreme       0.49      0.65      0.56       441
    football       0.74      0.74      0.74       446
      hockey       0.82      0.75      0.79       464
martial_arts       0.76      0.67      0.71       462
   motosport       0.84      0.79      0.81       435
      tennis       0.92      0.87      0.90       469
  volleyball       0.77      0.68      0.72       443
winter_sport       0.73      0.80      0.77       437

    accuracy                           0.76      5724
   macro avg       0.77      0.76      0.76      5724
weighted avg       0.77      0.76      0.76      5724
```

#### Pretrained Embeddings + CatBoost
```bash
2026-10-27 02:07:51,155 - INFO -  - CatBoost - Accuracy: 0.7201 (72.01%)
2026-10-27 02:07:51,290 - INFO - Classification Report:
              precision    recall  f1-score   support

   athletics       0.82      0.79      0.80       415
   autosport       0.84      0.72      0.78       482
  basketball       0.71      0.65      0.68       392
  boardgames       0.80      0.85      0.83       404
      esport       0.63      0.73      0.68       434
     extreme       0.46      0.59      0.52       441
    football       0.64      0.67      0.65       446
      hockey       0.76      0.71      0.73       464
martial_arts       0.68      0.61      0.64       462
   motosport       0.81      0.77      0.79       435
      tennis       0.89      0.86      0.87       469
  volleyball       0.75      0.65      0.69       443
winter_sport       0.68      0.78      0.73       437

    accuracy                           0.72      5724
   macro avg       0.73      0.72      0.72      5724
weighted avg       0.73      0.72      0.72      5724
```
#### Experimental results and selection of the model

During the development process, a comparison was made between three approaches to text vectorization and two classification algorithms:
```bash
| Model               | Vectorizer            | Size   | Accuracy (Val) | Training time |
| Logistic Regression | TF-IDF (N-grams)      | 10 000 | 81.29%         | ~3 sec        |
| CatBoost            | TF-IDF + TruncatedSVD | 150    | 69.41%         | ~1.5 min      |
| Logistic Regression | E5 Embeddings         | 384    | 75.72%         | ~2 sec        |
| CatBoost            | E5 Embeddings         | 384    | 72.01%         | ~3.5 min      |
```

#### Key takeaways:
1. **The Triumph of Simplicity (Occam’s Razor):** The combination of TF-IDF and Logistic Regression yielded the best results. For classification tasks involving short texts with distinct keywords (such as team names or types of sports), the frequency-based approach (TF-IDF) preserves a more discrete and useful signal than generalized semantic embeddings.
2. **Limitations of pre-trained embeddings:** While the `multilingual-e5-small` model is excellent for general-purpose tasks, it lost some of the domain-specific nuances of the sports slang used on Russian-language social media, which resulted in a ~5.5% drop in accuracy compared to TF-IDF.
3. **CatBoost behavior:** When using sparse data (TF-IDF), CatBoost showed a tendency to overfit. With dense data (embeddings), it failed to outperform a linear model, which suggests that the classes are well linearly separable within this embedding space.

#### Inference analysis and out-of-distribution (OOD) detection
Beyond accuracy metrics, it is critically important to consider how a model behaves when faced with new, noisy, or irrelevant data. Confidence comparative inference test was conducted:
```bash
| Test scenario            | TF-IDF + LR      | Embeddings + LR      | Embeddings + CatBoost|
| Obvious Sport (Football) | football (47.2%) | football (59.0%)     | football (43.9%)     |
| OOD (Text about a cafe)  | extreme (16.2%)  | martial_arts (14.7%) | martial_arts (13.3%) |
| Garbage ("33 33 33")     | Rejected (0.0%)  | Rejected (0.0%)      | Rejected (0.0%)      |
```

#### Production Takeaways:
1. **Safety:** Models based on embeddings exhibit lower and more honest confidence scores (< 15%) when encountering out-of-distribution (OOD) or irrelevant text. This makes it straightforward to implement a threshold filter (e.g., `if confidence < 0.20: reject`) to protect the system from junk input.
2. **Error Correction:** Using `CatBoost with embeddings` successfully resolved a classification error related to "football" that occurred when using sparse TF-IDF representations.
3. **Preprocessing Efficiency:** Filtering out junk data during the `preprocess_text` stage works flawlessly, preventing unnecessary computations and false positives.

**Final Conclusion for Embeddings:** 
Although the `TF-IDF + Logistic Regression `approach achieved higher accuracy (81.3% vs. 75.7%)—largely due to its superior ability to capture specific sports slang—the, pipeline based on **Embeddings + Logistic Regression** is a more reliable and safer choice for a production environment, thanks to its better confidence calibration and greater robustness to out-of-distribution (OOD) data.

## Part 2. EDA for Deep Learning (FCN, RNN, CNN)
### 2.1. Analysis of text lengths
Text length statistics:
```bash
count    28619.000000
mean        36.012404
std         41.353061
min          2.000000
25%         10.000000
50%         21.000000
75%         45.000000
max        319.000000
```
![Статистика длины текста](plots/dl_text_lengths.png)

#### Vocabulary analysis
**Overall dictionary statistics:**
- Total words (including repetitions): 1,030,639
- Unique words: 80,303

**Rare words (occurring once):**
- Count: 40,663
- Share of the vocabulary: 50.6%
![Статистика словаря](plots/dl_vocabulary.png)

#### Recommendations for Deep Learning Models

**Recommended hyperparameters:**
1. max_length (MAX_SEQ_LENGTH): 121
- Covers 95% of texts
- Information loss: ~5% of texts will be truncated
- Padding: ~70% of tokens will be <PAD>

2. vocab_size (MAX_VOCAB_SIZE): 10,000
- Limit the vocabulary to the top 10,000 words
- Rare words will be replaced with <UNK>

3. embedding_dim: 100–300
- 100: faster, requires less memory
- 300: higher quality, but slower

#### The test of DataLoader for Deep Learning models
Checking the first batch:
- Texts shape: `torch.Size([64, 128])` - The batch contains 64 texts, and each has a length of exactly 128.
- Labels shape: `torch.Size([64])`
- Example of text (first 20 indices): tensor([138, 429, 955, 429, 2026, 7371, 3182, 405, 124, 7763, 827, 965, 156, 746, 2389, 1866, **1**, 81, 4384, 340]) - The **1** in the tensor is our `<UNK>` token. It means that a rare word - the one not included in the top 10,000 - appeared in this text.
- Label: 12 -> winter_sport - Mapping strings to numbers (`word2idx`) and back (`idx2word`) works correctly.
- Number of `<PAD>` tokens: 0 - In this particular text from the first batch, there were 128 words or more. Consequently, `truncation` occurred instead of `padding`.

### 2.2. Analysis of results after training FCN on text data
1. **Early stopping worked perfectly:**
- The model continued to improve up to **the 7th epoch** (Val Acc: `75.98%`, Val Loss: `0.9031`).
- There were **no improvements** during epochs 8, 9, and 10.
- At the 10th epoch, the `patience=3` condition was met, training stopped, and the script automatically reverted the model weights to those from the best epoch - the 7th. **This saved the model from overfitting.**
```bash
2026-11-07 23:15:13,505 - INFO - Starting training
 - Starting training on the device: CPU
 - Epoch 1: New record! Val Loss: 1.7282, Val Acc: 0.4920                          
 - Epoch 2: New record! Val Loss: 1.2825, Val Acc: 0.6296                          
 - Epoch 3: New record! Val Loss: 1.1007, Val Acc: 0.6843                          
 - Epoch 4: New record! Val Loss: 1.0055, Val Acc: 0.7147                          
 - Epoch 5: New record! Val Loss: 0.9633, Val Acc: 0.7362                          
 - Epoch 6: New record! Val Loss: 0.9220, Val Acc: 0.7460                          
 - Epoch 7: New record! Val Loss: 0.9031, Val Acc: 0.7598
 - Epoch 8: No improvement (1/3)
 - Epoch 9: No improvement (2/3)
 - Epoch 10: No improvement (3/3)
 - Early stopping triggered at epoch 10.
 - The best weights were from the epoch 7 with Val Loss: 0.9031
```
![Статистика обучения](plots/fcn_training_history.png)

**Final accuracy (FCN)**: 77.62%

#### Inference analysis of a Deep Learning model (FCN)

Beyond accuracy metrics, the model’s behavior on new data is critically important. Testing on control cases has shown:
```bash
| Test      | Prediction | Confidence | Comment                                                             |
| Football  | football   | 78.64%     | Confidence is slightly lower due to general terms                   |
|           |            |            | (`сборная`, `победа`) that are also common in other sports          |
| F-1       | autosport  | 100.00%    | The model has learned specific semantic clusters exceptionally well |
| Café (OOD)| volleyball | 40.95%     | Confidence drops sharply, as the model "realizes" that the text     |
|           |            |            | is far removed from the realm of sports                             |
| Garbage   | Rejected   | 0.00%      | The preprocessing step correctly filters out empty input before it  |
|           |            |            | reaches the neural network stage                                    |
```

#### Selection of the model after FCN
Let’s compare this with previous experiments:
```bash
| Model               | Vectorizer            | Size   | Accuracy (Val) | Training time |
| Logistic Regression | TF-IDF (N-grams)      | 10 000 | 81.29%         | ~3 sec        |
| CatBoost            | TF-IDF + TruncatedSVD | 150    | 69.41%         | ~1.5 min      |
| Logistic Regression | E5 Embeddings         | 384    | 75.72%         | ~2 sec        |
| CatBoost            | E5 Embeddings         | 384    | 72.01%         | ~3.5 min      |
| FCN (PyTorch)       | Word Embeddings       | 100    | 77.62%         | ~30 sec       |
```

**Conclusion:** A simple FCN architecture with learnable embeddings proved to be a robust solution (`77.62% accuracy`), outperforming heavy pre-trained embeddings (`E5 + LR: 75.72%`) due to better adaptation to the specific sports slang present in the dataset. This proves that for highly specialized domains (like sport), training your own embeddings from scratch often works better than using general-purpose models.

### 2.3. Analysis of results after training RNN on text data
**Early stopping worked perfectly:**
- The model continued to improve up to **the 17th epoch** (Val Acc: `79.72%`, Val Loss: `0.7624`).
- There were **no improvements** during epochs 18, 19, and 20.
- At the 20th epoch, the `patience=3` condition was met, training stopped, and the script automatically reverted the model weights to those from the best epoch - the 17th. **This saved the model from overfitting.**
```bash
 - Epoch 1: New record! Val Loss: 1.5868, Val Acc: 0.4878
 - Epoch 2: New record! Val Loss: 1.2075, Val Acc: 0.6188
 - Epoch 3: New record! Val Loss: 1.0480, Val Acc: 0.6709
 - Epoch 4: New record! Val Loss: 0.9664, Val Acc: 0.6965
 - Epoch 5: New record! Val Loss: 0.9080, Val Acc: 0.7224
 - Epoch 6: New record! Val Loss: 0.8776, Val Acc: 0.7310
 - Epoch 7: New record! Val Loss: 0.8532, Val Acc: 0.7442
 - Epoch 8: New record! Val Loss: 0.8138, Val Acc: 0.7589
 - Epoch 9: No improvement (1/3)                    
 - Epoch 10: New record! Val Loss: 0.7961, Val Acc: 0.7680
 - Epoch 11: No improvement (1/3)                    
 - Epoch 12: New record! Val Loss: 0.7765, Val Acc: 0.7823
 - Epoch 13: No improvement (1/3)              
 - Epoch 14: New record! Val Loss: 0.7735, Val Acc: 0.7886
 - Epoch 15: No improvement (1/3)                      
 - Epoch 16: No improvement (2/3)                 
 - Epoch 17: New record! Val Loss: 0.7624, Val Acc: 0.7972
 - Epoch 18: No improvement (1/3)
 - Epoch 19: No improvement (2/3)
 - Epoch 20: No improvement (3/3)
 - Early Stopping triggered at epoch 20.
 - The best weights were from the epoch 17 with Val Loss: 0.7624
```
![Статистика обучения](plots/bilstm_training_history.png)

**Final accuracy (RNN)**: 79.72%

**Why did BiLSTM win?**
- **Accounting for sequence**: BiLSTM understands that "Messi scored a goal" and "A goal was scored by Messi" mean the same thing, whereas an FCN sees only a collection of words.
- **Attention works**: The attention mechanism learned to ignore stop words and `<PAD>` tokens, focusing instead on key tokens (`команда`, `гол`, `матч`).
- **Bidirectionality**: The model "reads" the text from left to right and from right to left, capturing the full context of each word.

#### Inference analysis of a Recurrent neural network (RNN)

No model is perfect. BiLSTM has a better grasp of context, but it can fall victim to strong biases present in the training data.
```bash
| Test      | Prediction | Confidence | Comment                                                             |
| Football  | hockey     | 75.43%     | This is a classic example of how a neural network learns from       | 
|           |            |            | statistical correlations in data, rather than from "common sense."  |
| Café (OOD)| esport     | 57.27%     | In the training dataset, the words "друзья", "весело" and "заказ"   |
|           |            |            | might have frequently appeared in texts about esports tournaments.  |
```
#### Selection of the model after RNN
Let’s compare this with previous experiments:
```bash
| Model               | Vectorizer            | Size   | Accuracy (Val) | Training time |
| Logistic Regression | TF-IDF (N-grams)      | 10 000 | 81.29%         | ~3 sec        |
| CatBoost            | TF-IDF + TruncatedSVD | 150    | 69.41%         | ~1.5 min      |
| Logistic Regression | E5 Embeddings         | 384    | 75.72%         | ~2 sec        |
| CatBoost            | E5 Embeddings         | 384    | 72.01%         | ~3.5 min      |
| FCN (PyTorch)       | Word Embeddings       | 100    | 77.62%         | ~30 sec       |
| BiLSTM + Attention  | Word Embeddings       | 256×2  | 79.72%         | ~90 min       |
```

**Conclusion:** `BiLSTM + Attention` took second place (**79.72%**). The attention mechanism successfully learned to ignore `<PAD>` tokens and focus on key terms. However, the model proved to be more than 100 times slower to train and demonstrated a vulnerability to statistical biases in the data (for example, confidently classifying a text about `Football` as `hockey` (**75.43%**) because the phrase "сборная России" was strongly correlated with hockey in the dataset).

### 2.4. Analysis of results after training CNN on text data

**Key takeaways from CNN training:**
1. **Early stopping worked perfectly:** the model showed consistent improvement up to the 34th epoch, after which it began to fluctuate. The script automatically halted training at the 37th epoch and restored the weights from the 34th epoch (Val Acc: **78.83%**, Val Loss: **0.7156**). This is a classic example of how overfitting is prevented.
2. **CNNs represent the "sweet spot" in deep learning:**
- They nearly matched the performance of a complex `BiLSTM+Attention model` (**78.95% vs. 79.72%**).
- Yet, they train **3.5 times faster** (26 minutes vs. 90 minutes).
- And they contain **one-third the number of parameters** (1.16M vs. 3.32M).
3. **Why are CNNs superior to FCNs?** Their convolutional filters (kernel sizes of 3, 4, and 5) successfully learned to identify stable phrases - or n-grams - such as "сборная России", "Большой шлем", or "рекордную скорость" while effectively ignoring the order of the remaining words.
```bash
2026-11-15 21:20:57,010 - INFO - Training
 - Device: CPU
 - Epoch 1: New record! Val Loss: 2.2611, Val Acc: 0.3781
 - Epoch 2: New record! Val Loss: 1.9595, Val Acc: 0.4259
 - Epoch 3: New record! Val Loss: 1.7164, Val Acc: 0.5287
 - Epoch 4: New record! Val Loss: 1.5374, Val Acc: 0.5718
 - Epoch 5: New record! Val Loss: 1.3994, Val Acc: 0.6174
 - Epoch 6: New record! Val Loss: 1.2876, Val Acc: 0.6494
 - Epoch 7: New record! Val Loss: 1.1975, Val Acc: 0.6723
 - Epoch 8: New record! Val Loss: 1.1228, Val Acc: 0.6878
 - Epoch 9: New record! Val Loss: 1.0629, Val Acc: 0.7042
 - Epoch 10: New record! Val Loss: 1.0146, Val Acc: 0.7095
 - Epoch 11: New record! Val Loss: 0.9738, Val Acc: 0.7248
 - Epoch 12: New record! Val Loss: 0.9423, Val Acc: 0.7287
 - Epoch 13: New record! Val Loss: 0.9118, Val Acc: 0.7378
 - Epoch 14: New record! Val Loss: 0.8854, Val Acc: 0.7402
 - Epoch 15: New record! Val Loss: 0.8726, Val Acc: 0.7467
 - Epoch 16: New record! Val Loss: 0.8456, Val Acc: 0.7521
 - Epoch 17: New record! Val Loss: 0.8312, Val Acc: 0.7510
 - Epoch 18: New record! Val Loss: 0.8239, Val Acc: 0.7497
 - Epoch 19: New record! Val Loss: 0.8071, Val Acc: 0.7598
 - Epoch 20: New record! Val Loss: 0.7924, Val Acc: 0.7655
 - Epoch 21: New record! Val Loss: 0.7736, Val Acc: 0.7685
 - Epoch 22: New record! Val Loss: 0.7710, Val Acc: 0.7683
 - Epoch 23: New record! Val Loss: 0.7579, Val Acc: 0.7729
 - Epoch 24: New record! Val Loss: 0.7519, Val Acc: 0.7736
 - Epoch 25: New record! Val Loss: 0.7466, Val Acc: 0.7776
 - Epoch 26: New record! Val Loss: 0.7444, Val Acc: 0.7760
 - Epoch 27: New record! Val Loss: 0.7373, Val Acc: 0.7809
 - Epoch 28: New record! Val Loss: 0.7306, Val Acc: 0.7806
 - Epoch 29: New record! Val Loss: 0.7272, Val Acc: 0.7849
 - Epoch 30: No improvement (1/3)
 - Epoch 31: New record! Val Loss: 0.7205, Val Acc: 0.7844
 - Epoch 32: No improvement (1/3)
 - Epoch 33: New record! Val Loss: 0.7194, Val Acc: 0.7837
 - Epoch 34: New record! Val Loss: 0.7156, Val Acc: 0.7883
 - Epoch 35: No improvement (1/3)
 - Epoch 36: No improvement (2/3)
 - Epoch 37: No improvement (3/3)
 - Early Stopping triggered at epoch 37.
 - The best weights were from the epoch 34 with Val Loss: 0.7156
```
![Статистика обучения](plots/cnn_training_history.png)

**Final accuracy (CNN)**: 78.95%

#### Inference analysis of a Convolutional Neural Network (CNN-1D)
**Convolutional filters** (with kernel sizes of 3 and 4) **excel at recognizing local patterns (n-grams)**, such as "футбольный матч" while **ignoring the global context** that misled the recurrent network.
```bash
| Test      | Prediction | Confidence | Comment                                                             |
| Football  | football   | 75.08%     | CNN confidently returned "football"                                 | 
| Café (OOD)| esport     | 20.7%      | Confidence dropped - the best result among all deep learning models |
```

#### Selection of the model after СNN
Let’s compare this with previous experiments:
```bash
| Model               | Vectorizer            | Size   | Accuracy (Val) | Training time | OOD Conf. |
| Logistic Regression | TF-IDF (N-grams)      | 10 000 | 81.29%         | ~3 sec        | 16.2%     |
| CatBoost            | TF-IDF + TruncatedSVD | 150    | 69.41%         | ~1.5 min      | -         |
| Logistic Regression | E5 Embeddings         | 384    | 75.72%         | ~2 sec        | 14.7%     |
| CatBoost            | E5 Embeddings         | 384    | 72.01%         | ~3.5 min      | 13.3%     |
| FCN (PyTorch)       | Word Embeddings       | 100    | 77.62%         | ~30 sec       | 40.9%     |
| BiLSTM + Attention  | Word Embeddings       | 256×2  | 79.72%         | ~90 min       | 57.2%     |
| CNN-1D              | Word Embeddings       | 100    | 78.95%         | ~26 min       | 20.7%     |
```

#### Key Findings and Model Selection for Production

The study involved testing 7 different pipelines. The results lead to the following engineering conclusions:

1. **The Triumph of Simplicity (Occam’s Razor):** The **Logistic Regression + TF-IDF** model achieved the highest accuracy (81.29%). For short texts containing distinct markers (such as team names or types of sports), a frequency-based approach preserves more useful discrete signals than dense embeddings. Furthermore, it trains in seconds and is highly interpretable.
2. **Deep Learning Efficiency:**
- **CNN-1D** proved to be the "golden mean." It performed nearly as well as the more complex BiLSTM (78.95% vs. 79.72%) while training **3.5 times faster** and requiring **3 times fewer parameters**. Additionally, the CNN demonstrated superior OOD (out-of-distribution) detection—showing only 20.7% confidence when presented with irrelevant text—and successfully avoided the "football-related text" trap that ensnared the BiLSTM. 
- **BiLSTM + Attention** demonstrated an excellent ability to capture context; however, it proved too computationally heavy and slow for this specific task, and it was also prone to overfitting on statistical artifacts within the dataset.
3. **Why CatBoost underperformed:** Applying TruncatedSVD to sparse TF-IDF data resulted in an irreversible loss of semantic information (unique n-grams), which caused a significant drop in performance metrics.
4. **Production safety:** All deep learning models demonstrated well-calibrated confidence scores. Low confidence (< 30%) on out-of-distribution (OOD) data allows for the easy implementation of a threshold filter (e.g., `if confidence < 0.50: reject`) to protect the system from junk input.

**Final solution:**
For deployment, the **TF-IDF + Logistic Regression** pipeline was selected as the most reliable, fast, and accurate approach (baseline). The **CNN-1D** architecture has been retained in the repository as a benchmark example of an effective deep learning approach, ready for scaling should the volume or complexity of the data increase.

## Part 3. Word2Vec
### 3.1. Analysis of Word2Vec training results
```bash
- Model statistics:
2026-11-20 02:40:38,222 - INFO -   Vocabulary size: 18719 words
2026-11-20 02:40:38,222 - INFO -   Vector size: 128
```
1. **Excellent noise filtering:**
Initially, the model identified 80,303 unique words. However, thanks to the `min_count=5` parameter, it discarded 61,584 infrequent words (typos, random names, noise) and retained **18,719 high-quality words**.
```bash
- Примеры семантической близости (топ-3):
2026-11-20 02:40:38,237 - INFO -   футбол - megogo (0.62), торпедомиасс (0.61), сетанта (0.60)
2026-11-20 02:40:38,237 - INFO -   хоккей - лигасильных (0.63), нашеподмосковье (0.60), хоккейный (0.58)
2026-11-20 02:40:38,239 - INFO -   теннис - привнести (0.57), теннисный (0.54), ролан (0.53)
2026-11-20 02:40:38,239 - INFO -   игрок  - футболист (0.52), капитан (0.52), форвард (0.51)
2026-11-20 02:40:38,239 - INFO -   матч   - полуфинальный (0.60), сыграть (0.59), поединок (0.57)
```
2. **Semantic Proximity:**
Let's look at the `most_similar` results. On its own — without any vocabularies or predefined rules — the model has grasped the meaning of these words:
- `игрок` - футболист (**0.52**), капитан (0.52), форвард (0.51)
- `матч` - полуфинальный (**0.60**), сыграть (0.59), поединок (0.57)
- `теннис` - Roland (**0.53**) (The model has learned "Roland Garros")
- `футбол` - торпедомиасс, сетанта (Sponsors and broadcasters frequently mentioned in the context of football on VK)

### 3.2. Exploratory Data Analysis (EDA) for Word2Vec, visualization with PCA, t-SNE and UMAP
The model successfully matched all 18,719 words with their **dominant categories**.
```bash
Word distribution by categories:
- autosport       2102
- boardgames      1992
- athletics       1913
- extreme         1883
- motosport       1752
- winter_sport    1647
- martial_arts    1603
- hockey          1335
- tennis          1076
- volleyball       990
- basketball       927
- football         886
- esport           613
```
But let's compare the **distribution of Texts and Unique words in Word2Vec** by categoties.
1. **Why TF-IDF won**: In 6 out of 13 categories (`boardgames`, `athletics`, `extreme`, `autosport`, `winter_sport`, `motosport`), the vocabulary is so specific that a frequency-based approach works perfect.
2. **Why deep learning models haven't yielded significant gains**: In categories with "vague" terminology (`football`, `tennis`, `basketball`), even complex models fail to identify clear patterns - simply because, objectively, there are very few such patterns to be found.
3. **Why `esports` is the most challenging category**: A `uniqueness coefficient` of **0.28** indicates that, in terms of vocabulary, texts about esports are nearly indistinguishable from texts about other types of games. **This is a fundamental issue with the data, not the models.**

![Distribution: Texts vs Unique words Word2Vec](plots/w2v_vs_tfidf_distribution.png)

The color-coding in the second chart instantly reveals the "density" of the vocabulary: **the green bars** (`boardgames`, `athletics`) represent categories where TF-IDF performs perfect, while the **red** ones (`esports`, `football`) are areas where even complex models struggle.

#### Word2Vec visualization with PCA

![Word2Vec Embeddings: PCA Visualization](plots/w2v_pca_2d.png)
The plot shows **a single large cloud with no distinct clusters**. This is perfectly normal for PCA.
**Here’s what can actually be seen in the PCA:**
- **Top right** - yellow dots (`volleyball`)
- **Bottom right** - light green dots (`tennis`)
- **Left** - orange dots (`extreme`)
- **In the center** - a jumble of everything else

*A global structure exists, but it is not clearly defined.*

#### Word2Vec visualization with t-SNE

![Word2Vec Embeddings: t-SNE Visualization](plots/w2v_tsne_2d.png)
The graph shows **distinct, isolated clusters** in the corners and along the periphery:
- **Left edge** (x ≈ -45) dark yellow - Unique vocabulary, far removed from the rest (`basketball`)
- **Top** (y ≈ 25) light red - Dense cluster, well-isolated (`athletics`)
- **Bottom** (y ≈ -25) violet - A separate small island (`tennis`)

**Key observation:**
- The center of the plot is a "jumble" of generic terms (`игра`, `матч`, `команда`, `победа`, `турнир`). **These appear across all categories, which is why t-SNE cannot separate them.**
- The periphery consists of unique terms that belong to only one category. **These are what form the dense clusters.**

*This serves as direct **visual confirmation of the hypothesis** we derived from our analysis of **the uniqueness coefficient**.*

**But t-SNE has a critical flaw:** the distances between clusters are meaningless. The fact that `basketball` is far from `tennis` **does not mean that they are very different**. This is an artifact of the algorithm.

#### Word2Vec visualization with UMAP

![Word2Vec Embeddings: UMAP Visualization](plots/w2v_umap_2d.png)
**Key observation:** *Semantic proximity of categories*
**UMAP** revealed something that **t-SNE** could not - **the distances between clusters are meaningful**:
- `motosport` - `autosport` (at the top) - both relate to racing, tracks, and speed
- `athletics` - `volleyball` (bottom left) - track and field / team sports
- `hockey` - `martial_arts` (on the right) - high-intensity, contact sports
- `tennis` - `basketball` (on the right) - popular individual / team sports

**Graphic center:** *General terms*
At the center is a jumble of terms from the categories `extreme`, `football`, `winter_sport`, and `esport`. These are words that appear across many categories: `игра`, `матч`, `команда`, `победа`, `турнир`.

UMAP revealed that `Word2Vec` has learned **high-quality embeddings**:
- Unique category-specific terms are grouped into dense clusters
- Related categories (e.g., `motorsport`/`autosport`) are positioned close to one another
- General terms (e.g., `игра`, `матч`) are located in the center, between the categories

This means that if we feed these embeddings into a **Logistic Regression** model, the model will be able to easily separate the categories based on their distinct clusters.

### 3.3. Word2Vec Embeddings. Model training and comparison (Logistic Regression)
**Word2Vec embeddings extraction**
```bash
2026-11-26 02:35:45,033 - INFO - Embeddings extracted: (28619, 128)
2026-11-26 02:35:49,983 - INFO - Embeddings are saved in: a_data\ab_processed\w2v_embedded_train.csv
2026-11-26 02:35:49,983 - INFO - File size: 71.62 МБ
```

**Word2Vec + Logistic Regression**
```bash
2026-11-27 02:57:07,267 - INFO - Logistic Regression (W2V) - Accuracy: 0.7916 (79.16%)
```

**Word2Vec Classification Report**
```bash
2026-11-27 02:57:07,413 - INFO - Classification Report:
              precision    recall  f1-score   support

   athletics       0.86      0.86      0.86       415
   autosport       0.83      0.83      0.83       482
  basketball       0.89      0.79      0.83       392
  boardgames       0.85      0.89      0.87       404
      esport       0.65      0.75      0.70       434
     extreme       0.53      0.62      0.57       441
    football       0.80      0.74      0.77       446
      hockey       0.84      0.82      0.83       464
martial_arts       0.77      0.69      0.73       462
   motosport       0.80      0.79      0.79       435
      tennis       0.96      0.94      0.95       469
  volleyball       0.81      0.75      0.78       443
winter_sport       0.78      0.82      0.80       437

    accuracy                           0.79      5724
   macro avg       0.80      0.79      0.79      5724
weighted avg       0.80      0.79      0.79      5724
```

**Final accuracy (Word2Vec Embeddings + LR)**: 79.16% - 3rd place among 9 tested pipelines, trained in just 5 seconds.

**Three powerful takeaways** from this result:
1. **Domain-specific embeddings > General-purpose embeddings**
`Word2Vec` (79.16%) **outperformed** `E5` (75.72%) by **3.44%**, even though E5 is trained on millions of texts across 100+ languages. Why? Because **Word2Vec was trained exclusively on sports-related posts from VK**, allowing it to grasp specific slang that gets "diluted" in E5.
2. **Simple LR with frozen embeddings > Complex neural networks**
`Word2Vec + LR` (79.16%) **outperformed** `FCN` (77.62%) and `CNN` (78.95%), which trained embeddings from scratch.
3. **Training speed - much faster than BiLSTM**
`Word2Vec + LR` took **5 seconds** to train, compared to **90 minutes** for `BiLSTM`, while sacrificing only 0.56% in accuracy. This is an ideal trade-off for a production environment.

#### Inference analysis
```bash
| Test      | Prediction | Confidence | Comment                          |
|-----------|------------|------------|----------------------------------|
| Football  | football   | 83.23%     | Best result among all models!    |
| Tennis    | tennis     | 99.81%     | Near-perfect classification      |
| Café (OOD)| extreme    | 42.62%     | Below 50% threshold - safe       |
| Garbage   | Rejected   | 0.00%      | Preprocessing filter worked      |
```

#### Selection of the model after Word2Vec
Let’s compare this with previous experiments:
```bash
| Model               | Vectorizer            | Size   | Accuracy (Val) | Training time | OOD Conf. |
| Logistic Regression | TF-IDF (N-grams)      | 10 000 | 81.29%         | ~3 sec        | 16.2%     |
| BiLSTM + Attention  | Word Embeddings       | 256×2  | 79.72%         | ~90 min       | 57.2%     |
| Logistic Regression | Word2Vec              | 128    | 79.16%         | ~5 sec        | 42.6%     |
| CNN-1D              | Word Embeddings       | 100    | 78.95%         | ~26 min       | 20.7%     |
| FCN (PyTorch)       | Word Embeddings       | 100    | 77.62%         | ~30 sec       | 40.9%     |
| Logistic Regression | E5 Embeddings         | 384    | 75.72%         | ~2 sec        | 14.7%     |
| CatBoost            | E5 Embeddings         | 384    | 72.01%         | ~3.5 min      | 13.3%     |
| CatBoost            | TF-IDF + TruncatedSVD | 150    | 69.41%         | ~1.5 min      | -         |
```

#### Key Findings and Model Selection for Production
1. **Word2Vec + LR - the best balance of Accuracy and Training time**
- **79.16% Accuracy** with just **5 seconds of Training time**
- Outperformed **E5 + LR** by 3.44% (79.16% vs 75.72%) - domain-specific embeddings are superior to general-purpose ones
- Outperformed **FCN** (77.62%) and nearly matched ***CNN** (78.95%), both of which trained their embeddings from scratch
2. **Word2Vec + LR avoided the "football trap"**
- **BiLSTM** made a mistake on a text about `football` (predicting `hockey` with 75.43% Confidence)
- **Word2Vec + LR** classified it correctly with **83.23% Confidence** - the best result among all the models
- This proves that **simple linear models, when paired with high-quality embeddings**, can be more reliable than complex neural networks
3. **OOD detection: a trade-off**
- Word2Vec + LR achieved 42.62% on OOD text - worse than **TF-IDF** (16.2%) and **E5** (14.7%),
but better than **BiLSTM** (57.2%) and **FCN** (40.9%).

**Conclusion**: For production environments with a strict cutoff threshold (< 30%), it is better to use **TF-IDF or E5**. For a threshold of < 50%, **Word2Vec + LR** is a suitable choice.

### 3.4. Word2Vec Embeddings. Model training and comparison (LSTM (frozen embeddings))

```bash
2026-12-01 02:09:43,286 - INFO -    Training
 - Device: CPU
 - Epoch 1: New record! Val Loss: 0.7350, Val Acc: 0.7752
 - Epoch 2: New record! Val Loss: 0.6808, Val Acc: 0.7921
 - Epoch 3: New record! Val Loss: 0.6348, Val Acc: 0.8028
 - Epoch 4: New record! Val Loss: 0.6156, Val Acc: 0.8071
 - Epoch 5: New record! Val Loss: 0.6048, Val Acc: 0.8155
 - Epoch 6: No improvement (1/3)
 - Epoch 7: New record! Val Loss: 0.5860, Val Acc: 0.8167
 - Epoch 8: New record! Val Loss: 0.5845, Val Acc: 0.8138
 - Epoch 9: New record! Val Loss: 0.5829, Val Acc: 0.8178
 - Epoch 10: New record! Val Loss: 0.5728, Val Acc: 0.8188
 - Epoch 11: No improvement (1/3)
 - Epoch 12: No improvement (2/3)
 - Epoch 13: New record! Val Loss: 0.5637, Val Acc: 0.8258
 - Epoch 14: New record! Val Loss: 0.5572, Val Acc: 0.8253
 - Epoch 15: No improvement (1/3)
 - Epoch 16: No improvement (2/3)
 - Epoch 17: No improvement (3/3)
 - Early Stopping triggered at epoch 17.
 - The best weights were from the epoch 14 with Val Loss: 0.5572
```

![Статистика обучения](plots/w2v_lstm_training_history.png)

**Final accuracy (Word2Vec Embeddings + LSTM (frozen embeddings))**: 82.74%

#### Inference analysis
```bash
| Test      | Prediction | Confidence | Comment                                                       |
|-----------|------------|------------|---------------------------------------------------------------|
| Football  | football   | 96.23%     | Displayed record-breaking confidence                          |
| Tennis    | tennis     | 99.36%     | Near-perfect classification                                   |
| Café (OOD)| autosport  | 18.21%     | The model understands that the text does not relate to sports |
| Garbage   | Rejected   | 0.00%      | Preprocessing filter worked                                   |
```

#### Selection of the model after Word2Vec
Let’s compare this with previous experiments:
```bash
| Model               | Vectorizer            | Size   | Accuracy (Val) | Training time | OOD Conf. |
| Word2Vec + BiLSTM   | Word2Vec (frozen)     | 128    | 82.74%         | ~73 min       | 18.2%     |
| Logistic Regression | TF-IDF (N-grams)      | 10 000 | 81.29%         | ~3 sec        | 16.2%     |
| BiLSTM + Attention  | Word Embeddings       | 256×2  | 79.72%         | ~90 min       | 57.2%     |
| Logistic Regression | Word2Vec              | 128    | 79.16%         | ~5 sec        | 42.6%     |
| CNN-1D              | Word Embeddings       | 100    | 78.95%         | ~26 min       | 20.7%     |
| FCN (PyTorch)       | Word Embeddings       | 100    | 77.62%         | ~30 sec       | 40.9%     |
| Logistic Regression | E5 Embeddings         | 384    | 75.72%         | ~2 sec        | 14.7%     |
| CatBoost            | E5 Embeddings         | 384    | 72.01%         | ~3.5 min      | 13.3%     |
| CatBoost            | TF-IDF + TruncatedSVD | 150    | 69.41%         | ~1.5 min      | -         |
```
**Recommendations**
- *Maximum Accuracy* - Word2Vec + BiLSTM (82.74%)
- *Fast baseline* - TF-IDF + LR (81.29%, 3 сек)
- *A balance between speed and quality* - Word2Vec + LR (79.16%, 5 сек)
- *OOD detection* - E5 + CatBoost (13.3%) or TF-IDF + LR (16.2%)

#### Key Findings and Model Selection for Production
1. **Frozen domain-specific embeddings > Trainable embeddings**
`Word2Vec + LSTM` (82.74%) **outperformed** `BiLSTM` with trainable embeddings (79.72%) by +3.02%. This demonstrates that embeddings pre-trained on domain-specific data are more robust and less prone to overfit
2. **Word2Vec + LSTM - the new leader**
The model **outperformed** even `TF-IDF + LR` (81.29%), which had been considered an unbeatable baseline. This demonstrates that combining domain-specific embeddings with a powerful architecture can yield better results than simple frequency-based methods.
3. **Training Efficiency**
Although the model took 73 minutes to train (compared to 90 minutes for the BiLSTM), it yielded a 3% better result. Freezing 35% of the parameters accelerated the training process and reduced the risk of overfitting.

## Part 4. BERT
## 4.1. BERT as feature extractor (rubert-tiny2).

### Experiment: rubert-tiny2 as a feature extractor
```bash
2026-12-05 20:41:37,817 - INFO -  Embeddings extracted: (28619, 312)
2026-12-05 20:41:45,736 - INFO -  BERT Embeddings are saved in: a_data\ab_processed\bert_embedded_train.csv
2026-12-05 20:41:45,736 - INFO - File size: 96.17 МБ
2026-12-05 20:41:45,736 - INFO - Statistics:
2026-12-05 20:41:45,736 - INFO -   Number of texts: 28619
2026-12-05 20:41:45,736 - INFO -   Embedding dimension: 312
2026-12-05 20:41:45,736 - INFO -   Columns: oid, category, bert_0...bert_311
```
**Analysis of the Embeddings extraction result**
1. File size:
- 96.17 MB for 28,619 rows and 312 features - this is highly compact and efficient.
2. Structure of `bert_embedded_train.csv`:
- It contains an `oid`, a `category`, and 312 columns (`bert_0` ... `bert_311`).
Each of these 312 columns is not merely a random number, but a coordinate representing meaning within a multidimensional space. Texts with similar meanings now have coordinates that are close to one another across all 312 of these axes.

### Training models on BERT embeddings (rubert-tiny2): Logistic Regression vs CatBoost

**Hypothesis 1:** The small, distilled model `rubert-tiny2` (11.8M parameters) will perform comparably to E5-small (118M parameters), given its specialization in the Russian language.

**Logistic Regression**
```bash
2026-12-06 01:48:22,497 - INFO -  - Logistic Regression (BERT) - Accuracy: 0.6060 (60.60%)
2026-12-06 01:48:22,651 - INFO - Classification Report:
              precision    recall  f1-score   support

   athletics       0.67      0.68      0.67       415
   autosport       0.64      0.58      0.61       482
  basketball       0.57      0.58      0.57       392
  boardgames       0.74      0.76      0.75       404
      esport       0.55      0.63      0.59       434
     extreme       0.42      0.49      0.45       441
    football       0.53      0.45      0.49       446
      hockey       0.63      0.57      0.60       464
martial_arts       0.59      0.55      0.57       462
   motosport       0.66      0.67      0.66       435
      tennis       0.75      0.78      0.76       469
  volleyball       0.54      0.52      0.53       443
winter_sport       0.61      0.65      0.63       437

    accuracy                           0.61      5724
   macro avg       0.61      0.61      0.61      5724
weighted avg       0.61      0.61      0.61      5724
```
**CatBoost**
```bash
2026-12-06 01:51:19,851 - INFO -  - CatBoost (BERT) - Accuracy: 0.5879 (58.79%)
2026-12-06 01:51:19,996 - INFO - Classification Report:
              precision    recall  f1-score   support

   athletics       0.71      0.69      0.70       415
   autosport       0.63      0.52      0.57       482
  basketball       0.54      0.53      0.53       392
  boardgames       0.69      0.75      0.72       404
      esport       0.49      0.65      0.56       434
     extreme       0.43      0.53      0.48       441
    football       0.49      0.43      0.46       446
      hockey       0.59      0.53      0.56       464
martial_arts       0.55      0.50      0.52       462
   motosport       0.71      0.69      0.70       435
      tennis       0.72      0.72      0.72       469
  volleyball       0.57      0.50      0.53       443
winter_sport       0.57      0.63      0.60       437

    accuracy                           0.59      5724
   macro avg       0.59      0.59      0.59      5724
weighted avg       0.59      0.59      0.59      5724
```

**Result:** `rubert-tiny2` achieved 60.60% accuracy on LR - 15% lower than `E5` (75.72%) and only 58.79% on CatBoost - 17% lower than `E5`.
```bash
2026-12-06 01:51:20,007 - INFO - Logistic Regression + BERT Accuracy: 0.6060 (60.60%)
2026-12-06 01:51:20,007 - INFO - CatBoost + BERT Accuracy:            0.5879 (58.79%)
```

Let’s compare this with previous experiments:
```bash
| Model               | Vectorizer            | Size   | Accuracy (Val) | Training time | OOD Conf. |
| Word2Vec + BiLSTM   | Word2Vec (frozen)     | 128    | 82.74%         | ~73 min       | 18.2%     |
| Logistic Regression | TF-IDF (N-grams)      | 10 000 | 81.29%         | ~3 sec        | 16.2%     |
| BiLSTM + Attention  | Word Embeddings       | 256×2  | 79.72%         | ~90 min       | 57.2%     |
| Logistic Regression | Word2Vec              | 128    | 79.16%         | ~5 sec        | 42.6%     |
| CNN-1D              | Word Embeddings       | 100    | 78.95%         | ~26 min       | 20.7%     |
| FCN (PyTorch)       | Word Embeddings       | 100    | 77.62%         | ~30 sec       | 40.9%     |
| Logistic Regression | E5 Embeddings         | 384    | 75.72%         | ~2 sec        | 14.7%     |
| CatBoost            | E5 Embeddings         | 384    | 72.01%         | ~3.5 min      | 13.3%     |
| CatBoost            | TF-IDF + TruncatedSVD | 150    | 69.41%         | ~1.5 min      | -         |
| Logistic Regression | BERT (rubert-tiny2)   | 312    | 60.60%         | ~2 sec        | -         |
| CatBoost            | BERT (rubert-tiny2)   | 312    | 58.79%         | ~4 min        | -         |

```

**Conclusion:** Distilled models (like `rubert-tiny2`) are not suitable for use as feature extractors. They are optimized for fine-tuning on specific tasks rather than for generating universal embeddings. Feature extraction requires models specifically trained for that purpose (such as `E5`) or large, general-purpose models (like `bert-base-multilingual`).

## 4.2. BERT as feature extractor (bert-base-multilingual-cased)

### Experiment: The Effect of Normalization on "Raw" BERT (bert-base-multilingual-cased) as a feature extractor
```bash
2026-12-05 20:41:37,817 - INFO -  Embeddings extracted: (28619, 768)
2026-12-05 20:41:45,736 - INFO -  BERT Embeddings are saved in: a_data\ab_processed\bert_embedded_train.csv
2026-12-05 20:41:45,736 - INFO - File size: 264.65 МБ
2026-12-05 20:41:45,736 - INFO - Statistics:
2026-12-05 20:41:45,736 - INFO -   Number of texts: 28619
2026-12-05 20:41:45,736 - INFO -   Embedding dimension: 768
2026-12-05 20:41:45,736 - INFO -   Columns: oid, category, bert_0...bert_767
```

### Training models on BERT embeddings via Normalizing embeddings (bert-base-multilingual-cased): Logistic Regression vs CatBoost

**Hypothesis 2:** Normalizing embeddings improves results for all models.

**Logistic Regression**
```bash
2026-12-06 19:16:36,971 - INFO -  - Logistic Regression (BERT) - Accuracy: 0.5692 (56.92%)
2026-12-06 19:16:37,127 - INFO - Classification Report:
              precision    recall  f1-score   support

   athletics       0.57      0.66      0.61       415
   autosport       0.68      0.59      0.63       482
  basketball       0.58      0.56      0.57       392
  boardgames       0.61      0.73      0.66       404
      esport       0.44      0.54      0.49       434
     extreme       0.32      0.48      0.38       441
    football       0.62      0.50      0.55       446
      hockey       0.63      0.55      0.59       464
martial_arts       0.67      0.52      0.58       462
   motosport       0.62      0.50      0.55       435
      tennis       0.83      0.72      0.77       469
  volleyball       0.52      0.47      0.49       443
winter_sport       0.54      0.60      0.57       437

    accuracy                           0.57      5724
   macro avg       0.59      0.57      0.57      5724
weighted avg       0.59      0.57      0.57      5724
```
**CatBoost**
```bash
2026-12-06 19:24:09,291 - INFO -  - CatBoost (BERT) - Accuracy: 0.5604 (56.04%)
2026-12-06 19:24:09,449 - INFO - Classification Report:
              precision    recall  f1-score   support

   athletics       0.57      0.63      0.60       415
   autosport       0.58      0.55      0.57       482
  basketball       0.57      0.53      0.55       392
  boardgames       0.63      0.72      0.67       404
      esport       0.44      0.57      0.50       434
     extreme       0.35      0.48      0.41       441
    football       0.61      0.48      0.54       446
      hockey       0.60      0.55      0.57       464
martial_arts       0.62      0.50      0.55       462
   motosport       0.60      0.51      0.55       435
      tennis       0.81      0.74      0.77       469
  volleyball       0.54      0.47      0.50       443
winter_sport       0.51      0.56      0.53       437

    accuracy                           0.56      5724
   macro avg       0.57      0.56      0.56      5724
weighted avg       0.57      0.56      0.56      5724
```

**Result:** `bert-base-multilingual` achieved 56.92% accuracy on LR - 18% lower than `E5` (75.72%) and only 56.04% on CatBoost - 19% lower than `E5`.
```bash
2026-12-06 19:24:09,497 - INFO - Logistic Regression + BERT Accuracy: 0.5692 (56.92%)
2026-12-06 19:24:09,497 - INFO - CatBoost + BERT Accuracy:            0.5604 (56.04%)
```

**Results:**
- `rubert-tiny2` [CLS] without normalization: 65.92%
- `rubert-tiny2` [CLS] with normalization: 63.59% (-2.3%)
- `bert-base-multilingual` [CLS] with normalization: 56.92% (-9% compared to `rubert-tiny2`)

**Conclusion:** Normalization is detrimental to "raw" BERT embeddings because it destroys information regarding the "strength" of features - information that `Logistic regression` (LR) relies on for classification. Normalization is only beneficial for models specifically fine-tuned for embedding extraction (such as `E5` or `SentenceTransformer`), where contrastive learning optimizes the model specifically for normalized vectors.

### Training models on BERT embeddings without Normalizing embeddings (bert-base-multilingual-cased): Logistic Regression vs CatBoost

**Hypothesis 3:** Without normalization, `bert-base-multilingual` will yield a result close to that of `E5` (75.72%) - perhaps slightly lower, given that `E5` has been specifically fine-tuned for feature extraction.

**Result:** without normalization `bert-base-multilingual` achieved 63.59% accuracy on LR - 13% lower than `E5` (75.72%) and only 56.18% on CatBoost - 19% lower than `E5`.
```bash
2026-12-06 22:16:35,991 - INFO - Logistic Regression + BERT Accuracy: 0.6359 (63.59%)
2026-12-06 22:16:35,991 - INFO - CatBoost + BERT Accuracy:            0.5618 (56.18%)
```

**Results for bert-base-multilingual-cased:**
- [CLS] with normalization: 56.92%
- [CLS] without normalization: 63.59%

**Conclusion:** Model size does not guarantee the quality of embeddings. `E5` has been specifically fine-tuned via contrastive learning for embedding extraction, which yields a 12% improvement in accuracy compared to "raw" BERT - even when the BERT model is 1.5 times larger.

### Experiment: "Raw" BERT for feature extraction

**Hypothesis:** A large, general-purpose model (`bert-base-multilingual`, 178M parameters) will yield results that are either better than or comparable to those of a specialized model (`E5-small`, 118M parameters).

**Results:**
- `E5-small` (specialized): 75.72% accuracy, 14.7% OOD confidence
- `bert-base-multilingual` (general-purpose): 63.59% accuracy, 29.8% OOD confidence

**Conclusion:**
1. **Model size does not guarantee the quality of embeddings.** E5 has been specifically fine-tuned via contrastive learning for embedding extraction, which yields a 12% improvement in accuracy compared to "raw" BERT.

2. **"Raw" BERT is unsuitable for feature extraction.** Even with appropriate pooling (e.g., using the [CLS] token) and without normalization, the model fails to produce high-quality, universal embeddings for classification tasks.

3. **Out-of-distribution (OOD) detection performs well.** Despite low accuracy, the model "honestly" reflects its low confidence when presented with irrelevant texts (e.g., 29.8% confidence for the "café" category).

**Practical Recommendation:** For feature extraction, use specialized models (such as `E5` or `SentenceTransformer`) rather than "raw" transformers like `BERT`.

## 4.3. BERT Fine-tuning: Architecture and Proof of Concept (bert-base-multilingual-cased)

Unlike using BERT as a `frozen feature extractor`, the proper approach to transformers is `fine-tuning` them for a specific classification task.

```bash
2026-12-15 00:20:27,998 - INFO - Hyperparameters:
2026-12-15 00:20:27,998 - INFO -    Optimizer: AdamW
2026-12-15 00:20:27,998 - INFO -    Learning Rate: 2e-05
2026-12-15 00:20:27,998 - INFO -    Batch Size: 32
2026-12-15 00:20:27,998 - INFO - Training
2026-12-15 02:51:01,800 - INFO - Epoch 1: Train Loss: 1.2554, Train Acc: 0.6234 | Val Loss: 0.8102, Val Acc: 0.7600
```
**76.00% validation accuracy after just ONE epoch**

```bash
| Model               | Vectorizer            | Size   | Accuracy (Val) | Training time | OOD Conf. |
| Word2Vec + BiLSTM   | Word2Vec (frozen)     | 128    | 82.74%         | ~73 min       | 18.2%     |
| Logistic Regression | TF-IDF (N-grams)      | 10 000 | 81.29%         | ~3 sec        | 16.2%     |
| BiLSTM + Attention  | Word Embeddings       | 256×2  | 79.72%         | ~90 min       | 57.2%     |
| Logistic Regression | Word2Vec              | 128    | 79.16%         | ~5 sec        | 42.6%     |
| CNN-1D              | Word Embeddings       | 100    | 78.95%         | ~26 min       | 20.7%     |
| FCN (PyTorch)       | Word Embeddings       | 100    | 77.62%         | ~30 sec       | 40.9%     |
| BERT Fine-tuning PoC| BERT                  | 768    | 76.00%         | ~2.5 h/epoch  | N/A       |
| Logistic Regression | E5 Embeddings         | 384    | 75.72%         | ~2 sec        | 14.7%     |
| CatBoost            | E5 Embeddings         | 384    | 72.01%         | ~3.5 min      | 13.3%     |
| CatBoost            | TF-IDF + TruncatedSVD | 150    | 69.41%         | ~1.5 min      | -         |
| Logistic Regression | BERT (rubert-tiny2)   | 312    | 60.60%         | ~2 sec        | -         |
| CatBoost            | BERT (rubert-tiny2)   | 312    | 58.79%         | ~4 min        | -         |
```

### Architectural Decisions (Production-Ready):
For this implementation, a `BertClassifier` module was created based on `AutoModelForSequenceClassification`, which:
1. **Initializes a new classification head** on top of the pre-trained BERT model for 13 classes.
2. Employs the appropriate optimizer, **AdamW**, with `weight_decay=0.01` and a low learning rate (`2e-5`) to prevent "catastrophic forgetting" of the pre-trained weights.
3. Applies **gradient clipping** (`clip_grad_norm_` with `max_norm=1.0`) to prevent exploding gradients - a standard practice when training transformer models.
4. Uses **lightweight preprocessing** (`light_preprocess_for_bert`) that preserves morphology and function words, both of which are critical for BERT’s self-attention mechanism.

### Proof of Concept Results (1 epoch):
Training was initiated to validate the architecture. After just the **first epoch**, the model demonstrated:
- **Validation Accuracy: 76.00%** (outperforming "raw" BERT feature extraction by 12.4% and performing on par with the specialized E5 model).
- **Validation Loss: 0.8102** (the model is converging reliably).

*Forecast:* With GPU acceleration and the completion of training (utilizing Early Stopping), performance is expected to exceed the **80–83%** threshold, surpassing the current best-performing model (Word2Vec + BiLSTM: 82.74%).

### Infrastructure Note:
Training a model with 178M parameters on a CPU is inefficient (taking approximately 2.5 hours per epoch). The `ev_train_bert_finetune.py` script is fully prepared for execution in cloud environments that support GPUs (such as Google Colab, Kaggle, or AWS); it simply requires adjusting the `device` parameter or utilizing the `accelerate` library from Hugging Face.

**Script Code:** [`e_scripts/ev_train_bert_finetune.py`](e_scripts/ev_train_bert_finetune.py)

## Tech
- 'Python 3.10+'
- 'scikit-learn', 'CatBoost'
- 'NLTK', 'spaCy'
- 'pandas', 'numpy'
- 'sentence_transformers'
- 'torch', 'torchtext'
- 'umap-learn'


[⬆️ Наверх](#содержание)

