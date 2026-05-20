# WSDM Cup — Gemma9b inference (Kaggle)

Решение соревнования [WSDM Cup — Multilingual Chatbot Arena](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena).

## Что в репозитории

| Файл | Описание |
|------|----------|
| `dl20263.ipynb` | Основной ноутбук для Kaggle (inference) |
| `dl20263_EXPLAINED.md` | Подробное объяснение решения |
| `wsdm-7th-place-solution.ipynb` | Референсное публичное решение |

## Данные и модель (не в git)

Данные соревнования и веса модели **не включены** в репозиторий.

1. **Данные** — скачайте с Kaggle (нужен аккаунт и принятие правил соревнования):

   ```bash
   kaggle competitions download -c wsdm-cup-multilingual-chatbot-arena -p wsdm_data
   unzip wsdm_data/*.zip -d wsdm_data
   ```

   Или через веб: Competition → Data → Download.

2. **Модель** — на Kaggle подключается как Dataset Input (`wsdm-gemma9b-merged-16bit`). Локально — с [Kaggle Models](https://www.kaggle.com/models) того же автора, если нужен локальный прогон.

## Запуск

- **Kaggle Notebook**: загрузите `dl20263.ipynb`, добавьте Competition + Model в Inputs — пути в ноутбуке уже под `/kaggle/input/...`.
- **Локально**: положите `test.parquet` / `train.parquet` в `wsdm_data/`, поправьте `MODEL_PATH` и `DATA_DIR` в ноутбуке.
