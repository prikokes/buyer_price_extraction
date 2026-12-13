# Файлы для сдачи

## Проверяющей системе

Загрузить только `answer.csv`. Это финальные доменные предсказания: 3349 строк, скрытая macro-F1 **0.90115**. Копия исходно проверенного файла — `outputs/submissions/domain_experts.csv`.

## Код и описание решения

- `README.md`, `SUBMISSION.md`, `requirements.txt`.
- `train.py`, `inference.py` — две общие точки входа.
- `src/` целиком, включая Hydra-конфигурации; без `__pycache__` и `.pyc`.
- `tests/`, `docs/` — проверки и анализ экспериментов.
- `outputs/environment.json`, `data/clean/audit.json`.
- `outputs/submissions/domain_experts_check.json`, `outputs/submissions/domain_experts_closed_score.json`.

## Артефакты для запуска инференса

Сохранить относительные пути:

- `outputs/domain_router_qwen_reserve/`: `router.json`, `selection.json`, `config.yaml`, `data_audit.json`, `validation.csv`.
- `outputs/domains/Goods/`, `outputs/domains/Realty/`, `outputs/domains/Transport/`: в каждом `best.pt`, `tokenizer/`, `selection.json`, `data_audit.json`, `history.json`, `validation.csv`.
- `outputs/reserve/qwen3_2000/`: `adapter/`, `tokenizer/`, `config.yaml`, `selection.json`, `data_audit.json`, `history.json`, `validation.csv`.

Точный список существующих файлов для пакета кода и весов сохранён в `submission_files.txt`. Базовые веса загружаются из Hugging Face по закреплённым ревизиям; они не входят в этот список. Для полностью автономного запуска потребуется заранее заполненный кэш базовых моделей. CSV проверки можно сдавать отдельно от большого пакета весов.

Команды из корня проекта:

```powershell
python -m pip install -r requirements.txt
python inference.py
python inference.py mode=validate input_path=data/test.csv output_path=answer.csv
```

Исходный `test.csv` должен находиться в `data/`; другой путь задаётся через `input_path=...`. Для повторного обучения нужны также исходные `train.csv` и `val.csv` из предоставленных данных.

## Не включать в пакет

Рабочие `.cache/`, `.deps/`, `__pycache__/`, `logs/`, исходный архив данных, остальные исследовательские веса, `outputs/refactor_backup/` и `outputs/research_source/`. Исходные данные передавать отдельно только при необходимости; не включать весь `outputs/` автоматически.
