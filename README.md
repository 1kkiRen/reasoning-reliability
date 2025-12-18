## Установка зависимостей

Пререквизиты:
- Python 3.12
- Виртуальное окружение `venv`/`conda` (лучше `conda`)

Настройка `conda` описана [здесь](https://www.anaconda.com/docs/getting-started/miniconda/install#linux-2)

```bash
pip install ./lm-polygraph
pip install -r requirements.txt
```

В файле `run_model.sh` нужно установить нужные параметры видеокарт для `vLLM` и нужное имя модели в переменной `MODEL_NAME` и `MODEL_PATH`:

```
CUDA_VISIBLE_DEVICES=1  #для запуска на видеокарте 1
```
или
```
CUDA_VISIBLE_DEVICES=2,3    #для запуска на видеокартах 2 и 3
```

Затем запустить модель:
```bash
bash run_model.sh
```

## Если возникают ошибки `lm-polygraph` про отсутствие BlackBox.from_vllm

upgraded file model.py for lm-polygraph/src/lm_polygraph/utils/ to use LLM via vLLM api

INSTRUCTION:
1. git clone lm_polygraph repository
2. replace the original model.py file with the current one at lm-polygraph/src/lm_polygraph/utils/
3. in terminal cd to lm-polygraph directory and `run pip install -e .` to use local version of the lib

NB! lm_polygraph works with vllm==0.6.5

## Данные и метрики

Для оценки уверенности модели используется датасет [GSM8K](https://huggingface.co/datasets/openai/gsm8k) и метрика Expected Calibration Error (ECE).

## Запуск экспериментов

Простой способ:
- Запустить один из ноутбуков `./score_gsm8k.ipynb` или `./score_math.ipynb`

Более сложный:
- Есть скрипт для запуска эксперимента с логами, подсчетом метрик и тд. `./experiment_runner.py`, но сейчас он работает только для датасета `GSM8K`

Для его запуска вызываем из командной строки:

```bash
python run_experiment.py --config example_config.json
python run_experiment.py --model qwen-1.5b --dataset gsm8k --n-samples 100
```