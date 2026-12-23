# ДЗ 4. DPO и GRPO

Сергей Василёнок, М05-607в

Модель Qwen/Qwen3.5-0.8B. Обучение и оценку запускал на Tesla T4 в Colab. Файлы train.jsonl, dev.jsonl и test_inputs.jsonl из [репозитория курса](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw04_dpo_grpo/data) нужно положить в data/.

## Полный запуск

```bash
pip install -r requirements.txt
python check_local.py
python run_hw.py
python verify.py
```

run_hw.py запускает этапы ниже и собирает experiments.csv. Для генерации используется один промпт. Сначала даю модели 64 токена. Если число не извлеклось, продолжаю решение с новой строки с подсказкой «Final answer» и маркером ####. На продолжение даю до 12 токенов. Оба этапа жадные. В файл сохраняю весь текст, включая подсказку.

## Обучение по шагам

```bash
mkdir -p logs pairs adapters
python collect_pairs.py --n-tasks 24 --k 4
python train_dpo.py --beta 0.1 --output adapters/dpo --metrics logs/train_dpo.json
python train_grpo.py --n-tasks 24 --generations 96 --num-generations 4 --output adapters/grpo --metrics logs/train_grpo.json --log-out logs/grpo_history.json
python plot_reward.py
python train_dpo.py --beta 0.3 --output adapters/dpo_b3 --metrics logs/train_dpo_b3.json
```

## Оценка

```bash
python predict.py --adapter none --input data/dev.jsonl --output dev_answers_base.jsonl
python eval_dev.py --pred dev_answers_base.jsonl --metrics logs/dev_base.json
for name in dpo grpo dpo_b3; do
    python predict.py --adapter adapters/$name --input data/dev.jsonl --output dev_answers_$name.jsonl
    python eval_dev.py --pred dev_answers_$name.jsonl --base dev_answers_base.jsonl --metrics logs/dev_$name.json
done
python analyze_errors.py --pred dev_answers_grpo.jsonl --ref data/dev.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapters/dpo --input data/test_inputs.jsonl --output test_answers_dpo.jsonl
python predict.py --adapter adapters/grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
```

## Адаптеры

Адаптеры лежат в релизе репозитория.

- DPO: https://github.com/Sergu9ary/hw4-llm/releases/download/v1.0/dpo.zip
- GRPO: https://github.com/Sergu9ary/hw4-llm/releases/download/v1.0/grpo.zip

Скачать и распаковать в корень проекта. Внутри каждого архива уже есть путь `adapters` с нужной подпапкой.

```bash
curl -L -o dpo.zip https://github.com/Sergu9ary/hw4-llm/releases/download/v1.0/dpo.zip
curl -L -o grpo.zip https://github.com/Sergu9ary/hw4-llm/releases/download/v1.0/grpo.zip
unzip dpo.zip
unzip grpo.zip
```

## Помощь ИИ

ИИ использовался при настройке DPOTrainer и GRPOTrainer, при отладке кода и проверке расчёта награды.

