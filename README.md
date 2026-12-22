# Глубинное обучение 1. Проект D4: iTransformer

![HSE](https://img.shields.io/badge/University-HSE-blue)
![Course](https://img.shields.io/badge/Course-Deep%20Learning%201-8a2be2)
![Topic](https://img.shields.io/badge/Topic-D4%20iTransformer-orange)
![Stage](https://img.shields.io/badge/Stage-Final%20report-green)

## Участники проекта

| ФИО | Группа | Email | Telegram |
| :--- | :--- | :--- | :--- |
| Агафошин Иван Андреевич | БКНАД241 | [iaagafoshin@edu.hse.ru](mailto:iaagafoshin@edu.hse.ru) | [@iagafoshin](https://t.me/iagafoshin) |

---

## Краткое описание идеи

Статья: **Liu et al., *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting*, ICLR 2024** ([arXiv](https://arxiv.org/abs/2310.06625), [код](https://github.com/thuml/iTransformer))

В обычном трансформере для временных рядов один токен - это все показания в один момент времени. В iTransformer - история одной переменной за входное окно. Attention ищет связи между переменными.

## Что проверяем

- воспроизводятся ли MSE и MAE из Table 10 на ETTh1, ETTm1 и Weather (вход 96, сиды 2023, 2024, 2025)
- как влияют на порядок моделей неполный тестовый батч (`drop_last`) и длина входа
- как меняется ошибка iTransformer без нормализации входа (`use_norm=0`)

У iTransformer в допуск 2% попали **10 из 12 значений MSE**. На Weather в статье первое место у iTransformer, а при повторе на всех трех сидах - у PatchTST.

## Репозиторий

[Отчет](report/report.pdf) · [План экспериментов](PREREG.md) · [Журнал решений](DECISIONS.md) · [Таблицы](results/tables.md) · [Логи](logs/) · [Графики обучения](results/plots/)

## Как повторить запуск

Сводные таблицы собираются из [414 готовых прогонов](results/runs/) без скачивания датасетов и обучения. Все команды запускаются из корня проекта.

```bash
python3 repro/collect_results.py
```

<details>
<summary>Как получить каждую таблицу отчета</summary>

Числа в отчет перенесены вручную из [`tables.md`](results/tables.md), [`summary.csv`](results/summary.csv) и [`all_runs.csv`](results/all_runs.csv). По ним же посчитаны места моделей, максимальные сдвиги MSE и проценты.

| В отчете | Раздел в `tables.md` | Шаги на CPU | Шаги на MPS |
| :--- | :--- | :--- | :--- |
| Таблица 1 | 1. iTransformer, вход 96 | `E1` | `E5 E8` |
| Таблица 2, рис. 1, приложение А | 1. Все пять моделей | `E1 E4 E4r` | `E5 E5b E7 E7b E8` |
| Таблица 3, приложение Б | 2. `drop_last` при батче 32 | Как в табл. 2 | Как в табл. 2 |
| Таблица 4, рис. 2 | 3. Вход 96, 336 и 720 | `E1 E4 E4r` | `E5 E5b E5c E6 E9 E10` и отдельно `E11` с фильтром |
| Таблица 5 | 4. Нормализация, MAE в `summary.csv` | `E1 E3` | `E5 E5c` |
| Таблица 6 | Таблицы 1-5 и [ставки С1-С6](PREREG.md) | - | - |
| Пункты 4.1, 4.5 и приложение В | 3-5. Проверки CPU и MPS в дополнение к таблицам 2, 4 и 5 | `EC EC2` | `EM EM2` |
| Пункт 3.1 | 5b. Реализация iTransformer из TSLib | `E1 E12` | - |
| Приложения Г и Д | Аргументы `argv` в JSON и время из раздела 6 | Все шаги | Все шаги |

Для повторного обучения сначала подготовьте окружения и данные по инструкции ниже. Затем передайте шаги из таблицы в `run_queue.sh`. Пример для таблицы 5

```bash
JOBS=4 bash repro/run_queue.sh E1 E3
DEVICE=mps JOBS=2 bash repro/run_queue.sh E5 E5c
python3 repro/collect_results.py
```

При батче 32 проверка `drop_last` идет автоматически. [Тест с батчем 128](results/droplast_bs128.csv) из п. 4.2 запускается отдельно командой `.venv/bin/python repro/droplast_bs128.py` по чекпоинтам PatchTST из `E4 E8 E5b`.

</details>

<details>
<summary>Окружение и графики</summary>

Для графиков и запуска iTransformer на CPU нужен Python 3.11 с зависимостями из репозитория авторов.

```bash
uv venv -p 3.11 .venv
uv pip install -p .venv/bin/python -r iTransformer/requirements.txt
.venv/bin/python repro/plot_curves.py    # графики обучения в results/plots/
.venv/bin/python report/make_figures.py  # оба рисунка в report/
```

</details>

<details>
<summary>Данные и повторное обучение на Mac с Apple Silicon</summary>

[`iTransformer`](iTransformer/) и [`TSLib`](TSLib/) читают данные из `iTransformer/dataset/`.

```bash
mkdir -p iTransformer/dataset/ETT-small iTransformer/dataset/weather
for f in ETTh1 ETTm1; do
  curl -L -o iTransformer/dataset/ETT-small/$f.csv \
    https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/$f.csv
done
curl -L -o iTransformer/dataset/weather/weather.csv \
  https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/weather/weather.csv
shasum -a 256 iTransformer/dataset/weather/weather.csv
# 34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63
```

Кроме `.venv` из предыдущего пункта нужны еще два окружения.

```bash
# TSLib на CPU, torch 2.0.0
uv venv -p 3.11 .venv-tslib
uv pip install -p .venv-tslib/bin/python -r repro/requirements-tslib.txt

# Обе реализации на MPS, torch 2.16.0
uv venv -p 3.11 .venv-mps
uv pip install -p .venv-mps/bin/python -r repro/requirements-mps.txt
```

Очередь пропускает готовые JSON. Для запуска с нуля перенесите их в другую папку. Лучше сделать это в отдельной копии проекта, так как обучение перезапишет логи и чекпоинты.

```bash
mv results/runs results/runs_published && mkdir results/runs
```

Первые две команды можно запустить параллельно, третью - после второй. На шаге E11 (PatchTST на Weather, вход 720) из-за нехватки памяти завершены 2 прогона из 12. Фильтр `REPRO_ONLY` оставляет только эти два.

```bash
caffeinate -i env JOBS=4 bash repro/run_queue.sh
caffeinate -i env DEVICE=mps JOBS=2 bash repro/run_queue.sh EM E5 E6 E7 E5b EM2 E8 E5c E9 E7b E10
caffeinate -i env DEVICE=mps JOBS=1 REPRO_ONLY='__pl(96|192)__norm1__seed2023$' bash repro/run_queue.sh E11
```

После обучения заново запустите `python3 repro/collect_results.py`.

</details>

## Оценка времени на T4

Для 324 основных прогонов до досчета 21.12 на одной T4 понадобится примерно **30-120 часов**. На MPS оценка для них - около 59 часов. Диапазон для T4 предполагает, что она может быть вдвое быстрее или медленнее MPS.

На T4 замеров нет. Эксперименты шли на MacBook M3 Max (CPU и MPS). Для запуска на T4 нужно добавить поддержку CUDA в `repro/runner.py`.
