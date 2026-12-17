# TinyVLA: Flow Matching vs Beckmann Transport Models

Сравнение генеративных голов политики в двух упрощённых средах MuJoCo: PushT и плоская передача куба ALOHA. Четыре модели обучены с нуля на CPU. Один seed обучения, 30 общих тестовых стартов на задачу; устойчивое преимущество метода пока не установлено.

**Начните с результата, который хотите воспроизвести.** Все команды ниже выполняются из корня репозитория.

| Что получить | Что запустить | Где будет результат |
|---|---|---|
| Таблицу третьего слайда из сохранённых эпизодов | `python reproduce.py table` | `artifacts/reproduced/slide3.md`, `metrics.csv`, `metrics.json` |
| График «успешность — время» и кривые обучения из журналов | `python reproduce.py figures` | `artifacts/reproduced/quality_latency.png`, `training_curves.png` |
| Новые 30 эпизодов для готового FM-P2 с 6 шагами | `python reproduce.py evaluate --root artifacts/reference --variant fm-p2-k6` после `restore` | `artifacts/reference/evaluations/fm-p2-k6/` |
| Новое измерение времени того же checkpoint на вашем CPU | `python reproduce.py benchmark --root artifacts/reference --variant fm-p2-k6` после `restore` | `artifacts/reference/evaluations/fm-p2-k6/warmed_benchmark.json` |
| Обучение и оценку одного варианта с нуля | `python reproduce.py run --variant fm-p2-k6` | `artifacts/full/` |
| Полную таблицу и графики из нового обучения | `python reproduce.py run` | `artifacts/full/results/` |
| Короткую проверку всей цепочки | `python reproduce.py run --smoke --root artifacts/smoke` | `artifacts/smoke/`; это не итоговые научные результаты |

## 1. Пересобрать таблицу без установки ML-библиотек

Нужен только Python 3.10+:

```bash
python reproduce.py table
```

Команда заново считает успешность, интервалы Уилсона и среднее NFE по **360 сохранённым исходам эпизодов**. Время берётся из исходных прогретых benchmark-файлов. Это проверка сборки опубликованной таблицы, без новых запусков моделей.

Ожидаемая таблица:

| Модель | NFE PushT / ALOHA | PushT | ALOHA | CPU p50, мс |
|---|---:|---:|---:|---:|
| FM-P2, 1 шаг | 1 / 1 | 23.3% | 0.0% | 2.13 |
| FM-P2, 6 шагов | 6 / 6 | 23.3% | 23.3% | 2.36 |
| BTM Autonomous Flow | 169 / 151 | 53.3% | 26.7% | 29.28 |
| FM-linear, 1 шаг | 1 / 1 | 6.7% | 16.7% | 1.76 |
| FM-linear, 6 шагов | 6 / 6 | 10.0% | 30.0% | 2.60 |
| BTM Flow Map | 1 / 1 | 26.7% | 10.0% | 1.55 |

BTM-поток имеет более высокий точечный успех на PushT ценой вычислений. Одношаговая карта быстрее, но не сохраняет качество на обеих задачах. Интервалы отражают только вариацию эпизодов; повторных обучений с другими seed нет.

## 2. Установить среду для графиков, весов и обучения

Целевая среда симуляции — **Linux x86_64, Python 3.10, CPU**. Нужна OSMesa (для Ubuntu/Debian: `sudo apt-get install libosmesa6`). Полный запуск в этой инструкции не предполагает GPU.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Для одних графиков достаточно `numpy` и `matplotlib`; MuJoCo и PyTorch команда `figures` не использует:

```bash
python reproduce.py figures
```

Исходные версии: [runtime_packages.json](results/runtime_packages.json). Сервер использовал `torch 2.13.0+cu129`, но вычисления выполнялись на CPU. Полная чистая установка по requirements и симуляция на macOS отдельно не проверены. [Подробности воспроизведения](docs/REPRODUCING.md).

## 3. Повторить оценку готовых весов, без обучения

Данные и четыре checkpoint включены в [assets/reference-results.tar.gz](assets/reference-results.tar.gz). Доступ к серверу не нужен.

```bash
python reproduce.py restore
python reproduce.py evaluate --root artifacts/reference --variant fm-p2-k6
python reproduce.py benchmark --root artifacts/reference --variant fm-p2-k6
```

`restore` проверяет SHA-256 архива и распаковывает его в новую папку. Повторно распаковывать в ту же непустую папку не нужно. Данные могут лежать по новому пути: загрузчик проверяет их хеши, сохраняя исходные config/checkpoint без изменения.

Для **всех шести вариантов**:

```bash
python reproduce.py evaluate --root artifacts/reference
python reproduce.py benchmark --root artifacts/reference
python reproduce.py table --root artifacts/reference --out artifacts/reference/results
python reproduce.py figures --root artifacts/reference --out artifacts/reference/results
```

Это новые rollout и benchmark. Время зависит от вашего CPU и нагрузки; совпадение миллисекунд не ожидается. Точные исходы эпизодов также могут зависеть от версий библиотек. Новые результаты сохраняются отдельно от исторических.

## 4. Повторить обучение с нуля

Один вариант:

```bash
python reproduce.py run --variant fm-p2-k6
```

Вся таблица:

```bash
python reproduce.py run
```

Команда собирает 60+60 демонстраций, обучает четыре модели по 4000 обновлений, оценивает шесть вариантов по 30 эпизодов каждой задачи, измеряет CPU latency и создаёт таблицу с графиками. Два FM solver-варианта используют один обученный checkpoint. Если один вариант уже обучен в той же папке с той же конфигурацией, обучение продолжается или пропускает выполненные обновления.

Для отдельного этапа доступны `data`, `train`, `evaluate`, `benchmark`. Например:

```bash
python reproduce.py data
python reproduce.py train --model btm-map-p2
python reproduce.py evaluate --variant btm-map
python reproduce.py benchmark --variant btm-map
```

Полный справочник ID вариантов и выходных файлов: [REPRODUCING.md](docs/REPRODUCING.md). Параметры всех новых запусков: [experiments/defense.json](experiments/defense.json). Seed обучения в исходном коде зафиксирован; многосидовый эксперимент пока не реализован.

## Структура

```text
reproduce.py                 единая точка входа: результат → команда
experiments/defense.json      четыре обучения и шесть вариантов оценки
assets/                      исходные данные и готовые веса с SHA-256
results/raw/runs/            исходы эпизодов, журналы и benchmark исходного запуска
results/                     опубликованная сводка и исходные графики
artifacts/                   все новые данные, обучения и результаты (вне Git)
docs/REPRODUCING.md           протокол, команды, выходные файлы и ограничения
docs/REPORT_RU.pdf            отчёт
docs/DEFENSE_SLIDES_RU.pptx   презентация
data.py, train.py            сбор данных и обучение
evaluate.py, methods.py      оценка, головы и численные методы
seminar_core.py              CNN, tokenizer и fusion
analysis/                    CPU benchmark и историческая итоговая обработка
tests/, test_methods.py      проверки воспроизводимости и методов
vendor/                      зафиксированные зависимости с исходными лицензиями
legacy/, scripts/            прежние серверные сценарии
```

Архитектуры, функции потерь и алгоритм обучения сохранены. В оценку добавлены перенос данных с проверкой хешей и отдельная папка вывода. Старые серверные сценарии сохранены для истории; основной вход для нового пользователя — `reproduce.py`.

Проверки: `python -m pytest test_methods.py tests -q`. [Журнал проверок](docs/VERIFICATION.md). [Происхождение и лицензии](THIRD_PARTY_NOTICES.md). [Памятка для защиты](docs/DEFENSE_GUIDE_RU.md).
