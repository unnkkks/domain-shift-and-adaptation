# Domain Shift & Adaptation

**Перенос между доменами при малом числе размеченных изображений · Python · PyTorch**

[Результаты](#результаты) · [Запуск](#запуск) · [Данные и протокол](#данные-и-протокол) · [Структура](#структура) · [Подробный разбор](docs/results.md)

Модель учится на одном домене и распознаёт изображения из другого: например, MNIST → USPS или Photo → Sketch. Сравниваем обучение с нуля, полную и частичную донастройку и донастройку с сильной аугментацией при **1, 5, 10 и 50 метках на класс**. Без целевой разметки сравниваем аугментацию источника и обучение на трёх исходных доменах.

| Набор | Домены | Модель | Завершённые запуски |
|---|---|---|---|
| **Digits** | MNIST, MNIST-M, USPS, SVHN | CNN, 3 свёрточных блока | seeds 11, 22 |
| **PACS** | Photo, Art painting, Cartoon, Sketch | ResNet18 с нуля | seed 11 |

Для каждого набора — **12 направлений переноса**. В репозитории сохранены **576 оценок моделей**, конфигурации, CSV и графики.

## Результаты

Графики построены по сохранённым измерениям из `reference_results/`. Точности усреднены по 12 направлениям; для Digits указаны среднее и выборочное SD двух запусков, для PACS — один запуск.

| Digits | PACS |
|---|---|
| [![Точность Digits в зависимости от числа меток](docs/figures/digits_curves.png)](docs/figures/digits_curves.png) | [![Точность PACS в зависимости от числа меток](docs/figures/pacs_curves.png)](docs/figures/pacs_curves.png) |

- **Мало меток:** FT с аугментацией даёт наибольшую среднюю точность при 1–10 метках Digits и при всех четырёх бюджетах PACS.
- **50 меток Digits:** обучение с нуля достигает **83.31%** при выбранном расписании в 250 шагов.
- **Без целевых меток:** обучение на трёх источниках даёт **72.14%** на Digits и **40.62%** на PACS.

<details>
<summary>Все точности по методам и числу меток</summary>

`k` — число размеченных целевых изображений на класс; FT — донастройка исходной модели.

| Набор | Без адаптации, k=0 | Аугментация источника, k=0 | Три исходных домена, k=0 |
|---|---:|---:|---:|
| Digits | 44.98 ± 1.20% | 55.82 ± 1.55% | **72.14 ± 0.53%** |
| PACS | 27.53% | 32.87% | **40.62%** |

| Набор | Меток на класс | С нуля | Полная FT | Частичная FT | FT + аугментация |
|---|---:|---:|---:|---:|---:|
| Digits | 1 | 31.74% | 60.87% | 59.73% | **62.05%** |
| Digits | 5 | 52.45% | 67.02% | 65.74% | **68.86%** |
| Digits | 10 | 62.52% | 70.59% | 68.76% | **72.38%** |
| Digits | 50 | **83.31%** | 77.22% | 74.75% | 76.01% |
| PACS | 1 | 27.90% | 34.04% | 33.56% | **39.95%** |
| PACS | 5 | 30.63% | 38.71% | 38.40% | **46.66%** |
| PACS | 10 | 38.78% | 42.76% | 42.92% | **53.08%** |
| PACS | 50 | 46.79% | 51.73% | 51.85% | **59.93%** |

</details>

[Матрица Digits](docs/figures/digits_matrix.png) · [Матрица PACS](docs/figures/pacs_matrix.png) · [Таблицы с SD и разбор результатов](docs/results.md)

Чтобы заново построить основные графики по CSV без обучения и загрузки датасетов, выполните после установки зависимостей:

```bash
python reproduce_figures.py --output outputs/reference_figures
```

## Запуск

Используйте Python 3.11. Скачайте проект:

```bash
git clone https://github.com/unnkkks/domain-shift-and-adaptation.git
cd domain-shift-and-adaptation
```

Создайте окружение. В Windows PowerShell:

```powershell
py -3.11 -m venv .venv
```

В Linux / macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

В остальных примерах `python` означает интерпретатор окружения. В PowerShell используйте `.venv\Scripts\python.exe` вместо `python`.

<details>
<summary>Установка PyTorch для NVIDIA GPU</summary>

После активации окружения установите CUDA-сборку, затем переходите к установке остальных зависимостей:

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
```

Для обучения можно использовать GPU; устройство выбирается автоматически через `device: "auto"` в конфигурации.

</details>

Установите зависимости. В Windows PowerShell:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

В Linux / macOS:

```bash
python -m pip install -r requirements.txt
```

Выберите эксперимент. В Windows PowerShell:

```powershell
.venv\Scripts\python.exe main.py --config configs/digits.json
.venv\Scripts\python.exe main.py --config configs/pacs.json
```

В Linux / macOS:

```bash
python main.py --config configs/digits.json
python main.py --config configs/pacs.json
```

Каждая команда запускает обучение и сохраняет графики и HTML-отчёт в `outputs/digits/` или `outputs/pacs/`. Данные скачиваются в `data/` при первом запуске, затем используются из кэша.

Повтор той же команды пропускает готовые задания; прерванная модель обучается заново. Для нового варианта кода или конфигурации задайте отдельную папку:

```bash
python main.py --config configs/pacs.json --out outputs/pacs_repeat
```

<details>
<summary>Параметры экспериментов и запуск по этапам</summary>

| Конфигурация | Модель | Seeds | Исходное обучение | Batch size | Донастройка / с нуля |
|---|---|---|---|---:|---|
| `configs/digits.json` | CNN, 3 свёрточных блока | 11, 22 | 30 эпох, lr 0.001 | 128 | 250 шагов |
| `configs/pacs.json` | ResNet18 с нуля | 11 | 50 эпох, lr 0.0003 | 16 | 250 шагов |

Для обоих наборов используются все 12 направлений переноса, бюджеты 1/5/10/50, AdamW с weight decay 0.0001. Learning rate донастройки — 0.0001, обучения с нуля — 0.001. Сильная аугментация включает геометрические и цветовые преобразования; точный состав задан в `da/data.py`.

Можно запускать этапы отдельно:

```bash
python run.py --config configs/pacs.json --stage prepare
python run.py --config configs/pacs.json --stage baseline
python run.py --config configs/pacs.json --stage fewshot
python run.py --config configs/pacs.json --stage zero
```

`prepare` подготавливает данные, `baseline` обучает исходные модели, `fewshot` сравнивает методы на размеченных целевых данных, `zero` запускает эксперименты без целевых меток. Этапы `fewshot` и `zero` при необходимости сначала обучают исходные модели.

Для короткого прогона на небольших подвыборках Digits:

```bash
python main.py --config configs/quick_check.json
```

Этот профиль использует MNIST → USPS, бюджеты 1 и 5, одну эпоху исходного обучения и два шага донастройки. Итоговые таблицы в разделе «Результаты» получены с полными конфигурациями `digits.json` и `pacs.json`.

В папке эксперимента находятся `config.json` и `environment.json`, разбиения `manifest_*.csv`, модели в `checkpoints/`, оценки в `jobs/`, предсказания в `predictions/`, таблицы CSV, графики в `plots/` и отчёт `analysis.html`.

</details>

## Данные и протокол

Digits содержит MNIST, MNIST-M, USPS и SVHN: 10 классов, вход 32×32 RGB. Для MNIST, USPS и SVHN используются исходные train/test, из train выделяется 10% на validation. MNIST-M строится из MNIST и фонов BSDS500 по зафиксированной процедуре абсолютной разности RGB и бинарной маски цифры. Это воспроизводимый вариант MNIST-M; побитовое совпадение с другими выпусками MNIST-M не предполагается. Родительские изображения MNIST и MNIST-M имеют согласованные разбиения.

PACS содержит photo, art painting, cartoon и sketch: 7 классов, вход 224×224 RGB. Данные автоматически загружаются из [`flwrlabs/pacs`](https://huggingface.co/datasets/flwrlabs/pacs/tree/394113073258ead631f617d2e13bb377c0715c4b), revision `394113073258ead631f617d2e13bb377c0715c4b`. В каждом домене сделано стратифицированное разбиение 70/10/20 на train/validation/test, `split_seed=2026`. ImageNet-веса не используются.

Исходный checkpoint выбирается только по source validation. Для каждого бюджета донастройка начинается с этого checkpoint. Размеченные целевые подмножества вложены друг в друга и одинаковы для сравниваемых методов. Целевой test используется для итоговой оценки, его метки не участвуют в донастройке.

Частичная FT замораживает ранние блоки и их статистики BatchNorm. Обновляются:

| Модель | Обновляемые части | Обучаемых параметров | Доля всех параметров |
|---|---|---:|---:|
| Digits CNN | Последний conv-блок, embedding и классификатор | 337 546 из 357 034 | **94.54%** |
| PACS ResNet18 | `layer4` и классификатор | 8 397 319 из 11 180 103 | **75.11%** |

Следовательно, частичная FT в этих экспериментах обновляет большую долю параметров. Её результаты не описывают режим обучения только небольшой классификационной головы.

При k=0 обучение с нуля не определено. Донастройка без обновлений совпадает с исходной моделью. В экспериментах без целевых меток аугментация источника обучает модель заново на одном исходном домене, а multi-source — на трёх остальных с балансировкой выборки по доменам. Целевые изображения для обучения этих моделей не используются. AdaBN, TENT и DANN в сохранённые итоговые сравнения не входят.

## Структура

```text
main.py                     полный цикл: обучение, графики и отчёт
run.py                      отдельные этапы эксперимента
configs/                    конфигурации Digits, PACS и короткого прогона
da/data.py                  загрузка, разбиения, аугментации
da/models.py                CNN и ResNet18
da/train.py                 обучение, оценка и адаптация
plot.py, analyze.py          графики и HTML-отчёт
reproduce_figures.py         основные графики по сохранённым CSV
posthoc_shared_distance.py   MMD/CORAL в общем пространстве признаков
reference_results/          результаты завершённых экспериментов
docs/                       матрицы, таблицы и основные графики
```

## Источники

- [MNIST, USPS и SVHN в torchvision](https://docs.pytorch.org/vision/0.21/datasets.html).
- [PACS: flwrlabs/pacs](https://huggingface.co/datasets/flwrlabs/pacs), фиксированная ревизия указана в `da/data.py`.
- [BSDS500](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html) — фоны для варианта MNIST-M.
- [Domain-Adversarial Training of Neural Networks](https://arxiv.org/abs/1505.07818) — описание задачи и MNIST-M.
