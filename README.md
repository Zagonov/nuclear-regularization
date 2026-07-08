# Nuclear Norm Regularization

Практическая часть задания для отбора в HDI.

В данном репозитории обучается двухслойная линейная сеть на синтетических данных с низкоранговой целевой матрицей `W`. Основная цель экспериментов - посмотреть, как nuclear norm regularization влияет на качество восстановления, test loss, stable rank и спектр обученной матрицы `BA`.

## Установка

```bash
pyenv local 3.12.5
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Запуск экспериментов

Эксперимент 1:

```bash
python train.py --config-name hard_generalization
```

Эксперимент 2

```bash
python train.py --config-name baseline
```

## Результаты

Результаты сохраняются в папки:

```text
saved/baseline/
saved/hard_generalization/
```

Основные файлы:

- `summary.csv` — итоговые метрики для разных `lambda`;
- `loss_history.csv` — история train/test loss по шагам обучения;
- `singular_values.csv` и `singular_values.json` — сингулярные значения матрицы `BA`;
- `target_metrics.json` — метрики целевой матрицы `W`;
- `all_results.csv`, `all_loss_history.csv`, `all_singular_values.csv` — объединённые результаты основного запуска и ablation-экспериментов;
- `ablation_*.csv` — результаты проверки устойчивости по ширине, рангу, шуму и размеру выборки.

Графики для отчёта строятся в `analysis.ipynb` и сохраняются в `saved/*/analysis_figures/`.

## Отчёт

Итоговый текст находится в `REPORT.tex`, собранная версия - в `REPORT.pdf`.
