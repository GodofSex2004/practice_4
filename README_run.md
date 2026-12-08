# Вариант: Сжатие изображений (quadtree)

Реализация практической работы №4 для варианта **"Сжатие изображений"**.

## Что реализовано

- Модуль `image_compressor/tree.py` с классами `Point`, `Rect`, `Quadtree`.
- Методы дерева:
  - `insert(point, color)` — вставка точки/значения.
  - `delete(region)` — удаление/обрезка узлов в области.
  - `query_range(region)` — поиск листьев, входящих в область.
- Сжатие изображения через квадродерево (`image_compressor/compressor.py`).
- Сохранение сжатого изображения.
- Сохранение изображения с границами построенного дерева (`--boundaries`).
- Указание степени сжатия через `--threshold` (и также `--min-size`, `--max-depth`).
- Использование потоков для сжатия отдельных областей (`--threads`, `--tile-size`).
- Бонус: создание GIF пошагового сжатия (`--gif`).

## Установка

Для запуска:

```bash
pip install -r requirements.txt
```

Для разработки и проверки линтером:

```bash
pip install -r requirements-dev.txt
```

## Запуск

Базовое сжатие:

```bash
python main.py input.png output.jpg --threshold 20
```

Сохранить изображение с границами дерева:

```bash
python main.py input.png output.jpg --threshold 20 --boundaries boundaries.png
```

Сильнее сжатие (менее детально):

```bash
python main.py input.png output.jpg --threshold 40 --min-size 8 --max-depth 8
```

Сжатие с потоками (разбиение на тайлы):

```bash
python main.py input.png output.jpg --threshold 20 --threads 4 --tile-size 256
```

Бонус: GIF пошагового сжатия:

```bash
python main.py input.png output.jpg --threshold 25 --gif steps.gif --gif-scale 2
```

## Параметры

- `input` — путь к исходному изображению.
- `output` — путь для сохранения сжатого изображения.
- `--threshold` — порог детализации (чем больше, тем сильнее сжатие).
- `--min-size` — минимальный размер блока.
- `--max-depth` — максимальная глубина дерева.
- `--boundaries` — путь для изображения с границами блоков.
- `--threads` — число потоков (если > 1, изображение режется на тайлы).
- `--tile-size` — размер тайла для многопоточного режима.
- `--gif` — путь для GIF пошагового сжатия.
- `--gif-scale` — масштаб уменьшения кадров GIF.

## Проверка (pylint)

Из корня проекта (`practice_4`):

```bash
pylint --rcfile=../../.pylintrc image_compressor main.py
```
