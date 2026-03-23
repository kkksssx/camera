# AI Camera - People Detection Model

Обученная модель YOLOv8 для детекции людей в системе видеонаблюдения.

## Описание проекта

Модель предназначена для обнаружения людей на изображениях и видео в реальном времени. Обучена на собственном датасете, собранном и размеченном в Roboflow.

##  Структура проекта
train_model.py    Скрипт для обучения модели

use_model.py    Пример использования модели

requirements.txt   Зависимости Python

.gitignore   Игнорируемые файлы

 README.md    Описание проекта
 ## Датасет

- **Источник**: Roboflow
- **Workspace**: s-workspace-ljd3a
- **Project**: camera-hirob
- **Version**: 2
- **Количество классов**: 1 (people)
- **Формат разметки**: YOLO (bounding boxes)

### Структура датасета
-**train**  Обучающая выборка (images (Изображения для обучения), labels (Разметка YOLO формата))

-**valid**   Валидационная выборка (images, labels)

-**test**   Тестовая выборка (images, labels)
## Установка

### Требования
- Python 3.9 или выше
- pip

### Установка зависимостей

```bash
pip install -r requirements.txt
```
### Запуск обучения 
```bash
python train_model.py
```