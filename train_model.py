from ultralytics import YOLO
import os
import shutil

print("=" * 50)
print("ОБУЧЕНИЕ МОДЕЛИ")
print("=" * 50)

# Проверяем существование папок
# абсолютные пути к папкам с данными
# данные после разметки в Roboflow в формате YOLOv11
# папки train, valid, test лежат в корне проекта, внутри них подпапки images и labels
train_path = "D:/camera/train/images"
valid_path = "D:/camera/valid/images"
test_path = "D:/camera/test/images"

# Проверка что данные на месте и количество изображений
print("Проверка данных:")
print(f"  train: {os.path.exists(train_path)} - {len(os.listdir(train_path))} файлов")
print(f"  valid: {os.path.exists(valid_path)} - {len(os.listdir(valid_path))} файлов")
print(f"  test: {os.path.exists(test_path)} - {len(os.listdir(test_path))} файлов")

# Загрузка модели
print("\nЗагрузка предобученной модели YOLOv8n..")
model = YOLO('yolov8n.pt')

# Обучение
print("\nНачало обучения..")

results = model.train(
    data='data.yaml',
    epochs=50,  # Количество эпох (проходов по всему датасету)
    imgsz=640,    # Размер изображений, подаваемых в сеть
    batch=16,    # Сколько изображений обрабатывается за раз
    device='cpu',
    workers=0,   # - многопоточность, чтобы не было ошибок
    name='people_detector'
)

print("\n" + "=" * 50)
print("ОБУЧЕНИЕ ЗАВЕРШЕНО")
print("=" * 50)

# Копируем модель в папку models
os.makedirs('models', exist_ok=True)

model_file = 'runs/detect/people_detector/weights/best.pt'
if os.path.exists(model_file):
    shutil.copy(model_file, 'models/best.pt')
    print(f"Модель сохранена: models/best.pt")
else:
    print(f"Модель не найдена в {model_file}")
    print("Поиск модели...")
    for root, dirs, files in os.walk('runs'):
        for file in files:
            if file == 'best.pt':
                print(f"  Найдено: {os.path.join(root, file)}")
                shutil.copy(os.path.join(root, file), 'models/best.pt')
                print("Модель скопирована в models/best.pt")
