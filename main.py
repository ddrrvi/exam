"""
Главный файл для запуска пайплайна
"""

import os
os.makedirs('models', exist_ok=True)
os.makedirs('logs', exist_ok=True)

from src.logger import Logger
from src.model_strategy import LogisticRegressionStrategy, RandomForestStrategy, SVMStrategy
from src.pipeline import MLPipeline

def main():
    # Создаем логгер (один на всё приложение)
    logger = Logger()
    logger.info("="*60)
    logger.info("🚀 ЗАПУСК МАШИННОГО ОБУЧЕНИЯ")
    logger.info("="*60)
    
    # Создаем пайплайн
    pipeline = MLPipeline()
    
    # 1. Загрузка данных
    df = pipeline.load_data('ai_student_impact_dataset (1).csv')
    
    # 2. Подготовка данных
    X, y = pipeline.prepare_data()
    
    # 3. Создание препроцессора
    pipeline.create_preprocessor()
    
    # 4. Обучение моделей с разными стратегиями
    logger.info("\n" + "="*60)
    logger.info("📊 ОБУЧЕНИЕ МОДЕЛЕЙ")
    logger.info("="*60)
    
    results = {}
    
    # Стратегия 1: Логистическая регрессия
    logger.info("\n1️⃣ Логистическая регрессия")
    strategy_lr = LogisticRegressionStrategy()
    pipeline_lr, f1_lr = pipeline.train_model(strategy_lr)
    results['LogisticRegression'] = f1_lr
    
    # Стратегия 2: Случайный лес
    logger.info("\n2️⃣ Случайный лес")
    strategy_rf = RandomForestStrategy(n_estimators=100)
    pipeline_rf, f1_rf = pipeline.train_model(strategy_rf)
    results['RandomForest'] = f1_rf
    
    # Стратегия 3: SVM (дополнительно)
    logger.info("\n3️⃣ SVM")
    strategy_svm = SVMStrategy()
    pipeline_svm, f1_svm = pipeline.train_model(strategy_svm)
    results['SVM'] = f1_svm
    
    # 5. Сравнение
    logger.info("\n" + "="*60)
    logger.info("📊 СРАВНЕНИЕ МОДЕЛЕЙ")
    logger.info("="*60)
    
    best_model = max(results, key=results.get)
    for name, score in results.items():
        logger.info(f"  {name}: {score:.4f}")
    
    logger.info(f"\n✅ Лучшая модель: {best_model} (F1-score: {results[best_model]:.4f})")
    
    # 6. Сохранение лучшей модели
    if best_model == 'LogisticRegression':
        pipeline_lr.save_model('models/best_model.pkl')
    elif best_model == 'RandomForest':
        pipeline_rf.save_model('models/best_model.pkl')
    else:
        pipeline_svm.save_model('models/best_model.pkl')
    
    logger.info("\n" + "="*60)
    logger.info("✅ ПАЙПЛАЙН ЗАВЕРШЕН!")
    logger.info("="*60)

if __name__ == "__main__":
    main()