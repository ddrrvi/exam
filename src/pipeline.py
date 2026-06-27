import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.metrics import f1_score
from src.logger import Logger
from src.model_strategy import LogisticRegressionStrategy, RandomForestStrategy, SVMStrategy

class MLPipeline:
    """Главный пайплайн для обучения и предсказания"""
    
    def __init__(self):
        self.logger = Logger()
        self.preprocessor = None
        self.strategy = None
        self.pipeline = None
        self.df = None
        self.X = None
        self.y = None
        self.numeric = []
        self.categorical = []
        self.binary = []
        
    def load_data(self, filepath):
        """Загрузка данных"""
        self.logger.info(f"Загрузка данных из {filepath}")
        try:
            self.df = pd.read_csv(filepath)
            self.logger.info(f"Загружено {len(self.df)} записей")
            return self.df
        except Exception as e:
            self.logger.error(f"Ошибка загрузки: {e}")
            raise
    
    def prepare_data(self):
        """Подготовка данных"""
        self.logger.info("Подготовка данных...")
        
        # Создание целевой переменной
        self.df['AI_Benefit'] = (
            self.df['Post_Semester_GPA'] > self.df['Pre_Semester_GPA']
        ).astype(int)
        
        # Признаки
        self.numeric = ['Weekly_GenAI_Hours', 'Tool_Diversity', 'Traditional_Study_Hours', 
                        'Perceived_AI_Dependency', 'Anxiety_Level_During_Exams']
        self.categorical = ['Major_Category', 'Year_of_Study', 'Primary_Use_Case', 
                            'Prompt_Engineering_Skill', 'Institutional_Policy']
        self.binary = ['Paid_Subscription']
        
        self.X = self.df[self.numeric + self.categorical + self.binary]
        self.y = self.df['AI_Benefit']
        
        self.logger.info(f"Подготовлено {self.X.shape[1]} признаков")
        return self.X, self.y
    
    def create_preprocessor(self):
        """Создание препроцессора"""
        self.logger.info("Создание препроцессора...")
        
        self.preprocessor = ColumnTransformer([
            ('num', StandardScaler(), self.numeric),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), self.categorical),
            ('bin', 'passthrough', self.binary)
        ])
        return self.preprocessor
    
    def train_model(self, strategy, test_size=0.2):
        """Обучение модели с выбранной стратегией"""
        self.logger.info(f"Обучение модели: {strategy.name}")
        
        self.strategy = strategy
        
        # Разделение данных
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=42, stratify=self.y
        )
        
        # СОЗДАЕМ ПОЛНЫЙ ПАЙПЛАЙН С ПРЕПРОЦЕССОРОМ
        full_pipeline = SklearnPipeline([
            ('preprocessor', self.preprocessor),
            ('classifier', strategy.get_model())
        ])
        
        # Сохраняем пайплайн в стратегии
        strategy.set_pipeline(full_pipeline)
        
        # Обучение
        full_pipeline.fit(X_train, y_train)
        
        # Оценка на тестовых данных
        y_pred = full_pipeline.predict(X_test)
        f1 = f1_score(y_test, y_pred)
        self.logger.info(f"F1-score: {f1:.4f}")
        
        self.pipeline = full_pipeline
        return full_pipeline, f1
    
    def predict(self, data):
        """Предсказание"""
        if self.pipeline is None:
            raise ValueError("Модель не обучена!")
        return self.pipeline.predict(data)
    
    def predict_proba(self, data):
        """Вероятности предсказания"""
        if self.pipeline is None:
            raise ValueError("Модель не обучена!")
        return self.pipeline.predict_proba(data)
    
    def save_model(self, path='models/best_model.pkl'):
        """Сохранение модели"""
        if self.pipeline is None:
            raise ValueError("Нет модели для сохранения!")
        import joblib
        joblib.dump(self.pipeline, path)
        self.logger.info(f"Модель сохранена в {path}")