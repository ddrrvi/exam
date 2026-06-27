from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import f1_score
import joblib

class ModelStrategy:
    """Базовый класс для стратегии модели"""
    def __init__(self, name):
        self.name = name
        self.model = None
        self.pipeline = None  # <-- ДОБАВЛЯЕМ
    
    def get_model(self):
        return self.model
    
    def set_pipeline(self, pipeline):
        """Сохраняем полный пайплайн"""
        self.pipeline = pipeline
    
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
    
    def predict(self, X_test):
        # Используем полный пайплайн для предсказания
        if self.pipeline is not None:
            return self.pipeline.predict(X_test)
        return self.model.predict(X_test)
    
    def predict_proba(self, X_test):
        if self.pipeline is not None:
            return self.pipeline.predict_proba(X_test)
        return self.model.predict_proba(X_test)
    
    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return f1_score(y_test, y_pred)
    
    def save(self, path):
        joblib.dump(self.pipeline if self.pipeline else self.model, path)
    
    def load(self, path):
        self.pipeline = joblib.load(path)
        return self.pipeline


class LogisticRegressionStrategy(ModelStrategy):
    """Стратегия: Логистическая регрессия"""
    def __init__(self):
        super().__init__('LogisticRegression')
        self.model = LogisticRegression(max_iter=1000, random_state=42, solver='liblinear')


class RandomForestStrategy(ModelStrategy):
    """Стратегия: Случайный лес"""
    def __init__(self, n_estimators=100):
        super().__init__('RandomForest')
        self.model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)


class SVMStrategy(ModelStrategy):
    """Стратегия: SVM"""
    def __init__(self):
        super().__init__('SVM')
        self.model = SVC(probability=True, random_state=42)