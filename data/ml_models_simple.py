import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("🤖 МАШИННОЕ ОБУЧЕНИЕ")
print("="*60)

# 1. ЗАГРУЗКА ДАННЫХ
print("\n1️⃣ ЗАГРУЗКА ДАННЫХ...")
df = pd.read_csv('data/ai_student_impact_dataset (1).csv')
print(f"✅ Загружено {len(df)} записей")

# 2. СОЗДАНИЕ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ
print("\n2️⃣ СОЗДАНИЕ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ...")
df['AI_Benefit'] = (df['Post_Semester_GPA'] > df['Pre_Semester_GPA']).astype(int)
print(df['AI_Benefit'].value_counts())

# 3. ПРИЗНАКИ
print("\n3️⃣ ПОДГОТОВКА ПРИЗНАКОВ...")
numeric = ['Weekly_GenAI_Hours', 'Tool_Diversity', 'Traditional_Study_Hours', 
           'Perceived_AI_Dependency', 'Anxiety_Level_During_Exams']
categorical = ['Major_Category', 'Year_of_Study', 'Primary_Use_Case', 
                'Prompt_Engineering_Skill', 'Institutional_Policy']
binary = ['Paid_Subscription']

X = df[numeric + categorical + binary]
y = df['AI_Benefit']

# 4. РАЗДЕЛЕНИЕ
print("\n4️⃣ РАЗДЕЛЕНИЕ ДАННЫХ...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. ПАЙПЛАЙН
print("\n5️⃣ СОЗДАНИЕ ПАЙПЛАЙНА...")
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical),
    ('bin', 'passthrough', binary)
])

# 6. ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ
print("\n6️⃣ ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ...")
lr = Pipeline([('preprocessor', preprocessor), ('classifier', LogisticRegression(max_iter=1000))])
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
f1_lr = f1_score(y_test, y_pred_lr)
print(f"F1-score: {f1_lr:.4f}")

# 7. СЛУЧАЙНЫЙ ЛЕС
print("\n7️⃣ СЛУЧАЙНЫЙ ЛЕС...")
rf = Pipeline([('preprocessor', preprocessor), ('classifier', RandomForestClassifier(n_estimators=100))])
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
f1_rf = f1_score(y_test, y_pred_rf)
print(f"F1-score: {f1_rf:.4f}")

# 8. ВЫБОР ЛУЧШЕЙ
print("\n8️⃣ ЛУЧШАЯ МОДЕЛЬ...")
if f1_rf > f1_lr:
    best = rf
    print("✅ Случайный лес лучше")
else:
    best = lr
    print("✅ Логистическая регрессия лучше")

# 9. СОХРАНЕНИЕ
print("\n9️⃣ СОХРАНЕНИЕ...")
joblib.dump(best, 'best_model.pkl')
print("✅ Модель сохранена в best_model.pkl")

# 10. МАТРИЦА ОШИБОК
print("\n🔟 МАТРИЦА ОШИБОК:")
cm = confusion_matrix(y_test, best.predict(X_test))
print(cm)
print(f"True Negatives: {cm[0][0]}, False Positives: {cm[0][1]}")
print(f"False Negatives: {cm[1][0]}, True Positives: {cm[1][1]}")

print("\n" + "="*60)
print("✅ ГОТОВО!")
print("="*60)