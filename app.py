import joblib
import pandas as pd

print("="*60)
print("🚀 ПРЕДСКАЗАНИЕ ВЛИЯНИЯ ИИ НА УСПЕВАЕМОСТЬ")
print("="*60)

# Загрузка модели
print("\n1️⃣ ЗАГРУЗКА МОДЕЛИ...")
model = joblib.load('best_model.pkl')
print("✅ Модель загружена!")

# Данные студента (готовый пример)
print("\n2️⃣ ДАННЫЕ СТУДЕНТА:")

student = {
    'Weekly_GenAI_Hours': 15,
    'Tool_Diversity': 3,
    'Traditional_Study_Hours': 10,
    'Perceived_AI_Dependency': 3,
    'Anxiety_Level_During_Exams': 4,
    'Major_Category': 'Arts',
    'Year_of_Study': 'Senior',
    'Primary_Use_Case': 'Copywriting/Drafting',
    'Prompt_Engineering_Skill': 'Advanced',
    'Institutional_Policy': 'Allowed_With_Citation',
    'Paid_Subscription': True
}

print(f"  Дисциплина: {student['Major_Category']}")
print(f"  Год обучения: {student['Year_of_Study']}")
print(f"  Часы ИИ: {student['Weekly_GenAI_Hours']}")
print(f"  Зависимость от ИИ: {student['Perceived_AI_Dependency']}")
print(f"  Тревожность: {student['Anxiety_Level_During_Exams']}")

# Преобразование в DataFrame
student_df = pd.DataFrame([student])

# Предсказание
print("\n3️⃣ ПРЕДСКАЗАНИЕ...")
prediction = model.predict(student_df)[0]
probability = model.predict_proba(student_df)[0][1]

# Результат
print("\n" + "="*60)
print("📊 РЕЗУЛЬТАТ:")
print("="*60)
print(f"Предсказание: {'✅ Студент УЛУЧШИТ GPA' if prediction == 1 else '❌ Студент НЕ УЛУЧШИТ GPA'}")
print(f"Вероятность улучшения: {probability*100:.1f}%")
print("="*60)

# Дополнительно: совет
print("\n💡 СОВЕТ:")
if prediction == 1:
    print("  Студент имеет хорошие шансы улучшить GPA при использовании ИИ.")
else:
    print("  Студенту рекомендуется больше времени уделять традиционной учебе.")