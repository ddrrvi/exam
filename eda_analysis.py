import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Настройка стиля
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*60)
print("📊 EDA АНАЛИЗ ВЛИЯНИЯ ИИ НА УСПЕВАЕМОСТЬ СТУДЕНТОВ")
print("="*60)

# 1. ЗАГРУЗКА ДАННЫХ
print("\n1️⃣ ЗАГРУЗКА ДАННЫХ...")
df = pd.read_csv('ai_student_impact_dataset (1).csv')
print(f"✅ Загружено {len(df)} записей")
print(f"📋 Колонки: {df.columns.tolist()}")
print(f"\n📊 Статистика данных:")
print(df.describe())

# 2. СОЗДАНИЕ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ
print("\n2️⃣ СОЗДАНИЕ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ...")
df['AI_Benefit'] = (df['Post_Semester_GPA'] > df['Pre_Semester_GPA']).astype(int)
print(f"✅ Распределение классов:")
print(df['AI_Benefit'].value_counts())
print(f"Доля улучшивших GPA: {df['AI_Benefit'].mean()*100:.1f}%")

# 3. ПОСТРОЕНИЕ ГРАФИКОВ
print("\n3️⃣ ПОСТРОЕНИЕ ГРАФИКОВ...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# ГРАФИК 1: Доля улучшивших GPA по дисциплинам
benefit_by_major = df.groupby('Major_Category')['AI_Benefit'].mean().sort_values(ascending=False)
sns.barplot(x=benefit_by_major.index, y=benefit_by_major.values, ax=axes[0,0], palette='viridis')
axes[0,0].set_title('Доля студентов, улучшивших GPA, по дисциплинам', fontsize=12)
axes[0,0].set_ylabel('Доля с улучшением')
axes[0,0].set_xlabel('Дисциплина')
axes[0,0].set_ylim(0, 1)
for i, v in enumerate(benefit_by_major.values):
    axes[0,0].text(i, v + 0.02, f'{v*100:.1f}%', ha='center', fontsize=10)

# ГРАФИК 2: Изменение GPA vs Часы ИИ
gpa_change = df['Post_Semester_GPA'] - df['Pre_Semester_GPA']
scatter = axes[0,1].scatter(df['Weekly_GenAI_Hours'], gpa_change, 
                           c=df['AI_Benefit'], cmap='coolwarm', alpha=0.6, s=30)
axes[0,1].axhline(y=0, color='red', linestyle='--', alpha=0.5)
axes[0,1].set_title('Изменение GPA от часов использования ИИ', fontsize=12)
axes[0,1].set_xlabel('Часы использования ИИ в неделю')
axes[0,1].set_ylabel('Изменение GPA')
plt.colorbar(scatter, ax=axes[0,1], label='AI_Benefit (0=нет, 1=да)')

# ГРАФИК 3: Тепловая карта корреляции
numeric_cols = ['Weekly_GenAI_Hours', 'Tool_Diversity', 'Traditional_Study_Hours', 
                'Perceived_AI_Dependency', 'Anxiety_Level_During_Exams', 'Skill_Retention_Score']
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1,0], square=True)
axes[1,0].set_title('Корреляция между признаками', fontsize=12)

# ГРАФИК 4: Часы ИИ vs Уровень тревожности
sns.boxplot(x='Anxiety_Level_During_Exams', y='Weekly_GenAI_Hours', data=df, ax=axes[1,1], palette='viridis')
axes[1,1].set_title('Часы ИИ в зависимости от уровня тревожности', fontsize=12)
axes[1,1].set_xlabel('Уровень тревожности')
axes[1,1].set_ylabel('Часы ИИ в неделю')

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=300, bbox_inches='tight')
print("✅ Графики сохранены в eda_plots.png")
plt.show()

# 4. СТАТИСТИЧЕСКИЕ ВЫВОДЫ
print("\n4️⃣ СТАТИСТИЧЕСКИЕ ВЫВОДЫ:")

print("\n📌 ВЫВОД 1: Дисциплины")
print(f"  • Arts имеют наибольшую долю улучшений: {benefit_by_major['Arts']*100:.1f}%")
print(f"  • Business: {benefit_by_major['Business']*100:.1f}%")
print(f"  • Humanities: {benefit_by_major['Humanities']*100:.1f}%")
print(f"  • STEM: {benefit_by_major['STEM']*100:.1f}%")
print(f"  • Medical имеют наименьшую долю: {benefit_by_major['Medical']*100:.1f}%")

print("\n📌 ВЫВОД 2: Влияние часов использования ИИ")
# Сравнение групп по часам использования
low_ai = df[df['Weekly_GenAI_Hours'] < 5]['AI_Benefit'].mean()
mid_ai = df[(df['Weekly_GenAI_Hours'] >= 5) & (df['Weekly_GenAI_Hours'] < 20)]['AI_Benefit'].mean()
high_ai = df[df['Weekly_GenAI_Hours'] >= 20]['AI_Benefit'].mean()
print(f"  • Мало ИИ (<5 ч): {low_ai*100:.1f}% улучшили GPA")
print(f"  • Умеренно ИИ (5-20 ч): {mid_ai*100:.1f}% улучшили GPA")
print(f"  • Много ИИ (>20 ч): {high_ai*100:.1f}% улучшили GPA")
if mid_ai > low_ai and mid_ai > high_ai:
    print("  ✅ Умеренное использование ИИ дает лучшие результаты!")

print("\n📌 ВЫВОД 3: Зависимость от ИИ и запоминание")
corr_ai_skill = df['Perceived_AI_Dependency'].corr(df['Skill_Retention_Score'])
print(f"  • Корреляция между зависимостью от ИИ и запоминанием: {corr_ai_skill:.2f}")
if corr_ai_skill < 0:
    print("  ✅ Чем выше зависимость от ИИ, тем хуже запоминание материала!")
else:
    print("  ✅ Зависимость от ИИ слабо связана с запоминанием")

print("\n📌 ДОПОЛНИТЕЛЬНЫЙ ВЫВОД: Тревожность и ИИ")
anxiety_ai_corr = df['Anxiety_Level_During_Exams'].corr(df['Weekly_GenAI_Hours'])
print(f"  • Корреляция между тревожностью и использованием ИИ: {anxiety_ai_corr:.2f}")
if anxiety_ai_corr > 0:
    print("  ✅ Тревожные студенты чаще используют ИИ")

print("\n" + "="*60)
print("✅ EDA АНАЛИЗ ЗАВЕРШЕН!")
print("="*60)