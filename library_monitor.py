import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import os

# Створюємо папку для результатів, якщо її немає
if not os.path.exists('output'):
    os.makedirs('output')

# Налаштування стилю графіків
sns.set(style="whitegrid")

# --- ЧАСТИНА 1: ГЕНЕРАЦІЯ ДАНИХ (Data Understanding) ---
def generate_library_logs(num_students=100, num_logs=3000):
    print("--- 1. ГЕНЕРАЦІЯ ЛОГІВ БІБЛІОТЕКИ ---")
    np.random.seed(42)
    
    student_ids = np.arange(1001, 1001 + num_students)
    start_date = datetime(2025, 9, 1)
    end_date = datetime(2025, 12, 20)
    days_range = (end_date - start_date).days

    resources = {
        'Technical': ['Python Intro', 'Data Mining', 'Calculus', 'Physics'],
        'Humanities': ['History', 'Philosophy', 'Psychology'],
        'Fiction': ['1984', 'Kobzar', 'Harry Potter']
    }
    
    data = []

    # Призначаємо кожному студенту "тип поведінки" для реалістичності
    # 0: Відмінник (багато читає, регулярно)
    # 1: Ситуативний (читає перед екзаменами)
    # 2: Ризиковий (майже не заходить)
    student_types = np.random.choice([0, 1, 2], size=num_students, p=[0.25, 0.55, 0.20])
    student_map = dict(zip(student_ids, student_types))

    for _ in range(num_logs):
        stu_id = np.random.choice(student_ids)
        stu_type = student_map[stu_id]
        
        # Логіка дати візиту
        random_day = np.random.randint(0, days_range)
        current_date = start_date + timedelta(days=random_day)
        
        # Модифікатори поведінки
        if stu_type == 2 and np.random.random() > 0.1: continue # Ризикові рідко генерують логи
        if stu_type == 1 and (current_date.month != 12 and np.random.random() > 0.3): continue # Ситуативні лінуються до грудня
        
        # Логіка сесії
        cat = np.random.choice(list(resources.keys()))
        res_id = np.random.choice(resources[cat])
        
        # Тривалість сесії (хв) та сторінки
        if stu_type == 0:
            duration = int(np.random.normal(60, 15)) # ~60 хв
        elif stu_type == 1:
            duration = int(np.random.normal(30, 10)) # ~30 хв
        else:
            duration = int(np.random.normal(5, 2))   # ~5 хв (зайшов і вийшов)
            
        duration = max(1, duration) # Мінімум 1 хв
        pages = int(duration * 0.5 + np.random.randint(-5, 5)) # Приблизно 0.5 сторінки за хвилину
        pages = max(0, pages)

        data.append([stu_id, current_date, res_id, cat, duration, pages])

    df = pd.DataFrame(data, columns=['student_id', 'access_date', 'resource_id', 'category', 'session_duration', 'pages_read'])
    
    # Сортуємо за датою
    df = df.sort_values('access_date')
    
    filename = 'library_logs.csv'
    df.to_csv(filename, index=False)
    print(f"Файл '{filename}' успішно створено ({len(df)} записів).")
    return df

# --- ЧАСТИНА 2: АГРЕГАЦІЯ ТА ПРОФІЛЮВАННЯ (Data Preparation) ---
def analyze_profiles(df):
    print("\n--- 2. ПРОФІЛЮВАННЯ КОРИСТУВАЧІВ ---")
    
    snapshot_date = df['access_date'].max() + timedelta(days=1)
    
    # Агрегація по студентах
    profiles = df.groupby('student_id').agg({
        'session_duration': 'sum',       # Загальний час навчання
        'pages_read': 'sum',             # Загальна кількість сторінок
        'access_date': ['count', lambda x: (snapshot_date - x.max()).days] # К-сть візитів та давність
    })
    
    # Вирівнювання колонок
    profiles.columns = ['Total_Duration', 'Total_Pages', 'Total_Visits', 'Recency_Days']
    profiles = profiles.reset_index()
    
    # Розрахунок середнього часу на візит
    profiles['Avg_Session_Time'] = profiles['Total_Duration'] / profiles['Total_Visits']
    
    return profiles

# --- ЧАСТИНА 3: КЛАСТЕРИЗАЦІЯ (Modeling) ---
def cluster_students(profiles):
    print("\n--- 3. СЕГМЕНТАЦІЯ СТУДЕНТІВ (K-MEANS) ---")
    
    # Нормалізація даних для алгоритму
    scaler = StandardScaler()
    features = ['Total_Duration', 'Total_Pages', 'Recency_Days']
    data_scaled = scaler.fit_transform(profiles[features])
    
    # K-Means на 3 кластери (Відмінники, Середні/Ситуативні, Ризикові)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    profiles['Cluster'] = kmeans.fit_predict(data_scaled)
    
    # Присвоєння зрозумілих назв кластерам на основі середнього Total_Duration
    # Знаходимо середнє значення duration для кожного кластера
    cluster_means = profiles.groupby('Cluster')['Total_Duration'].mean().sort_values()
    
    # Мапінг: найменше -> Risk, середнє -> Exam/Medium, найбільше -> Active
    cluster_map = {
        cluster_means.index[0]: 'Risk Group',
        cluster_means.index[1]: 'Exam Driven',
        cluster_means.index[2]: 'High Engagement'
    }
    profiles['Segment_Name'] = profiles['Cluster'].map(cluster_map)
    
    print("Статистика по сегментах:")
    print(profiles.groupby('Segment_Name')[['Total_Duration', 'Total_Pages', 'Recency_Days']].mean())
    
    return profiles

# --- ЧАСТИНА 4: ВІЗУАЛІЗАЦІЯ ТА ЗВІТНІСТЬ (Evaluation) ---
def create_visualizations(df_logs, df_profiles):
    print("\n--- 4. ГЕНЕРАЦІЯ ГРАФІКІВ ---")
    
    # 1. Scatter Plot: Час навчання vs Кількість сторінок
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df_profiles, 
        x='Total_Duration', 
        y='Total_Pages', 
        hue='Segment_Name', 
        style='Segment_Name',
        palette='deep',
        s=100
    )
    plt.title('Сегментація студентів за активністю')
    plt.xlabel('Загальний час у бібліотеці (хв)')
    plt.ylabel('Прочитано сторінок')
    plt.savefig('output/student_clusters.png')
    print("-> Збережено 'output/student_clusters.png'")
    
    # 2. Time Series: Активність по тижнях
    df_logs['Week'] = df_logs['access_date'].dt.isocalendar().week
    weekly_activity = df_logs.groupby('Week')['student_id'].nunique()
    
    plt.figure(figsize=(10, 5))
    weekly_activity.plot(kind='line', marker='o', color='green')
    plt.title('Кількість унікальних студентів за тиждень (Trend Analysis)')
    plt.ylabel('Студенти')
    plt.grid(True)
    plt.savefig('output/weekly_trend.png')
    print("-> Збережено 'output/weekly_trend.png'")

# --- ГОЛОВНИЙ БЛОК ---
if __name__ == "__main__":
    # 1. Генерація "сирих" даних
    logs_df = generate_library_logs()
    
    # 2. Агрегація
    profiles_df = analyze_profiles(logs_df)
    
    # 3. Моделювання
    profiles_df = cluster_students(profiles_df)
    
    # 4. Визначення студентів на відрахування (Churn Analysis)
    # Критерій: "Risk Group" АБО не заходили більше 45 днів
    churn_risk = profiles_df[
        (profiles_df['Segment_Name'] == 'Risk Group') | 
        (profiles_df['Recency_Days'] > 45)
    ]
    print(f"\n[CHURN ALERT] Кількість студентів у зоні високого ризику: {len(churn_risk)}")
    print("ID студентів:", churn_risk['student_id'].values[:10], "...")
    
    # 5. Візуалізація
    create_visualizations(logs_df, profiles_df)
    
    # 6. Експорт фінального звіту
    profiles_df.to_csv('output/student_segments.csv', index=False)
    print("\nФінальний звіт збережено у 'output/student_segments.csv'")