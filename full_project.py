import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import os

# Налаштування стилю
sns.set(style="whitegrid")

# --- ЧАСТИНА 1: ГЕНЕРАЦІЯ ДАНИХ ---
def generate_data(num_students=100, num_logs=5000):
    print("--- 1. ГЕНЕРАЦІЯ ДАНИХ ---")
    np.random.seed(42)
    student_ids = np.arange(1001, 1001 + num_students)
    start_date = datetime(2025, 9, 1)
    end_date = datetime(2025, 12, 25)
    days_range = (end_date - start_date).days

    data = []
    resources = {
        'CS': ['Python Basics', 'Data Science Intro', 'Algorithms'],
        'Math': ['Calculus I', 'Linear Algebra', 'Statistics'],
        'History': ['World History', 'History of Ukraine'],
        'Physics': ['General Physics', 'Mechanics']
    }

    for _ in range(num_logs):
        stu_id = np.random.choice(student_ids)
        random_day = np.random.randint(0, days_range)
        date = start_date + timedelta(days=random_day)
        
        # Імітація сесії (більше активності в грудні)
        if date.month == 12 and np.random.random() > 0.3:
            random_day = np.random.randint(days_range - 25, days_range)
            date = start_date + timedelta(days=random_day)

        action = np.random.choice(['view', 'download', 'search', 'login'], p=[0.4, 0.2, 0.1, 0.3])
        cat = np.random.choice(list(resources.keys()), p=[0.5, 0.2, 0.1, 0.2])
        res_name = np.random.choice(resources[cat]) if action in ['view', 'download'] else None

        data.append([stu_id, date, action, cat, res_name])

    df = pd.DataFrame(data, columns=['student_id', 'timestamp', 'action', 'category', 'resource_name'])
    
    # Зберігаємо файл, щоб він фізично існував
    df.to_csv('library_logs.csv', index=False)
    print(f"Файл 'library_logs.csv' успішно створено ({len(df)} записів).")
    return df

# --- ЧАСТИНА 2: АНАЛІЗ ---
def analyze_data(df):
    print("\n--- 2. АНАЛІЗ ДАНИХ ---")
    
    # Визначаємо "сьогодні"
    snapshot_date = df['timestamp'].max() + timedelta(days=1)
    
    # RFM Аналіз
    rfm = df.groupby('student_id').agg({
        'timestamp': lambda x: (snapshot_date - x.max()).days,
        'action': 'count'
    })
    
    # Додаємо завантаження
    downloads = df[df['action'] == 'download'].groupby('student_id')['action'].count()
    rfm['Downloads'] = downloads.fillna(0)
    rfm.rename(columns={'timestamp': 'Recency', 'action': 'Frequency'}, inplace=True)
    
    # Розрахунок UES (User Engagement Score)
    r_norm = 1 - (rfm['Recency'] / rfm['Recency'].max())
    f_norm = rfm['Frequency'] / rfm['Frequency'].max()
    d_norm = rfm['Downloads'] / rfm['Downloads'].max()
    rfm['UES_Score'] = (0.2 * r_norm + 0.5 * f_norm + 0.3 * d_norm) * 100
    
    return rfm

# --- ЧАСТИНА 3: КЛАСТЕРИЗАЦІЯ ---
def cluster_students(rfm):
    print("\n--- 3. КЛАСТЕРИЗАЦІЯ ---")
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency', 'Downloads']])
    
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)
    
    print("Середні показники по кластерах:")
    print(rfm.groupby('Cluster')[['Recency', 'Frequency', 'Downloads', 'UES_Score']].mean())
    return rfm

# --- ЧАСТИНА 4: ВІЗУАЛІЗАЦІЯ ---
def visualize(rfm):
    print("\n--- 4. ВІЗУАЛІЗАЦІЯ ---")
    
    # Графік кластерів
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=rfm, x='Frequency', y='Downloads', hue='Cluster', palette='viridis', s=100)
    plt.title('Кластеризація студентів')
    try:
        plt.savefig('cluster_plot.png')
        print("Графік 'cluster_plot.png' збережено.")
    except:
        print("Не вдалося зберегти графік (перевірте права доступу).")
    plt.show()

# --- ГОЛОВНИЙ ЗАПУСК ---
if __name__ == "__main__":
    # 1. Генеруємо (або завантажуємо)
    df = generate_data()
    
    # 2. Аналізуємо
    rfm_data = analyze_data(df)
    
    # 3. Кластеризуємо
    rfm_data = cluster_students(rfm_data)
    
    # 4. Показуємо відтік
    churn_count = rfm_data[rfm_data['Recency'] > 30].shape[0]
    print(f"\nКількість студентів у зоні ризику (Churn): {churn_count}")
    
    # 5. Малюємо
    visualize(rfm_data)
    
    # 6. Зберігаємо звіт
    rfm_data.to_csv('final_report.csv')
    print("\nФінальний звіт збережено у 'final_report.csv'")