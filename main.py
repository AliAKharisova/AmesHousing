import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

# ==================== 1. ЗАГРУЗКА ====================
df = pd.read_csv("AmesHousing [fHKj7h].csv")
print("Форма данных:", df.shape)

# ==================== 2. ПРОПУСКИ ====================
for col in ['Alley', 'Pool QC', 'Fence']:
    if col in df.columns:
        df[col] = df[col].fillna("None")
for col in ['Bsmt Full Bath', 'Garage Area']:
    if col in df.columns:
        df[col] = df[col].fillna(0)
if 'Lot Frontage' in df.columns and 'Neighborhood' in df.columns:
    df['Lot Frontage'] = df.groupby('Neighborhood')['Lot Frontage'].transform(lambda x: x.fillna(x.median()))

num_cols = df.select_dtypes(include=['int64', 'float64']).columns
cat_cols = df.select_dtypes(include=['object']).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())
for col in cat_cols:
    df[col] = df[col].fillna("Unknown")
print("Пропуски обработаны.")

# ==================== 3. НОВЫЕ ПРИЗНАКИ ====================
df['Age_at_sale'] = df['Yr Sold'] - df['Year Built']
df['Years_since_remod'] = df['Yr Sold'] - df['Year Remod/Add']
print("Признаки возраста и ремонта добавлены.")

# ==================== 4. ONE-HOT ENCODING ====================
cat_features = [c for c in cat_cols if c not in ['PID', 'Order', 'Mo Sold', 'Yr Sold']]
preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_features),
    ('num', 'passthrough', num_cols)
])
X_processed = preprocessor.fit_transform(df)
print(f"Признаков после обработки: {X_processed.shape[1]}")

# ==================== 5. RIDGE + ТОП-10 ====================
y = df['SalePrice']
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)

feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(cat_features)
all_names = list(feature_names) + list(num_cols)
coef_abs = np.abs(ridge.coef_)
top_idx = np.argsort(coef_abs)[-10:][::-1]
print("\n=== ТОП-10 ВАЖНЫХ ПРИЗНАКОВ ===")
for i in top_idx:
    print(f"{all_names[i]}: {ridge.coef_[i]:.2f}")

# ==================== 6. ГРАФИК ====================
plt.figure(figsize=(8,5))
sns.scatterplot(x=df['Gr Liv Area'], y=df['SalePrice'], alpha=0.5)
plt.xlabel('Gr Liv Area (жилая площадь)')
plt.ylabel('SalePrice (цена)')
plt.title('Зависимость цены от площади')
plt.grid(True)
plt.show()

# ==================== 7. АНОМАЛИИ ====================
iso = IsolationForest(contamination=0.1, random_state=42)
outliers = iso.fit_predict(X_processed)
df['Anomaly'] = (outliers == -1).astype(int)
print(f"\nАномалий: {df['Anomaly'].sum()} ({df['Anomaly'].mean()*100:.1f}%)")

# ==================== 8. КЛАСТЕРИЗАЦИЯ ====================
num_feat = [c for c in num_cols if c not in ['PID', 'Order', 'SalePrice']]
X_clust = df[num_feat].copy()
X_clust_scaled = StandardScaler().fit_transform(X_clust)

sil_scores = []
k_range = range(2, 11)
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_clust_scaled)
    sil_scores.append(silhouette_score(X_clust_scaled, labels))

optimal_k = np.argmax(sil_scores) + 2
print(f"\n=== КЛАСТЕРИЗАЦИЯ ===")
print(f"Оптимальное количество кластеров: k = {optimal_k}")
print(f"Силуэтный коэффициент: {max(sil_scores):.3f}")

kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_clust_scaled)
print("Распределение домов по кластерам:")
print(df['Cluster'].value_counts().sort_index())

# ==================== 9. PCA + РЕГРЕССИЯ ====================
pca = PCA(n_components=20, random_state=42)
X_pca = pca.fit_transform(X_clust_scaled)
X_train_pca, X_test_pca, y_train_pca, y_test_pca = train_test_split(X_pca, y, test_size=0.2, random_state=42)
ridge_pca = Ridge(alpha=1.0).fit(X_train_pca, y_train_pca)
y_pred_pca = ridge_pca.predict(X_test_pca)
print(f"\n=== PCA + РЕГРЕССИЯ ===")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test_pca, y_pred_pca)):.0f}, R2: {r2_score(y_test_pca, y_pred_pca):.3f}")

# ==================== 10. ДИНАМИКА ЦЕН ====================
yearly = df.groupby('Yr Sold')['SalePrice'].mean()
monthly = df.groupby('Mo Sold')['SalePrice'].mean()
crisis = yearly.loc[2008] / yearly.loc[2007] - 1

print("\n=== ДИНАМИКА ЦЕН ===")
print("Средняя цена по годам:")
print(yearly.round(0))
print("\nСредняя цена по месяцам:")
print(monthly.round(0))
print(f"\nПадение цен в 2008 году относительно 2007: {crisis*100:.1f}%")

plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(yearly.index, yearly.values, 'o-')
plt.xlabel('Год продажи')
plt.ylabel('Средняя цена')
plt.title('Динамика цен по годам')
plt.grid(True)

plt.subplot(1,2,2)
plt.plot(monthly.index, monthly.values, 'o-')
plt.xlabel('Месяц продажи')
plt.ylabel('Средняя цена')
plt.title('Сезонность цен')
plt.grid(True)
plt.tight_layout()
plt.show()

print("\n✅ Анализ завершён! Задание выполнено.")