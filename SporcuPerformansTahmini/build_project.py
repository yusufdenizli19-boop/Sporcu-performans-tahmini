import os
import numpy as np
import pandas as pd
import nbformat as nbf

os.makedirs("SporcuPerformansTahmini", exist_ok=True)
np.random.seed(42)

# 1. Sentetik Sporcu Performans Veri Seti Olusturma
n_athletes = 50
records_per_athlete = 8
n_total = n_athletes * records_per_athlete

sporcu_ids = [f"S{str(i).zfill(3)}" for i in range(1, n_athletes + 1) for _ in range(records_per_athlete)]
yas = np.random.randint(18, 35, size=n_total).astype(float)
boy_cm = np.random.normal(180, 8, size=n_total).round(1)
kilo_kg = np.random.normal(76, 10, size=n_total).round(1)
vo2_max = np.random.normal(58, 6, size=n_total).clip(40, 75).round(1)
haftalik_antrenman_saati = np.random.normal(14, 4.5, size=n_total).clip(3, 28).round(1)
antrenman_yogunlugu = np.random.uniform(3.5, 9.8, size=n_total).round(1)
dinlenme_nabzi = np.random.normal(54, 6, size=n_total).clip(40, 75).round(0)
uyku_saati = np.random.normal(7.5, 0.9, size=n_total).clip(4.5, 10.0).round(1)
gecmis_musabaka_puani = np.random.normal(72, 11, size=n_total).clip(35, 99).round(1)
sakatlik_gun_sayisi = np.random.poisson(3.5, size=n_total).astype(float)

# Performans skoru (gercekci dogrusal + dogrusal olmayan iliski)
performans_skoru = (
    22.0
    + 1.35 * haftalik_antrenman_saati
    - 0.03 * (haftalik_antrenman_saati ** 2)
    + 1.8 * antrenman_yogunlugu
    + 0.35 * vo2_max
    + 1.5 * uyku_saati
    + 0.28 * gecmis_musabaka_puani
    - 0.18 * dinlenme_nabzi
    - 0.65 * sakatlik_gun_sayisi
    + np.random.normal(0, 2.5, size=n_total)
).clip(20, 100).round(2)

df = pd.DataFrame({
    "sporcu_id": sporcu_ids,
    "yas": yas,
    "boy_cm": boy_cm,
    "kilo_kg": kilo_kg,
    "vo2_max": vo2_max,
    "haftalik_antrenman_saati": haftalik_antrenman_saati,
    "antrenman_yogunlugu": antrenman_yogunlugu,
    "dinlenme_nabzi": dinlenme_nabzi,
    "uyku_saati": uyku_saati,
    "gecmis_musabaka_puani": gecmis_musabaka_puani,
    "sakatlik_gun_sayisi": sakatlik_gun_sayisi,
    "performans_skoru": performans_skoru,
})

# Bilincli olarak eksik veri (NaN) ekleme
for col in ["vo2_max", "haftalik_antrenman_saati", "uyku_saati", "dinlenme_nabzi"]:
    idx = np.random.choice(df.index, size=15, replace=False)
    df.loc[idx, col] = np.nan

# Bilincli olarak aykiri deger (outlier) ekleme
df.loc[5, "haftalik_antrenman_saati"] = 65.0
df.loc[12, "dinlenme_nabzi"] = 145.0
df.loc[25, "kilo_kg"] = 195.0

# Bilincli olarak tekrar eden (duplicate) satirlar ekleme
duplicates = df.sample(10, random_state=42)
df = pd.concat([df, duplicates], ignore_index=True)

csv_path = os.path.join("SporcuPerformansTahmini", "sporcu_verisi.csv")
df.to_csv(csv_path, index=False, encoding="utf-8")
print(f"Veri seti olusturuldu: {csv_path} ({df.shape[0]} satir, {df.shape[1]} sutun)")

# 2. Jupyter Notebook (.ipynb) Olusturma
nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
    "# 19. Sporcu Performans Tahmini\n"
    "**Öğrenci:** MUSTAFA YUSUF DENİZLİ — 363425026  \n"
    "**Ders:** Veri Bilimi ve Uygulamalı Makine Öğrenmesi  \n\n"
    "Bu çalışmada antrenman yükü, fiziksel ölçüm verileri ve geçmiş müsabaka istatistikleri kullanılarak "
    "sporcuların performans skorunu tahmin eden uçtan uca bir makine öğrenmesi pipeline'ı geliştirilmiştir."
))

cells.append(nbf.v4.new_markdown_cell(
    "## Aşama 1: Veri Hazırlama ve Temizleme\n"
    "Bu aşamada:\n"
    "- Veri seti yüklenir ve eksik değerler (`NaN`), tekrar eden kayıtlar ve aykırı gözlemler incelenir.\n"
    "- **Tekrar eden kayıtlar:** Modelin aynı gözlemi birden fazla kez öğrenmesini (yanlılık) önlemek için silinir.\n"
    "- **Eksik değerler:** Aykırı değerlere karşı dayanıklı olduğu için sayısal sütunlarda **medyan** ile doldurulur.\n"
    "- **Aykırı değerler:** IQR (Çeyrekler Arası Açıklık) yöntemiyle tespit edilip alt/üst sınırlara baskılanır (capping).\n"
    "- **Özellik Mühendisliği:** Sporcu bazlı ortalama antrenman saati, antrenman verim oranı ve Vücut Kitle İndeksi (BMI) türetilir."
))

cells.append(nbf.v4.new_code_cell(
    "import warnings\n"
    "warnings.filterwarnings('ignore')\n\n"
    "import numpy as np\n"
    "import pandas as pd\n"
    "import matplotlib.pyplot as plt\n"
    "import seaborn as sns\n"
    "import joblib\n\n"
    "from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV\n"
    "from sklearn.preprocessing import StandardScaler, PolynomialFeatures\n"
    "from sklearn.pipeline import Pipeline\n"
    "from sklearn.linear_model import LinearRegression\n"
    "from sklearn.tree import DecisionTreeRegressor\n"
    "from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error\n\n"
    "sns.set_theme(style='whitegrid')\n"
    "df = pd.read_csv('sporcu_verisi.csv')\n"
    "print('İlk boyut:', df.shape)\n"
    "print('\\nEksik değer sayıları:\\n', df.isnull().sum())\n"
    "print('\\nTekrar eden satır sayısı:', df.duplicated().sum())\n"
    "df.head()"
))

cells.append(nbf.v4.new_code_cell(
    "# 1. Tekrar eden satırların temizlenmesi\n"
    "df = df.drop_duplicates().reset_index(drop=True)\n\n"
    "# 2. Eksik değerlerin medyan ile doldurulması\n"
    "numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()\n"
    "for col in numeric_cols:\n"
    "    if df[col].isnull().sum() > 0:\n"
    "        df[col] = df[col].fillna(df[col].median())\n\n"
    "# 3. Aykırı değerlerin IQR yöntemiyle baskılanması (hedef değişken hariç)\n"
    "feature_num_cols = [c for c in numeric_cols if c != 'performans_skoru']\n"
    "for col in feature_num_cols:\n"
    "    q1 = df[col].quantile(0.25)\n"
    "    q3 = df[col].quantile(0.75)\n"
    "    iqr = q3 - q1\n"
    "    lower = q1 - 1.5 * iqr\n"
    "    upper = q3 + 1.5 * iqr\n"
    "    df[col] = df[col].clip(lower, upper)\n\n"
    "# 4. Özellik Mühendisliği (Sporcu bazlı ortalama ve oran özellikleri)\n"
    "df['sporcu_ortalama_antrenman'] = df.groupby('sporcu_id')['haftalik_antrenman_saati'].transform('mean')\n"
    "df['antrenman_verim_orani'] = (df['haftalik_antrenman_saati'] * df['antrenman_yogunlugu']) / df['dinlenme_nabzi']\n"
    "df['bmi'] = df['kilo_kg'] / ((df['boy_cm'] / 100.0) ** 2)\n\n"
    "print('Temizleme sonrası boyut:', df.shape)\n"
    "print('Kalan eksik değer:', df.isnull().sum().sum())\n"
    "df.describe().round(2)"
))

cells.append(nbf.v4.new_markdown_cell(
    "## Aşama 2: İstatistik ve Görselleştirme (EDA)\n"
    "Bu aşamada temel istatistikler (ortalama, medyan, standart sapma), `haftalik_antrenman_saati` ile `performans_skoru` "
    "arasındaki **korelasyon ve kovaryans** hesaplanır; dağılım ve ilişkiler 4 farklı grafikle (Histogram, Boxplot, Heatmap, Scatter) görselleştirilir."
))

cells.append(nbf.v4.new_code_cell(
    "cov_val = df[['haftalik_antrenman_saati', 'performans_skoru']].cov().iloc[0, 1]\n"
    "corr_val = df[['haftalik_antrenman_saati', 'performans_skoru']].corr().iloc[0, 1]\n"
    "print(f'Antrenman Süresi - Performans Skoru Kovaryansı: {cov_val:.4f}')\n"
    "print(f'Antrenman Süresi - Performans Skoru Korelasyonu: {corr_val:.4f}')\n\n"
    "fig, axes = plt.subplots(2, 2, figsize=(14, 10))\n\n"
    "# 1. Histogram\n"
    "sns.histplot(df['performans_skoru'], kde=True, ax=axes[0, 0], color='steelblue')\n"
    "axes[0, 0].set_title('Performans Skoru Dağılımı (Histogram)')\n\n"
    "# 2. Boxplot\n"
    "sns.boxplot(data=df[['haftalik_antrenman_saati', 'antrenman_yogunlugu', 'uyku_saati']], ax=axes[0, 1])\n"
    "axes[0, 1].set_title('Temel Antrenman Değişkenleri (Boxplot)')\n\n"
    "# 3. Heatmap\n"
    "corr_matrix = df.drop(columns=['sporcu_id']).corr()\n"
    "sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', ax=axes[1, 0])\n"
    "axes[1, 0].set_title('Değişkenler Arası Korelasyon Matrisi (Heatmap)')\n\n"
    "# 4. Scatter Plot\n"
    "sns.scatterplot(data=df, x='haftalik_antrenman_saati', y='performans_skoru', hue='antrenman_yogunlugu', palette='viridis', ax=axes[1, 1])\n"
    "axes[1, 1].set_title('Antrenman Saati vs Performans Skoru (Scatter)')\n\n"
    "plt.tight_layout()\n"
    "plt.savefig('eda_grafikleri.png', dpi=150)\n"
    "plt.show()"
))

cells.append(nbf.v4.new_markdown_cell(
    "## Aşama 3: Modelleme (Eğitim) ve Veri Sızıntısı Kontrolü\n"
    "Veri seti %80 eğitim, %20 test olarak ayrılır. Ölçeklendirme (`StandardScaler`) yalnızca eğitim setine `fit` edilerek "
    "**veri sızıntısı (data leakage)** önlenir. En az 3 farklı algoritma eğitilir:\n"
    "1. Doğrusal Regresyon (`LinearRegression`)\n"
    "2. Polinomsal Regresyon (`PolynomialFeatures(degree=2)` + `LinearRegression`)\n"
    "3. Karar Ağacı Regresörü (`DecisionTreeRegressor`)"
))

cells.append(nbf.v4.new_code_cell(
    "feature_cols = [\n"
    "    'yas', 'boy_cm', 'kilo_kg', 'vo2_max', 'haftalik_antrenman_saati',\n"
    "    'antrenman_yogunlugu', 'dinlenme_nabzi', 'uyku_saati',\n"
    "    'gecmis_musabaka_puani', 'sakatlik_gun_sayisi',\n"
    "    'sporcu_ortalama_antrenman', 'antrenman_verim_orani', 'bmi'\n"
    "]\n\n"
    "X = df[feature_cols]\n"
    "y = df['performans_skoru']\n\n"
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n\n"
    "models = {\n"
    "    'Doğrusal Regresyon': Pipeline([\n"
    "        ('scaler', StandardScaler()),\n"
    "        ('reg', LinearRegression())\n"
    "    ]),\n"
    "    'Polinomsal Regresyon (d=2)': Pipeline([\n"
    "        ('scaler', StandardScaler()),\n"
    "        ('poly', PolynomialFeatures(degree=2, include_bias=False)),\n"
    "        ('reg', LinearRegression())\n"
    "    ]),\n"
    "    'Karar Ağacı Regresörü': Pipeline([\n"
    "        ('scaler', StandardScaler()),\n"
    "        ('reg', DecisionTreeRegressor(random_state=42))\n"
    "    ])\n"
    "}\n\n"
    "results = []\n"
    "for name, pipe in models.items():\n"
    "    pipe.fit(X_train, y_train)\n"
    "    y_pred_train = pipe.predict(X_train)\n"
    "    y_pred_test = pipe.predict(X_test)\n"
    "    results.append({\n"
    "        'Model': name,\n"
    "        'Train R2': r2_score(y_train, y_pred_train),\n"
    "        'Test R2': r2_score(y_test, y_pred_test),\n"
    "        'Test MAE': mean_absolute_error(y_test, y_pred_test),\n"
    "        'Test RMSE': np.sqrt(mean_squared_error(y_test, y_pred_test))\n"
    "    })\n\n"
    "results_df = pd.DataFrame(results).round(4)\n"
    "results_df"
))

cells.append(nbf.v4.new_markdown_cell(
    "## Aşama 4: Değerlendirme, Çapraz Doğrulama ve Hiperparametre Ayarı\n"
    "- 5-Katlı Çapraz Doğrulama (Cross-Validation) ile modellerin genelleme başarısı ve overfitting durumu kontrol edilir.\n"
    "- Karar Ağacı Regresörü üzerinde `GridSearchCV` ile hiperparametre optimizasyonu yapılır.\n"
    "- En yüksek test performansına sahip model `en_iyi_model.joblib` olarak kaydedilir."
))

cells.append(nbf.v4.new_code_cell(
    "print('--- 5-Katlı Çapraz Doğrulama (R2) ---')\n"
    "for name, pipe in models.items():\n"
    "    cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring='r2')\n"
    "    print(f'{name}: Ortalama R2 = {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})')\n\n"
    "# Karar Agaci icin Hiperparametre Optimizasyonu\n"
    "dt_pipe = Pipeline([\n"
    "    ('scaler', StandardScaler()),\n"
    "    ('reg', DecisionTreeRegressor(random_state=42))\n"
    "])\n"
    "param_grid = {\n"
    "    'reg__max_depth': [3, 5, 7, 10],\n"
    "    'reg__min_samples_split': [2, 5, 10],\n"
    "    'reg__min_samples_leaf': [1, 2, 4]\n"
    "}\n"
    "grid = GridSearchCV(dt_pipe, param_grid, cv=5, scoring='r2', n_jobs=-1)\n"
    "grid.fit(X_train, y_train)\n"
    "print('\\nEn iyi Karar Ağacı parametreleri:', grid.best_params_)\n"
    "dt_best_pred = grid.best_estimator_.predict(X_test)\n"
    "print(f'Optimize Karar Ağacı Test R2: {r2_score(y_test, dt_best_pred):.4f}')\n\n"
    "# Tum adaylar arasindan en iyi modeli secip kaydetme\n"
    "candidates = {\n"
    "    'Doğrusal Regresyon': models['Doğrusal Regresyon'],\n"
    "    'Polinomsal Regresyon (d=2)': models['Polinomsal Regresyon (d=2)'],\n"
    "    'Optimize Karar Ağacı': grid.best_estimator_\n"
    "}\n"
    "best_name = max(candidates, key=lambda k: r2_score(y_test, candidates[k].predict(X_test)))\n"
    "best_model = candidates[best_name]\n"
    "joblib.dump({'model': best_model, 'features': feature_cols}, 'en_iyi_model.joblib')\n"
    "print(f'\\nSeçilen ve kaydedilen en iyi model: {best_name} -> en_iyi_model.joblib')"
))

cells.append(nbf.v4.new_markdown_cell(
    "## Aşama 5: Sunum ve API Entegrasyonu\n"
    "Kaydedilen `en_iyi_model.joblib` modeli `api.py` dosyasındaki FastAPI servisi üzerinden `/predict` uç noktası ile sunulmaktadır."
))

nb["cells"] = cells
nb_path = os.path.join("SporcuPerformansTahmini", "Sporcu_Performans_Tahmini.ipynb")
with open(nb_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook olusturuldu: {nb_path}")
