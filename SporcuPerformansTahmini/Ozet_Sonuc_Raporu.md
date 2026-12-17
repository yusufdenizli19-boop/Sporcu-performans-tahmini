# 19. Sporcu Performans Tahmini — Özet Sonuç Raporu

**Öğrenci:** MUSTAFA YUSUF DENİZLİ — 363425026  
**Ders:** Veri Bilimi ve Uygulamalı Makine Öğrenmesi  

## 1. Proje Özeti
Bu projede sporcuların antrenman yükü, fiziksel ölçüm verileri ve geçmiş müsabaka istatistikleri kullanılarak performans skorlarını tahmin eden uçtan uca bir makine öğrenmesi sistemi geliştirilmiştir.

## 2. Teslim Edilen Dosyalar
- [Sporcu_Performans_Tahmini.ipynb](file:///C:/Users/USER/source/repos/WindowsFormsApp1/SporcuPerformansTahmini/Sporcu_Performans_Tahmini.ipynb): Tüm 5 aşamayı (Veri Hazırlama, EDA, Modelleme, Değerlendirme/CV/Hiperparametre Ayarı, Model Kaydetme) içeren açıklamalı ve çalıştırılmış Jupyter Notebook.
- [sporcu_verisi.csv](file:///C:/Users/USER/source/repos/WindowsFormsApp1/SporcuPerformansTahmini/sporcu_verisi.csv): 50 sporcuya ait 410 satırlık (eksik, tekrarlı ve aykırı değerler içeren) ham veri seti.
- [en_iyi_model.joblib](file:///C:/Users/USER/source/repos/WindowsFormsApp1/SporcuPerformansTahmini/en_iyi_model.joblib): Eğitim/test ayrımı ve çapraz doğrulama sonrasında seçilen en iyi regresyon modeli.
- [api.py](file:///C:/Users/USER/source/repos/WindowsFormsApp1/SporcuPerformansTahmini/api.py): FastAPI tabanlı tahmin servisi (`GET /`, `POST /predict`).
- [eda_grafikleri.png](file:///C:/Users/USER/source/repos/WindowsFormsApp1/SporcuPerformansTahmini/eda_grafikleri.png): Histogram, Boxplot, Heatmap ve Scatter grafiklerini içeren EDA görselleştirmesi.
- [requirements.txt](file:///C:/Users/USER/source/repos/WindowsFormsApp1/SporcuPerformansTahmini/requirements.txt): Gerekli Python kütüphaneleri.

## 3. Uygulanan 5 Aşamalı İş Akışı
1. **Veri Hazırlama ve Temizleme:** Tekrar eden 10 kayıt silindi; eksik değerler medyan ile dolduruldu; aykırı değerler IQR yöntemiyle baskılandı. Sporcu bazlı ortalama antrenman saati (`sporcu_ortalama_antrenman`), `antrenman_verim_orani` ve `bmi` özellikleri türetildi.
2. **İstatistik ve Görselleştirme (EDA):** Antrenman süresi ile performans skoru arasındaki kovaryans ve korelasyon hesaplandı; Histogram, Boxplot, Heatmap ve Scatter grafikleri `eda_grafikleri.png` olarak kaydedildi.
3. **Modelleme ve Sızıntı Kontrolü:** Veri %80 eğitim / %20 test olarak ayrıldı. `StandardScaler` yalnızca eğitim verisine `fit` edilerek veri sızıntısı önlendi. Doğrusal Regresyon, Polinomsal Regresyon (d=2) ve Karar Ağacı Regresörü eğitildi.
4. **Değerlendirme ve İyileştirme:** Modeller `R²`, `MAE` ve `RMSE` metrikleriyle değerlendirildi; 5-Katlı Çapraz Doğrulama (Cross-Validation) ile overfitting kontrolü yapıldı ve Karar Ağacı üzerinde `GridSearchCV` ile hiperparametre optimizasyonu uygulandı. En iyi model `en_iyi_model.joblib` olarak kaydedildi.
5. **Sunum ve API Entegrasyonu:** `api.py` üzerinden `/predict` uç noktası ile canlı tahmin servisi sunuldu ve `TestClient` ile doğrulandı.

## 4. API Çalıştırma ve Demo
```powershell
cd SporcuPerformansTahmini
uvicorn api:app --reload
```
Ardından tarayıcıdan `http://127.0.0.1:8000/docs` adresine giderek `/predict` uç noktasını etkileşimli olarak test edebilirsiniz.
