# Makine Öğrenmesi Model Karşılaştırma ve Optimizasyon Projesi

Bu çalışmanın amacı, çeşitli regresyon modellerinin performanslarını analiz etmek, Optuna ile sistematik hiperparametre optimizasyonu yapmak ve elde edilen sonuçları CSV formatında saklamaktır.
Çalışma, en yüksek doğruluk oranına ulaşan modellerin tespit edilmesini ve sürecin yeniden üretilebilirliğini sağlamayı hedeflemektedir.

[House Prices 2023 Dataset](https://www.gigasheet.com/sample-data/house-prices-2023-dataset)


---

## Özellikler
- Birden fazla modelin karşılaştırılması (Random Forest, XGBoost, LightGBM, vb.)
- Performans metrikleri: Log RMSE, Real RMSE, R², Accuracy (%)
- Optuna ile otomatik hiperparametre optimizasyonu
- Sonuçların CSV’ye kaydedilmesi (accuracy yüksekten düşüğe sıralı)
- Aynı modelin tekrar çalıştırılmasında eski kaydın güncellenmesi
- Logging sistemi ile tüm sürecin kayıt altına alınması
---


## Model Karşılaştırma Sonuçları

| Model | Log RMSE | Real RMSE | R² | Accuracy (%) [R<sup>2</sup>x100]|
|-------|----------|-----------|----|--------------|
| LightGBM (Optuna) | 0.2713 | 3,664,234.48 | 0.8653 | 86.53 |
| Stacking Model (RF + XGB + LGBM) | 0.2701 | 3,664,465.94 | 0.8653 | 86.53 |
| XGBoost (Optuna) | 0.2721 | 3,687,558.22 | 0.8636 | 86.36 |
| LightGBM (Optimized) | 0.2737 | 3,702,649.27 | 0.8625 | 86.25 |
| XGBoost (Optimized) | 0.2738 | 3,721,975.30 | 0.8610 | 86.10 |
| Random Forest (Optimized) | 0.2742 | 3,743,203.09 | 0.8595 | 85.95 |
| RandomForest (Optuna) | 0.2734 | 3,743,354.59 | 0.8594 | 85.94 |
| Random Forest | 0.2820 | 3,781,050.52 | 0.8566 | 85.66 |
| XGBoost | 0.2848 | 3,929,854.12 | 0.8451 | 84.51 |
| LightGBM | 0.2856 | 3,943,236.16 | 0.8440 | 84.40 |
| HistGradientBoosting | 0.2882 | 3,985,572.89 | 0.8407 | 84.07 |
| KNN Regressor | 0.3062 | 4,044,906.62 | 0.8359 | 83.59 |
| CatBoost | 0.3124 | 4,415,666.99 | 0.8044 | 80.44 |
| Gradient Boosting | 0.3260 | 4,576,715.63 | 0.7899 | 78.99 |
| AdaBoost | 0.5264 | 8,789,684.12 | 0.2250 | 22.50 |
| ElasticNet | 0.4512 | 16,545,782.41 | -1.7461 | -174.61 |
| Linear Regression | 0.4219 | 18,675,986.61 | -2.4987 | -249.87 |


---

## Desteklenen Modeller
- Linear Regression
- Random Forest Regressor
- XGBoost Regressor
- LightGBM Regressor
- CatBoost Regressor
- Gradient Boosting
- AdaBoost
- KNN Regressor
- HistGradientBoosting
- ElasticNet

---

## Kullanılan Kütüphaneler
- **scikit-learn** – Modelleme ve değerlendirme
- **xgboost** – XGBoost modeli
- **lightgbm** – LightGBM modeli
- **catboost** – CatBoost modeli
- **optuna** – Hiperparametre optimizasyonu
- **pandas, numpy** – Veri işleme
- **logging** – Süreç kaydı
