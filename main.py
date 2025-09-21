import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from datetime import datetime
import json

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression, ElasticNet
from sklearn.ensemble import (
    RandomForestRegressor, 
    GradientBoostingRegressor, 
    AdaBoostRegressor, 
    HistGradientBoostingRegressor,
    StackingRegressor
    )
    
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.neighbors import KNeighborsRegressor


RESULTS_CSV = f"model_result_summary_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.csv"

log_filename = f"model_logs/model_log_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"
logging.basicConfig(
    filename=log_filename,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    encoding="utf-8"
    )
logging.info("=== MODEL DEĞERLENDİRME BAŞLADI ===")

def save_results_csv(results, path = RESULTS_CSV):
    df = pd.DataFrame(results)
    if not df.empty:
        df = df.sort_values(by="Accuracy (%)", ascending=False)
        df.to_csv(path, index=False)
        logging.info(f"Sonuçlar CSV dosyasına yazıldı: {path} | {len(df)} satır")

def preprocess_data(df):
    df = df[df["purpose"] == "For Sale"].drop(columns=["Unnamed: 0", "purpose"])
    df = df[df["Area_in_Marla"] > 0]
    df = pd.get_dummies(df, columns=["property_type","city"], drop_first=True)
    df["rooms"] = df["baths"] + df["bedrooms"]
    df.drop(columns=["baths","bedrooms"], inplace=True)
    
    loc_counts = df["location"].value_counts()
    frequent_locs = loc_counts[loc_counts >= 10].index
    df["simple_location"] = df["location"].apply(lambda x: x if x in frequent_locs else "Other")
    location_target = df.groupby("simple_location")["price"].mean()
    df["location_encoded"] = df["simple_location"].map(location_target)
    df.drop(columns=["location","simple_location"], inplace = True)
    
    df["price_log"] = np.log1p(df["price"])
    return df

def evaluate_model(model, X_train, X_test, y_train, y_test, name, params=None):
    try:
        model.fit(X_train, y_train)
        y_pred_log = model.predict(X_test)
        
        log_rmse = np.sqrt(mean_squared_error(y_test, y_pred_log))
        y_pred_real = np.expm1(y_pred_log)
        y_test_real = np.expm1(y_test)
        real_rmse = np.sqrt(mean_squared_error(y_test_real, y_pred_real))
        r2 = r2_score(y_test_real, y_pred_real)
        
        logging.info(f"{name} | Log RMSE: {log_rmse:.4f} | Real RMSE: {real_rmse:,.0f} | R2: {r2:.4f} | Accuracy: %{r2*100:.2f}")
        
        results.append({
            "Model": name,
            "Log RMSE": log_rmse,
            "Real RMSE": real_rmse,
            "R2 Score": r2,
            "Accuracy (%)": r2*100,
            "Params": json.dumps(params) if params else ""
            })
        
        save_results_csv(results)
        
    except Exception as e:
        logging.error(f"{name} modeli değerlendirirken hata oluştu: {str(e)}")
        
    
def plot_distribution(df, col, bins=100):
    plt.figure(figsize=(10,5))
    sns.histplot(df[col],bins=bins,kde=True)
    plt.title(f"{col} Dağılımı")
    plt.xlabel(col)
    plt.tight_layout()
    plt.show()
    
def plot_models_accuracy(results):
    plt.figure(figsize=(10,6))
    sns.barplot(data=results, x="Accuracy (%)", y="Model",palette="viridis")
    plt.title("Modellerin Doğruluk Karşılaştırması (R2 Skoru)")
    plt.xlabel("Accuracy (%)")
    plt.ylabel("Model")
    plt.xlim(0,100)
    plt.tight_layout()
    plt.show()
    
results=[]

df = pd.read_csv("house_prices_2023.csv")
df = preprocess_data(df)
     
    
X = df.drop(columns=["price", "price_log"])
y = df["price_log"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    

    
evaluate_model(LinearRegression(), X_train, X_test, y_train, y_test, "Linear Regression")
evaluate_model(RandomForestRegressor(n_estimators=100,random_state=42), X_train, X_test, y_train, y_test, "Random Forest")
evaluate_model(XGBRegressor(n_estimators=100,learning_rate=0.1, random_state=42), X_train, X_test, y_train, y_test, "XGBoost")
evaluate_model(LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=42), X_train, X_test, y_train, y_test, "LightGBM")
evaluate_model(CatBoostRegressor(verbose=0,n_estimators=100,learning_rate=0.1,random_state=42), X_train, X_test, y_train, y_test, "Cat Boost")
evaluate_model(KNeighborsRegressor(n_neighbors=5), X_train, X_test, y_train, y_test, "KNN Regressor")
evaluate_model(GradientBoostingRegressor(n_estimators=100,learning_rate=0.1,random_state=42), X_train, X_test, y_train, y_test, "Gradient Boosting")
evaluate_model(AdaBoostRegressor(n_estimators=100,learning_rate=0.1,random_state=42), X_train, X_test, y_train, y_test, "AdaBoost")
evaluate_model(HistGradientBoostingRegressor(random_state=42), X_train, X_test, y_train, y_test, "HistGradientBoosting")
evaluate_model(ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42), X_train, X_test, y_train, y_test, "ElasticNet")



results_df = pd.DataFrame(results).sort_values(by="Accuracy (%)", ascending=False)
print(results_df)


logging.info("=== MODEL DEĞERLENDİRME TAMAMLANDI ===")


# %% Optimization (RandomForest)
rf_param_grid = {
    "n_estimators":[100,200,300],
    "max_depth":[None, 10,20,30],
    "min_samples_split":[2,5,10],
    "min_samples_leaf":[1,2,4],
    "max_features":["sqrt","log2"]
    }

rf = RandomForestRegressor(random_state=42)

rf_grid_search = GridSearchCV(
    estimator = rf,
    param_grid = rf_param_grid,
    scoring="neg_root_mean_squared_error",
    cv=3,
    n_jobs=-1,
    verbose=2,
    error_score='raise'
    )

logging.info("=== MODEL DEĞERLENDİRME BAŞLADI ===")

rf_grid_search.fit(X_train,y_train)

best_rf = rf_grid_search.best_estimator_

evaluate_model(best_rf, X_train, X_test, y_train, y_test, "Random Forest (Optimized)", params=rf_grid_search.best_params_)
logging.info(f"Random Forest Optimized En İyi Parametreler: {rf_grid_search.best_params_}")
logging.info("=== MODEL DEĞERLENDİRME TAMAMLANDI ===")

# %% Optimization (XGBoost)

xgb_param_grid = {
    "n_estimators":[100,200],
    "max_depth":[3,5,7],
    "learning_rate":[0.01, 0.05, 0.1, 0.3],
    "subsample":[0.8,1.0],
    "colsample_bytree":[0.8, 1.0]    
    }

xgb = XGBRegressor(objective='reg:squarederror',random_state=42)

xgb_grid_search = GridSearchCV(
    estimator = xgb,
    param_grid = xgb_param_grid,
    scoring="neg_root_mean_squared_error",
    cv=3,
    n_jobs=-1,
    verbose=2
    )

logging.info("=== MODEL DEĞERLENDİRME BAŞLADI ===")

xgb_grid_search.fit(X_train, y_train)

best_xgb = xgb_grid_search.best_estimator_

evaluate_model(best_xgb, X_train, X_test, y_train, y_test, "XGBoost (Optimized)", params=xgb_grid_search.best_params_)

logging.info(f"XGBoost Optimized En İyi Parametreler: {xgb_grid_search.best_params_}")

logging.info("=== MODEL DEĞERLENDİRME TAMAMLANDI ===")


# %% Optimization (LightGBM)

lgbm_param_grid = {
    "n_estimators":[100,200],
    "learning_rate":[0.01, 0.05, 0.1],
    "max_depth": [3,5,7,9,11],
    "num_leaves": [15,31,50,75,100],
    "subsample": [0.8, 1.0],
    "colsample_bytree":[0.8, 1.0]
    }

lgbm = LGBMRegressor(random_state=42)

lgbm_grid_search = GridSearchCV(
    estimator=lgbm,
    param_grid=lgbm_param_grid,
    scoring="neg_root_mean_squared_error",
    cv=3,
    n_jobs=-1,
    verbose=2
    )

logging.info("=== MODEL DEĞERLENDİRME BAŞLADI ===")

lgbm_grid_search.fit(X_train, y_train)

best_lgbm = lgbm_grid_search.best_estimator_

evaluate_model(best_lgbm, X_train, X_test, y_train, y_test, "LightGBM (Optimized)",params=lgbm_grid_search.best_params_)

logging.info(f"LightGBM Optimized En İyi Parametreler: {lgbm_grid_search.best_params_}")

logging.info("=== MODEL DEĞERLENDİRME TAMAMLANDI ===")

# %% Combined Model (Top 3)

stacked_model = StackingRegressor(
    estimators=[
        ('rf', best_rf),
        ('xgb', best_xgb),
        ('lgbm', best_lgbm),
        ],
    final_estimator=LinearRegression(),
    n_jobs=-1
    )

evaluate_model(stacked_model, X_train, X_test, y_train, y_test, "Stacking Model (RF + XGB + LGBM)")
            


# %% Optuna ile RF, XGBoost, LightGBM optimizasyonu

import optuna
from sklearn.model_selection import cross_val_score

model_configs = {
    "XGBoost": {
        "model": XGBRegressor,
        "params": lambda trial: {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'gamma': trial.suggest_float('gamma', 0, 5),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 5),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 5),
            'random_state': 42,
            'tree_method': 'hist'
        }
    },
    "LightGBM": {
        "model": LGBMRegressor,
        "params": lambda trial: {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'num_leaves': trial.suggest_int('num_leaves', 15, 100),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 5),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 5),
            'random_state': 42
        }
    },
    "RandomForest": {
        "model": RandomForestRegressor,
        "params": lambda trial: {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 5, 30),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 5),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2']),
            'random_state': 42,
            'n_jobs': -1
        }
    }
}

for model_name, config in model_configs.items():
    print(f"Optuna çalışıyor: {model_name}")
    
    def objective(trial):
        params = config["params"](trial)
        model = config["model"](**params)
        scores = cross_val_score(model, X_train, y_train, 
                                 scoring="neg_root_mean_squared_error", 
                                 cv=3, n_jobs=-1)
        return -scores.mean()

    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=50, show_progress_bar=True)

    best_model = config["model"](**study.best_params)
    evaluate_model(best_model, X_train, X_test, y_train, y_test, f"{model_name} (Optuna)",params=study.best_params)
    logging.info(f"{model_name} Optuna En İyi Parametreler: {study.best_params}")



# %%

results_df.to_csv("model_results_summary.csv", index=False)
save_results_csv(results)
















    
    