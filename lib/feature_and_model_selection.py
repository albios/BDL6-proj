import pandas as pd
import numpy as np
import time
from collections import defaultdict

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import lightgbm as lgb
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier

SEED = 640116

def compare_models_across_feature_sizes(
    X_train_full: pd.DataFrame,
    y_train_full: pd.Series,
    # avg_imp: dict,
    feature_sizes, #=(50, 100, 125, 150, 185),
    n_folds: int = 3,
    random_state: int = SEED
):

    skf = StratifiedKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=random_state
    )

    models = {
        "XGBoost": XGBClassifier(
            n_estimators=50,
            max_depth=10,
            learning_rate=0.1,
            random_state=random_state,
            n_jobs=-1,
            verbosity=0
        ),
        "LightGBM": lgb.LGBMClassifier(
            boosting_type="gbdt",
            n_estimators=50,
            max_depth=10,
            n_jobs=-1,
            random_state=random_state,
            verbose=-1
        ),
        # "RandomForest": RandomForestClassifier(
        #     n_estimators=50,
        #     max_depth=10,
        #     n_jobs=-1,
        #     random_state=random_state
        # ),
        # "CatBoost": CatBoostClassifier(
        #     iterations=50,
        #     depth=10,
        #     learning_rate=0.1,
        #     thread_count=-1,
        #     random_seed=random_state,
        #     loss_function="MultiClass",
        #     verbose=False
        # )
    }

    all_results = defaultdict(lambda: defaultdict(dict))

    print("=== ПОРІВНЯННЯ МОДЕЛЕЙ (Stratified CV) ===\n")

    for size in feature_sizes:
        top_cols = get_top_features_by_importance(size)
        X_sel = X_train_full[top_cols]

        print(f"--- {size} ознак ---")

        for name, clf in models.items():
            print(f"  {name:<11}", end=" ")

            y_input = y_train_full if name != "XGBoost" else y_train_full - 1

            t0 = time.time()
            cv_scores = cross_val_score(
                estimator=clf,
                X=X_sel,
                y=y_input,
                scoring="accuracy",
                cv=skf,
                n_jobs=-1
            )
            runtime = time.time() - t0

            all_results[size][name] = {
                "mean_accuracy": cv_scores.mean(),
                "std_accuracy": cv_scores.std(),
                "cv_scores": cv_scores.tolist(),
                "n_features": size,
                "cv_time_sec": runtime
            }

            print(f"μ={cv_scores.mean():.4f}  σ={cv_scores.std():.4f}")

        print()

    return dict(all_results)


def display_results_summary(results):
    print("\n=== ЗВЕДЕНА ТАБЛИЦЯ ACCURACY ===")
    
    feature_sizes = sorted(results.keys())
    model_names = list(results[feature_sizes[0]].keys())
    
    summary_data = []
    
    for size in feature_sizes:
        row = {'Feature_Size': size}
        for model_name in model_names:
            if 'error' not in results[size][model_name]:
                row[model_name] = f"{results[size][model_name]['mean_accuracy']:.4f}"
            else:
                row[model_name] = "ERROR"
        summary_data.append(row)
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))
    
    print("\n=== НАЙКРАЩІ МОДЕЛІ ЗА РОЗМІРОМ ===")
    for size in feature_sizes:
        best_model = None
        best_accuracy = 0.0
        
        for model_name in model_names:
            if 'error' not in results[size][model_name]:
                accuracy = results[size][model_name]['mean_accuracy']
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_model = model_name
        
        print(f"Розмір {size}: {best_model} (Accuracy: {best_accuracy:.4f})")
    
    return summary_df

def save_detailed_results(results, filename="model_comparison_results.csv"):

    detailed_data = []
    
    for size, models in results.items():
        for model_name, metrics in models.items():
            row = {
                'feature_size': size,
                'model': model_name,
                'mean_accuracy': metrics.get('mean_accuracy', 0.0),
                'std_accuracy': metrics.get('std_accuracy', 0.0),
                'cv_time_sec': metrics.get('cv_time_sec', 0.0),
                'error': metrics.get('error', '')
            }
            detailed_data.append(row)
    
    detailed_df = pd.DataFrame(detailed_data)
    detailed_df.to_csv(filename, index=False)
    print(f"\nДетальні результати збережено: {filename}")
    
    return detailed_df

def get_top_features_by_importance(n = 100,
                                   filename='rf_feature_analysis/feature_importance_matrix.csv'):
    feat_impo_matrix = pd.read_csv(filename)\
                        .sort_values('mean_importance', ascending = False)
    feat_impo_matrix['feat_name'] = feat_impo_matrix['Unnamed: 0']
    feat_impo_matrix.drop(columns='Unnamed: 0', inplace=True)
    # feat_impo_matrix.drop(columns='Unnamed: 1', inplace=True)
    feat_impo_matrix.set_index('feat_name', inplace=True)
    return feat_impo_matrix[:n].index.tolist()