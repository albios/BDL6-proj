import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import os
from datetime import datetime
import pickle

SEED = 640116

with open(r'files/rfc_tuned_for_fi.pcl', 'rb') as f:
    rfc_tuned_for_fi = pickle.load(f)
    best_params = rfc_tuned_for_fi.get_params()

def get_row_subset(X, y, frac, rs):
    _, X_sub, _, y_sub = train_test_split(
        X, y, test_size=frac, stratify=y, random_state=rs
    )
    return X_sub, y_sub

def train_forest(X_sub, y_sub, best_params, seed):
    best_params['n_jobs'] = 15
    # print(best_params)
    rf = RandomForestClassifier(
        **best_params
    )
    rf.fit(X_sub, y_sub)
    return rf

def multirun_feature_selection_detailed(X, y, n_runs=3, sample_frac=0.2, 
                                       output_dir="files/feature_selection_results/", seed=SEED):
    
    os.makedirs(output_dir, exist_ok=True)
    
    rng = np.random.RandomState(seed)
    all_features = X.columns.tolist()
    
    importance_matrix = pd.DataFrame(
        index=all_features,
        columns=[f"run_{i+1}" for i in range(n_runs)],
        dtype=float
    )
    
    run_metadata = []
    
    print(f"Запускаємо {n_runs} незалежних Random Forest...")
    print(f"Розмір підвибірки: {sample_frac*100:.1f}% ({int(len(X)*sample_frac)} рядків)")
    
    for run in range(n_runs):
        print(f"\n--- Запуск {run+1}/{n_runs} ---")
        
        rs = rng.randint(0, 1_000_000_000)
        
        X_sub, y_sub = get_row_subset(X, y, sample_frac, rs)
        print(f"Підвибірка: {len(X_sub)} рядків, {len(X_sub.columns)} ознак")
        
        start_time = datetime.now()
        model = train_forest(X_sub, y_sub, best_params, rs)
        end_time = datetime.now()
        
        feature_importances = pd.Series(
            model.feature_importances_, 
            index=X_sub.columns
        )
        
        col_name = f"run_{run+1}"
        importance_matrix[col_name] = feature_importances
        
        run_info = {
            'run_id': run + 1,
            'random_seed': rs,
            'n_samples': len(X_sub),
            'n_features': len(X_sub.columns),
            'training_time_seconds': (end_time - start_time).total_seconds(),
            'max_importance': feature_importances.max(),
            'min_importance': feature_importances.min(),
            'mean_importance': feature_importances.mean()
        }
        run_metadata.append(run_info)
        
        print(f"Тривалість навчання: {run_info['training_time_seconds']:.1f}с")
        print(f"Топ-10 ознак: {feature_importances.nlargest(10).index.tolist()}")
    
    metadata_df = pd.DataFrame(run_metadata)
    
    run_cols = [f"run_{i+1}" for i in range(n_runs)]

    importance_matrix['mean_importance'] = importance_matrix[run_cols].mean(axis=1)
    importance_matrix['std_importance']  = importance_matrix[run_cols].std(axis=1)
    importance_matrix['min_importance']  = importance_matrix[run_cols].min(axis=1)
    importance_matrix['max_importance']  = importance_matrix[run_cols].max(axis=1)
    importance_matrix['appeared_in_runs']= (importance_matrix[run_cols] > 0).sum(axis=1)
    
    importance_matrix = importance_matrix.sort_values('mean_importance', ascending=False)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    importance_file = os.path.join(output_dir, f"feature_importance_matrix_{timestamp}.csv")
    importance_matrix.to_csv(importance_file, index=True)
    
    importance_file_latest = os.path.join(output_dir, f"feature_importance_matrix.csv")
    importance_matrix.to_csv(importance_file_latest, index=True)
    print(f"\nМатрицю важливості збережено: {importance_file}")
    
    metadata_file = os.path.join(output_dir, f"run_metadata_{timestamp}.csv")
    metadata_df.to_csv(metadata_file, index=False)
    print(f"Метадані запусків збережено: {metadata_file}")
    
    top_features_per_run = {}
    for col in importance_matrix.columns[:n_runs]:  # тільки стовпці запусків
        top_n = importance_matrix[col].nlargest(200)  # топ-200 для кожного запуску
        top_features_per_run[col] = top_n.index.tolist()
    
    top_features_df = pd.DataFrame.from_dict(top_features_per_run, orient='index').T
    top_file = os.path.join(output_dir, f"top_features_per_run_{timestamp}.csv")
    top_features_df.to_csv(top_file, index=False)
    print(f"Топ ознаки по запусках збережено: {top_file}")
    
    print(f"\n=== ПІДСУМОК ===")
    print(f"Всього ознак проаналізовано: {len(importance_matrix)}")
    print(f"Середня важливість: {importance_matrix['mean_importance'].mean():.6f}")
    print(f"Найстабільніша ознака: {importance_matrix['std_importance'].idxmin()}")
    print(f"Найважливіша ознака: {importance_matrix['mean_importance'].idxmax()}")
    
    return importance_matrix, metadata_df

def analyze_feature_stability(importance_matrix, top_k=200):
    
    n_runs = len([col for col in importance_matrix.columns if col.startswith('run_')])
    
    top_features_sets = []
    for i in range(1, n_runs + 1):
        col = f'run_{i}'
        top_features = set(importance_matrix[col].nlargest(top_k).index)
        top_features_sets.append(top_features)
    
    intersection = set.intersection(*top_features_sets)
    
    union = set.union(*top_features_sets)
    
    print(f"\n=== АНАЛІЗ СТАБІЛЬНОСТІ (топ-{top_k}) ===")
    print(f"Ознаки в усіх {n_runs} запусках: {len(intersection)}")
    print(f"Ознаки хоча б в одному запуску: {len(union)}")
    print(f"Стабільність: {len(intersection)/len(union):.3f}")
    
    if intersection:
        print(f"\nНайстабільніші ознаки:")
        stable_features = importance_matrix.loc[list(intersection), 'mean_importance'].sort_values(ascending=False)
        print(stable_features.head(10))
    
    return {
        'intersection': intersection,
        'union': union,
        'stability_ratio': len(intersection)/len(union)
    }