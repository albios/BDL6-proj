from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder
import lib.feature_preprocessing as fpp
import pandas as pd
import importlib

def enrich(df, df_dpi):
    print(f'df shape before enriching: {df.shape}')
    
    unique_app = pd.DataFrame(df_dpi['Application'].unique(), columns = ['Application'])
    print(f'{len(unique_app)} unique apps found')
    
    app_counts = df_dpi['Application'].value_counts()
    app_counts100 = app_counts[:100]
    
    df_dpi_100 = df_dpi[df_dpi['Application'].isin(app_counts100.index)]
    
    df_dpi_100_pivot = df_dpi_100.pivot_table(
        index='abon_id', 
        columns='Application', 
        values=['SUM_of_Duration_sec', 'SUM_of_Volume_kb',
                'SUM_of_Count_events', 'MAX_of_day_cnt'],
        aggfunc='sum', 
        fill_value=0
    )
    
    df_dpi_100_pivot.columns = ['{}_{}'.format(metric, app) for metric, app in df_dpi_100_pivot.columns]
    
    df_dpi_sum = df_dpi.groupby('abon_id')[[mc for mc in df_dpi.columns if mc not in ('abon_id', 'Application')]].sum()
    df_dpi_sum.columns = ['all_apps_{}'.format(metric) for metric in df_dpi_sum.columns]
    
    # importlib.reload(fpp)

    df_dpi_100_pivot = fpp.FeaturePreprocessingPipeline(
            handle_constant='drop',
            handle_skewed='none',
            handle_zeros='drop',
            zero_threshold=0.99,
            verbose = False).fit_transform(df_dpi_100_pivot)
    
    df_dpi_sum = fpp.FeaturePreprocessingPipeline(
            handle_constant='drop',
            handle_skewed='none',
            handle_zeros='drop',
            zero_threshold=0.99,
            verbose = False).fit_transform(df_dpi_sum)
    
    return df.merge(right = df_dpi_100_pivot,
                    left_on = 'abon_id',
                    right_index = True,
                    how='left')\
                .merge(right = df_dpi_sum, 
                   left_on = 'abon_id',
                   right_index = True,
                   how='left')