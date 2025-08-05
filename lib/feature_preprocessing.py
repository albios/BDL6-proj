from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
import numpy as np, pandas as pd
from typing import Literal, List, Optional
from sklearn.preprocessing import StandardScaler

class FeaturePreprocessingPipeline(BaseEstimator, TransformerMixin):
    ConstantOpt = Literal['drop', 'keep']
    MissingOpt  = Literal['impute_mean', 'impute_median',
                          'impute_mode', 'drop_rows', 'flag']
    SkewedOpt   = Literal['log', 'boxcox', 'yeojohnson', 'none']
    ZerosOpt    = Literal['drop', 'keep']
    CorrOpt     = Literal['drop', 'keep']

    def __init__(self,
                 handle_constant: ConstantOpt = 'drop',
                 handle_missing:  MissingOpt  = None,
                 handle_skewed:   SkewedOpt   = 'log',
                 handle_zeros:    ZerosOpt    = 'drop',
                 handle_corr:     CorrOpt     = 'keep',
                 corr_threshold: float = .90,
                 corr_method: str = 'pearson',
                 variance_threshold: float = .01,
                 missing_flag_suffix: str = '_missing',
                 zero_threshold: float = .99,
                 skew_thresh:  float = 2.0,
                 relief_kwargs=None,
                 max_show: int = 15,
                 verbose: bool = False):
        
        self.handle_constant     = handle_constant
        self.handle_missing      = handle_missing
        self.handle_skewed       = handle_skewed
        self.handle_zeros        = handle_zeros
        self.handle_corr         = handle_corr
        self.corr_threshold      = corr_threshold
        self.corr_method         = corr_method
        self.variance_threshold  = variance_threshold
        self.missing_flag_suffix = missing_flag_suffix
        self.zero_threshold      = zero_threshold
        self.skew_thresh         = skew_thresh
        self.max_show            = max_show
        self.relief_kwargs = relief_kwargs or {'n_features_to_select': 300}
        self.verbose = verbose
        self.scaler = StandardScaler().set_output(transform="pandas")
        self.variance_selector = VarianceThreshold(threshold=variance_threshold)

    def _log_fit_step(self, message):
        if self.verbose:
            print(f"[FIT] {message}")
    
    def _log_transform_step(self, message):
        if self.verbose:
            print(f"[TRANSFORM] {message}")

    def _format_list(self, items):
        if len(items) <= self.max_show:
            return str(items)
        return str(items[:self.max_show]) + " ..."

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        abon_ids = None
        if 'abon_id' in X.columns:
            abon_ids = X['abon_id']
            X.drop(columns='abon_id', inplace=True)
        
        self.removed_cols_ = {
            'constant': [],
            'zeros': [],
            'low_variance': [],
            'correlation': []
        }
        
        current_cols = set(X.columns)
        self._log_fit_step(f"Starting fit process with {len(current_cols)} features")
        
        self.constant_cols_ = [c for c in current_cols 
                               if X[c].nunique(dropna=False) == 1]
        self._log_fit_step(f"Identified {len(self.constant_cols_)} constant features: "
                           f"{self._format_list(self.constant_cols_)}")
        
        if self.handle_constant == 'drop':
            self.removed_cols_['constant'] = self.constant_cols_
            current_cols -= set(self.constant_cols_)
            self._log_fit_step(f"Removed {len(self.constant_cols_)} constant features")
        
        self.zero_cols_ = [c for c in current_cols 
                           if (X[c] == 0).mean() > self.zero_threshold]
        self._log_fit_step(f"Identified {len(self.zero_cols_)} zero-dominant features: "
                           f"{self._format_list(self.zero_cols_)}")
        
        if self.handle_zeros == 'drop':
            self.removed_cols_['zeros'] = self.zero_cols_
            current_cols -= set(self.zero_cols_)
            self._log_fit_step(f"Removed {len(self.zero_cols_)} zero-dominant features")

        if self.handle_corr == 'drop':
            self.removed_cols_['correlation'] = self.high_corr_cols_
            current_cols -= set(self.high_corr_cols_)
            self._log_fit_step(f"Removed {len(self.high_corr_cols_)} high-correlation features")
        
        self.skewed_cols_ = [c for c in current_cols 
                             if abs(X[c].skew()) > self.skew_thresh]
        self._log_fit_step(f"Identified {len(self.skewed_cols_)} skewed features: "
                           f"{self._format_list(self.skewed_cols_)}")
        
        X_scaled = self.scaler.fit_transform(X)
        self.variance_selector.fit(X_scaled)
               
        self._log_fit_step(f"Fit complete. {len(current_cols)} features remain")
        if abon_ids is not None:
            X['abon_id'] = abon_ids
        return self
    
    def transform(self, X: pd.DataFrame):
        X = X.copy()
        abon_ids = None
        if 'abon_id' in X.columns:
            abon_ids = X['abon_id']
            X.drop(columns='abon_id', inplace=True)
        
        initial_shape = X.shape
        self._log_transform_step(f"Starting transformation with {initial_shape[1]} features")
        
        if self.skewed_cols_ and self.handle_skewed != 'none':
            if self.handle_skewed == 'log':
                for c in self.skewed_cols_:
                    X[c] = np.log1p(X[c].clip(lower=0))
                self._log_transform_step(f"Log-transformed {len(self.skewed_cols_)} features")
                
        X = self.scaler.transform(X)
        
        if self.handle_constant == 'drop' and self.removed_cols_['constant']:
            X.drop(columns=self.removed_cols_['constant'], inplace=True, errors='ignore')
            self._log_transform_step(f"Removed {len(self.removed_cols_['constant'])} constant features")
        
        if self.handle_missing:
            if self.handle_missing in ('impute_mean', 'impute_median', 'impute_mode'):
                for col in self.missing_cols_:
                    fill = (X[col].mean() if self.handle_missing == 'impute_mean'
                            else X[col].median() if self.handle_missing == 'impute_median'
                            else X[col].mode(dropna=True)[0])
                    X[col] = X[col].fillna(fill)
                self._log_transform_step(f"Imputed missing values in {len(self.missing_cols_)} features")
                
            elif self.handle_missing == 'flag':
                flags = X[self.missing_cols_].isna().astype('int8')
                flags.columns = [c + self.missing_flag_suffix for c in flags.columns]
                X = pd.concat([X, flags], axis=1)
                X[self.missing_cols_] = X[self.missing_cols_].fillna(
                    X[self.missing_cols_].mean()
                )
                self._log_transform_step(f"Flagged missing values in {len(self.missing_cols_)} features")
                
            elif self.handle_missing == 'drop_rows':
                before = len(X)
                X.dropna(inplace=True)
                after = len(X)
                self._log_transform_step(f"Dropped {before - after} rows with missing values")
                
        if self.handle_zeros == 'drop' and self.removed_cols_['zeros']:
            X.drop(columns=self.removed_cols_['zeros'], inplace=True, errors='ignore')
            self._log_transform_step(f"Removed {len(self.removed_cols_['zeros'])} zero-dominant features")
        
        if self.handle_corr == 'drop' and self.removed_cols_['correlation']:
            X.drop(columns=self.removed_cols_['correlation'], inplace=True, errors='ignore')
            self._log_transform_step(f"Removed {len(self.removed_cols_['correlation'])} high-correlation features")
   
        self._log_transform_step(f"Transformation complete. Final shape: {X.shape}")
        self._print_summary_report(X.shape, initial_shape)
        if abon_ids is not None:
            X['abon_id'] = abon_ids
        return X

    def _print_summary_report(self, final_shape, initial_shape):
        def fmt(lst):
            return lst if len(lst) <= self.max_show else lst[:self.max_show] + ['...']
        
        total_removed = initial_shape[1] - final_shape[1]
        
        print("\n" + "="*60)
        print("FEATURE PREPROCESSING PIPELINE SUMMARY")
        print("="*60)
        print(f"Initial features: {initial_shape[1]}")
        print(f"Final features:   {final_shape[1]}")
        print(f"Total features removed: {total_removed}")
        print("-"*60)
        
        print("\nFEATURE REMOVALS:")
        print(f"  Constants:       {len(self.removed_cols_['constant'])} features")
        print(f"  Zero-dominant:   {len(self.removed_cols_['zeros'])} features")
        print(f"  Low-variance:    {len(self.removed_cols_['low_variance'])} features")
        
        print("\nTRANSFORMATIONS:")
        print(f"  Skewness corrected:      {len(self.skewed_cols_)} features")
        
        print("\n" + "="*60)
        