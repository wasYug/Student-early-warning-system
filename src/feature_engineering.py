from sklearn.base import BaseEstimator, TransformerMixin

class FeatureEngineer(BaseEstimator, TransformerMixin):
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        
        X["performance"] = X["assignment"] + X["quiz"]
        X["engagement"] = X["attendance"] * X["study_time"]
        X["failure_ratio"] = X["failures"] / (X["study_time"] + 1)
        
        return X