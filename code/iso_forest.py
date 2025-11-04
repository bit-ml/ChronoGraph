from sklearn.ensemble import IsolationForest
import numpy as np

def iso_forest(data, train_percent, n_estimators=1000):
    """
    Trains and evaluates an Isolation Forest for anomaly detection.
    
    Args:
        data (ndarray): Input data, shape [features, samples].
        train_percent (float): Fraction of samples used for training (0 < train_percent < 1).
        n_estimators (int): Number of trees in the Isolation Forest ensemble.
        
    Returns:
        tuple:
            None: Placeholder for compatibility with other functions (no training loss).
            score (ndarray): Anomaly scores for each test sample (higher = more normal, lower = more anomalous).
            preds (ndarray): Binary anomaly predictions (1 = anomaly, 0 = normal).
    """
    model = IsolationForest(contamination="auto", n_estimators=n_estimators, n_jobs=4)
    
    data = data.T
    
    train = data[:int(train_percent * data.shape[0])]
    test = data[int(train_percent * data.shape[0]):]
    
    model.fit(train)
    pred = model.predict(test)
    
    score = model.decision_function(test)
    preds = np.where(pred == -1, 1, 0)
    
    return None, score, preds
