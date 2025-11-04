from sklearn.svm import OneClassSVM
import numpy as np

def ocsvm(data, train_percent):
    model = OneClassSVM(nu=0.018, kernel='rbf', gamma='scale', cache_size=1000)
    data = data.T
    train = data[:int(train_percent * data.shape[0])]
    test = data[int(train_percent * data.shape[0]):]
    model.fit(train)
    pred = model.predict(test)
    score = model.decision_function(test)
    return None, score, np.where(pred == -1, 1, 0)