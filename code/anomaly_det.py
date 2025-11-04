import numpy as np
from tqdm import tqdm
from evaluation import evaluate
import json
from autoencoder import vae
from ocsvm import ocsvm
from iso_forest import iso_forest
import os
from metrics import scale


def run(method):
    PRED_PATH = "/root/up2date/predictions/"
    data = json.load(open("/microservices-data/node_features.json",))
    service_names = list(data.keys())

    for _, name in tqdm(enumerate(service_names), total=len(service_names)):

        mts_labels = None
        if "anomaly_labels" in data[name]:
            mts_labels = np.array(data[name]["anomaly_labels"])

        train_percent = 0.6

        metrics = [x for x in list(data[name].keys()) if x != "anomaly_labels"]
        mts_values = []
        for metric in metrics:
            features = np.array(data[name][metric]["values"])
            mts_values.append(features)

        mts_values = scale(np.stack(mts_values), train_percent)
        _, recon, preds = method(mts_values, train_percent)

        if mts_labels is not None:
            true_preds = mts_labels[int(train_percent * len(mts_labels)):]
            res, _, _ = evaluate(recon, true_preds)
            print(f" F1_K: {res["f1"]}, ROC/AUC_K: {res["ROC/AUC"]}")
        
        if not os.path.exists(PRED_PATH + name):
            os.mkdir(PRED_PATH + name)

        np.save(PRED_PATH + name + f"/{method.__name__}.npy", preds)
        np.save(PRED_PATH + name + f"/{method.__name__}_score.npy", recon)
    
run(vae)
