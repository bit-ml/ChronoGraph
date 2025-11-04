import numpy as np
import pandas as pd
from evaluation import evaluate
import json
from metrics import *

PRED_PATH = "/root/up2date/predictions/"
models = [ "/prophet"]
data = json.load(open("/microservices-data/node_features.json",))
service_names = list(data.keys())


for model in models:

    df_dict = {"service": [], "F1@K": [], "ROC/AUC@K": [], "fp" : [], "fn" : [], "F1": []}

    for service in service_names:
        
        if "anomaly_labels" not in data[service]:
            continue

        preds = np.load(PRED_PATH + service + model + "_forecast.npy", allow_pickle=True).T
            
        if model == "/tabpfn":
            preds = preds.T

        labels = np.array(data[service]["anomaly_labels"])
        labels = labels[int(0.6 * len(labels)):]

        metrics = [x for x in list(data[service].keys()) if x != "anomaly_labels"]

        values = []
        for metric in metrics:
            values.append(scale(np.array(data[service][metric]['values'])))

        values = np.array(values).T
        values = values[int(0.6 * len(values)):]

        if labels.max() == 0:
            continue
        res, _, _ = evaluate(compute_z_score(preds, values), labels)

        df_dict["service"].append(service)
        df_dict["F1@K"].append(res["f1"])
        df_dict["ROC/AUC@K"].append(res['ROC/AUC'])
        df_dict["F1"].append(res["f1_max"])
        df_dict["fp"].append(false_pos(res["preds"], labels))
        df_dict["fn"].append(false_neg(res["preds"], labels))
    
    df_dict['service'].append("average")
    df_dict['F1@K'].append(np.array(df_dict["F1@K"]).mean())
    df_dict['ROC/AUC@K'].append(np.array(df_dict["ROC/AUC@K"]).mean())
    df_dict['F1'].append(np.array(df_dict["F1"]).mean())
    df_dict['fp'].append(np.array(df_dict["fp"]).mean())
    df_dict['fn'].append(np.array(df_dict["fn"]).mean())

    df = pd.DataFrame(df_dict)
    df.to_csv(f"up2date/anomaly_metrics_{model[1:]}.csv", index=False)