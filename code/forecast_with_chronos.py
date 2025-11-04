import pandas as pd
import torch
from chronos import BaseChronosPipeline
import json
import os
import numpy as np
from tqdm import tqdm
from metrics import mase1d, scale
from sklearn.metrics import mean_absolute_error, mean_squared_error

pipeline = BaseChronosPipeline.from_pretrained(
    "amazon/chronos-bolt-base",
    device_map="cuda",
    torch_dtype=torch.bfloat16,
)

def predict_with_chronos_rolling(metric, data, horizon=64):
    """
    Predicts a univariate time series in a rolling window fashion using Chronos.
    
    Args:
        metric (str): The key corresponding to the time series in `data`.
        data (dict): Dictionary containing time series values.
        horizon (int): Number of steps to forecast in each rolling window.
        
    Returns:
        all_preds (ndarray): Forecasted values for the test set.
        mae (float): Mean Absolute Error of the forecast.
        mse (float): Mean Squared Error of the forecast.
        mase_val (float): Mean Absolute Scaled Error of the forecast.
    """
    
    feats = scale(np.array(data[metric]['values']))
    
    train = feats[:int(0.6 * len(feats))]
    test = feats[int(0.6 * len(feats)):]
    
    context = torch.tensor(train).unsqueeze(0)
    
    all_preds = []
    steps_done = 0

    while steps_done < len(test):
        pred_len = min(horizon, len(test) - steps_done)

        q, m = pipeline.predict_quantiles(
            inputs=context,
            prediction_length=pred_len,
            quantile_levels=[0.1, 0.5, 0.9],
        )

        preds = m.detach().cpu().squeeze(0).numpy()
        all_preds.extend(preds)

        context = torch.cat([context, torch.tensor(preds).unsqueeze(0)], dim=1)
        steps_done += pred_len

    all_preds = np.array(all_preds)
    
    mae = mean_absolute_error(test, all_preds)
    mse = mean_squared_error(test, all_preds)
    mase_val = mase1d(test, all_preds, train)

    return all_preds, mae, mse, mase_val


df_dict = {"service_name": [], "MASE": [], "MAE": [], "MSE": []}

def process_service(name, data):
    """
    Predicts all metrics for a given service and stores forecast results.
    
    Args:
        name (str): Service name.
        data (dict): Dictionary containing all metrics for this service.
    """
    
    metrics = [x for x in list(data.keys()) if x != "anomaly_labels"]
    
    if not os.path.exists(PRED_PATH + name):
        os.mkdir(PRED_PATH + name)

    mae = []
    mse = []
    masee = []
    preds = []

    for metric in metrics:
        pred, a, b, c = predict_with_chronos_rolling(metric, data)
        mae.append(a)
        mse.append(b)
        masee.append(c)
        preds.append(pred)

    preds = np.array(preds)
    np.save(PRED_PATH + name + "/chronos_forecast.npy", preds)

    mae = np.array(mae).mean()
    mse = np.array(mse).mean()
    masee = np.array(masee).mean()

    df_dict["MAE"].append(mae)
    df_dict["MASE"].append(masee)
    df_dict["MSE"].append(mse)
    df_dict["service_name"].append(name)


data = json.load(open("/microservices-data/node_features.json",))
service_names = list(data.keys())

PRED_PATH = "/root/up2date/predictions/"

for i in tqdm(range(len(service_names))):
    process_service(service_names[i], data[service_names[i]])

df_dict["service_name"].append("average")
df_dict["MAE"].append(np.array(df_dict["MAE"]).mean())
df_dict["MSE"].append(np.array(df_dict["MSE"]).mean())
df_dict["MASE"].append(np.array(df_dict["MASE"]).mean())

df = pd.DataFrame(df_dict)
df.to_csv("up2date/forecast_chronos_metrics.csv", index=False)
