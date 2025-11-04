import os
import pandas as pd
import json
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from metrics import mase1d, scale
from tqdm import tqdm
import logging
import concurrent.futures


logging.getLogger("cmdstanpy").disabled = True

def construct_data(data):
    """
    Converts raw time series into Prophet-compatible DataFrame with train/test split.

    Args:
        data (dict): Dictionary with keys 'steps' (timestamps) and 'values' (raw metric values)

    Returns:
        train (DataFrame): Training portion of the time series
        test (DataFrame): Test portion of the time series
    """
    dates = pd.to_datetime(data['steps'], unit='s')

    features = scale(np.array(data["values"]), 0.6).tolist()

    df = pd.DataFrame({'ds': dates, 'y': features})

    train_size = int(len(df) * 0.6)
    train = df.iloc[:train_size]
    test = df.iloc[train_size:]

    return train, test

def fit_and_predict_prophet(metric, data):
    """
    Fits a Prophet model to a metric and forecasts future values.

    Args:
        metric (str): Name of the metric to forecast
        data (dict): Dictionary of time series data for all metrics

    Returns:
        preds (ndarray): Forecasted values for test period
        mae (float): Mean Absolute Error
        mse (float): Mean Squared Error
        mase_val (float): Mean Absolute Scaled Error
    """

    model = Prophet(
        changepoint_prior_scale=0.001,
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=True,
        n_changepoints=10
    )

    train, test = construct_data(data[metric])

    model.fit(train)

    preds = model.predict(test[['ds']])['yhat'].to_numpy()

    y_true = test['y'].to_numpy()
    y_train = train['y'].to_numpy()

    mae = mean_absolute_error(y_true, preds)
    mse = mean_squared_error(y_true, preds)
    mase_val = mase1d(y_true, preds, y_train)
    
    return preds, mae, mse, mase_val

def process_service(name, data):
    """
    Fits and forecasts all metrics for a given service using Prophet.

    Args:
        name (str): Service name
        data (dict): Dictionary of all metrics for this service

    Returns:
        dict: Averaged metrics (MAE, MSE, MASE) for this service
    """
    metrics = [x for x in list(data.keys()) if x != "anomaly_labels"]

    if not os.path.exists(PRED_PATH + name):
        os.mkdir(PRED_PATH + name)

    mae, mse, masee, preds_list = [], [], [], []

    for metric in metrics:
        pred, a, b, c = fit_and_predict_prophet(metric, data)
        mae.append(a)
        mse.append(b)
        masee.append(c)
        preds_list.append(pred)

    preds = np.array(preds_list)
    np.save(PRED_PATH + name + "/prophet_forecast.npy", preds)

    return {
        "service_name": name,
        "MAE": np.mean(mae),
        "MSE": np.mean(mse),
        "MASE": np.mean(masee),
    }

data = json.load(open("/microservices-data/node_features.json",))
service_names = list(data.keys())

PRED_PATH = "/root/up2date/predictions/"

max_workers = 32

results = []

with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
    futures = [executor.submit(process_service, name, data[name]) for name in service_names]

    for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
        try:
            results.append(future.result())
        except Exception as e:
            print(f"Error in service processing: {e}")

df = pd.DataFrame(results)

df.loc[len(df)] = {
    "service_name": "average",
    "MAE": df["MAE"].mean(),
    "MSE": df["MSE"].mean(),
    "MASE": df["MASE"].mean(),
}

df.to_csv("up2date/forecast_prophet.csv", index=False)
