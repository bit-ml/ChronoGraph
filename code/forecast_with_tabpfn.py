from tabpfn_time_series import TabPFNTimeSeriesPredictor, TabPFNMode
from tabpfn_time_series import TimeSeriesDataFrame
import numpy as np
import pandas as pd
import json
from sklearn.metrics import mean_absolute_error, mean_squared_error
from metrics import mase2d, scale
import os
from tqdm import tqdm

def construct_data(df_dict_train, df_dict_test, data, metric):
    """
    Prepares train and test dictionaries for TabPFN Time Series predictor.

    Args:
        df_dict_train (dict): Dictionary to accumulate training data
        df_dict_test (dict): Dictionary to accumulate test data
        data (dict): Service metric data with 'steps' and 'values'
        metric (str): Name of the metric to process
    """
    steps = np.array(data[metric]['steps'])
    values = np.array(data[metric]['values'], dtype=np.float32)

    values = scale(values)

    split_idx = int(0.6 * len(steps))
    train_steps, test_steps = steps[:split_idx-1], steps[split_idx-1:]
    train_vals, test_vals = values[:split_idx-1], values[split_idx-1:]

    df_dict_train["timestamp"].extend(pd.to_datetime(train_steps, unit='s'))
    df_dict_test["timestamp"].extend(pd.to_datetime(test_steps, unit='s'))

    df_dict_train["target"].extend(train_vals.tolist())
    df_dict_test["target"].extend(test_vals.tolist())

    df_dict_train["item_id"].extend([metric] * len(train_vals))
    df_dict_test["item_id"].extend([metric] * len(test_vals))

def forecast_with_tabpfn_ts_np(train, test):
    """
    Fit TabPFNTimeSeriesPredictor on training data and forecast test data.

    Args:
        train (DataFrame): Training data in long format ('item_id', 'timestamp', 'target')
        test (DataFrame): Test data in same format

    Returns:
        forecast_numpy (ndarray): Predicted values for test set
        mae (float): Mean Absolute Error
        mse (float): Mean Squared Error
        mase_val (float): Scaled error relative to train (multi-series)
    """
    train = train.reset_index()
    test = test.reset_index()
    train_tsdf = TimeSeriesDataFrame(train)
    test_tsdf = TimeSeriesDataFrame(test)

    model = TabPFNTimeSeriesPredictor(tabpfn_mode=TabPFNMode.LOCAL)

    forecast = model.predict(train_tsdf, test_tsdf)
    forecast = forecast.to_data_frame().reset_index()

    types = test['item_id'].unique()

    columns = [test.loc[test['item_id'] == t, 'target'].to_numpy() for t in types]
    test_numpy = np.column_stack(columns)

    tcolumns = [train.loc[train['item_id'] == t, 'target'].to_numpy() for t in types]
    train_numpy = np.column_stack(tcolumns)

    quantile_cols = [c for c in forecast.columns if isinstance(c, float)]
    columnsf = [forecast.loc[forecast['item_id'] == t, quantile_cols].mean(axis=1).to_numpy() for t in types]
    forecast_numpy = np.column_stack(columnsf)

    mae = mean_absolute_error(test_numpy, forecast_numpy)
    mse = mean_squared_error(test_numpy, forecast_numpy)
    mase_val = mase2d(test_numpy, forecast_numpy, train_numpy)

    return forecast_numpy, mae, mse, mase_val

df_dict = {"service_name" : [], "MASE": [], "MAE": [], "MSE": []}

def process_service(name, data):
    """
    Forecast all metrics of a service using TabPFN and save predictions.

    Args:
        name (str): Service name
        data (dict): Dictionary containing all metrics for this service
    """
    metrics = [x for x in list(data.keys()) if x != "anomaly_labels"]

    if not os.path.exists(PRED_PATH + name):
        os.mkdir(PRED_PATH + name)

    df_dict_train = {"item_id" : [], "timestamp" : [], "target": []}
    df_dict_test = {"item_id" : [], "timestamp" : [], "target": []}
    
    for metric in metrics:
        construct_data(df_dict_train, df_dict_test, data, metric)

    preds, mae, mse, masee = forecast_with_tabpfn_ts_np(pd.DataFrame(df_dict_train), pd.DataFrame(df_dict_test))

    np.save(PRED_PATH + name + "/tabpfn_forecast.npy", preds)

    df_dict["MAE"].append(mae)
    df_dict["MASE"].append(masee)
    df_dict["MSE"].append(mse)
    df_dict["service_name"].append(name)

data = json.load(open("/microservices-data/node_features.json",))
service_names = list(data.keys())
PRED_PATH = "/root/up2date/predictions/"

for i in tqdm(range(len(service_names))):
    service = service_names[i]
    process_service(service, data[service])

df_dict["service_name"].append("average")
df_dict["MAE"].append(np.array(df_dict["MAE"]).mean())
df_dict["MSE"].append(np.array(df_dict["MSE"]).mean())
df_dict["MASE"].append(np.array(df_dict["MASE"]).mean())

df = pd.DataFrame(df_dict)
df.to_csv("up2date/forecast_tabpfn2_metrics_70_30.csv", index=False)
