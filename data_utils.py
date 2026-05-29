import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def prepare_common_data():
   
    df = pd.read_excel(r'E:\VMD-VPPSO-LSTM\data\htq.xls')
    dates = pd.to_datetime(df['time'])
    flow_data = df['runoff'].values
    data = np.array(flow_data)
    train_ratio = 0.7
    val_ratio = 0.15


    def create_dataset(data, time_step=10):
        X, Y = [], []
        for i in range(len(data) - time_step):
            X.append(data[i:(i + time_step), 0])
            Y.append(data[i + time_step, 0])
        return np.array(X), np.array(Y)

    time_step = 7

    return data, train_ratio, val_ratio, time_step, create_dataset

def prepare_common_data_with_dates():
    df = pd.read_excel(r'E:\VMD-VPPSO-LSTM\data\htq.xls')
    dates = pd.to_datetime(df['time'])
    flow_data = df['runoff'].values
    data = np.array(flow_data)

    train_ratio = 0.7
    val_ratio = 0.15

    def create_dataset(data, time_step=10):
        X, Y = [], []
        for i in range(len(data) - time_step):
            X.append(data[i:(i + time_step), 0])
            Y.append(data[i + time_step, 0])
        return np.array(X), np.array(Y)

    time_step = 7

    return data, dates, train_ratio, val_ratio, time_step, create_dataset


