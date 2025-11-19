import numpy as np
import pandas as pd
import os
from layertrons.models import Model
from layertrons.layers import Dense
from layertrons.losses import mean_square_error, mean_square_error_derivative
from sklearn.preprocessing import MinMaxScaler

def train_regression():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))  

    df = pd.read_csv('datasets/housing.csv', encoding='ISO-8859-1')

    # print(df.head())

    df = pd.get_dummies(df, columns=['ocean_proximity'])

    X = df.drop('median_house_value', axis=1)  
    y = df['median_house_value']  

   
    y = np.log1p(y)  


    X = X.fillna(X.mean())  
    y = y.fillna(y.mean())  


    X = X.loc[:, X.nunique() > 1]

    scaler = MinMaxScaler() #PRECISA SER MANUAL
    X_scaled = scaler.fit_transform(X)


    model = Model(
        layers=[
            Dense(X_scaled.shape[1], 64, activation="relu", initializer="xavier_uniform"), 
            Dense(64, 32, activation="relu", initializer="xavier_uniform"), 
            Dense(32, 1, activation=None, initializer="xavier_uniform") 
        ],
        loss=mean_square_error, 
        dloss=mean_square_error_derivative 
    )

    model.compile(loss=mean_square_error, loss_derivative=mean_square_error_derivative, learning_rate=0.001)

    model.fit(X_scaled, y, epochs=100, batch_size=128, problem_type="regression")

    predictions = model.predict(X_scaled)

    print(predictions)


