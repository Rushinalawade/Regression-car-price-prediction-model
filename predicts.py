import pickle
import pandas as pd
import cars

with open("rf_regressor.pkl", "rb") as file:
    rcv = pickle.load(file)   

with open("reg.pkl", "rb") as file:
    reg = pickle.load(file) 


def get_prediction(dict_in):
    df_in = pd.DataFrame(dict_in,columns=dict_in.keys(),index=[0])
    X_encoded_testv = cars.preprocessor.transform(df_in)
    return int(rcv.predict(X_encoded_testv)[0])