import pickle
import pandas as pd
with open("rf_regressor.pkl", "rb") as file:
    rcv = pickle.load(file)   

with open("dict_map.pkl", "rb") as f:
    dict_data = pickle.load(f)   

def get_prediction(dict_in):
    df_in = pd.DataFrame(dict_in,columns=dict_in.keys(),index=[0])
    df_in["brand_ordi"] = df_in["brand"].map(dict_data["brand"])
    df_in["bodytype_ordi"] = df_in["bodytype"].map(dict_data["body_type"])
    df_in["modeltype_ordi"] = df_in["model_type"].map(dict_data["model_type"])
    df_in["model_ordi"] = df_in["model"].map(dict_data["model"])
    df_in["transmission_ordi"] = df_in["tranmission"].map(dict_data["transmission"])
    df_in["fuel_ordi"] = df_in["fueltype"].map(dict_data["fuel"])
    df_in = df_in.select_dtypes(include="number")[["model_year","kilometer","seatingcapacity","owners_ordi"	,"transmission_ordi","fuel_ordi","bodytype_ordi","brand_ordi","model_ordi","modeltype_ordi"]]
    return int(rcv.predict(df_in)[0])