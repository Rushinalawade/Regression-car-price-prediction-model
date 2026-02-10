import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

df = pd.read_csv("cars_data_clean.csv")

# lets clean numberofOwners
df["numberofowners"] = df["numberofowners"].str.strip()
df["numberofowners"] = df["numberofowners"].str.replace("Fourth Owner","4 or More Owners")
df["numberofowners"] = df["numberofowners"].str.replace("More Than 4 Owners","4 or More Owners")
# print(df["numberofowners"].value_counts())

# lets clean transmission
df["tranmission"] = df["tranmission"].str.replace("Automatic (TC)","Automatic")
df["tranmission"] = df["tranmission"].str.replace("Automatic (CVT)","Automatic")
df["tranmission"] = df["tranmission"].str.replace("Automatic (DCT)","Automatic")
df["tranmission"] = df["tranmission"].str.replace("Automatic (AMT)","Automatic")
df["tranmission"] = df["tranmission"].str.replace("Automatic (e-CVT)","Automatic")
# print(df["tranmission"].value_counts())

# lets clean fuel type
df["fueltype"] = df["fueltype"].str.replace("Mild Hybrid(Electric + Petrol)","Hybrid")
df["fueltype"] = df["fueltype"].str.replace("Mild Hybrid (Electric + Diesel)","Hybrid")
df["fueltype"] = df["fueltype"].str.replace("Plug-in Hybrid (Electric + Petrol)","Hybrid")
# print(df["fueltype"].value_counts())

# lets clean seatingcapacity
df["seatingcapacity"] = df["seatingcapacity"].str.replace("7 & 9","7")
df["seatingcapacity"] = df["seatingcapacity"].astype(int)
# print(df["seatingcapacity"].value_counts())

# lets check df info
# print(df.info())

# lets apply ordinal encoding to categorical columns
owners_dict = {"First Owner":1,"Second Owner":2,"Third Owner":3,"UnRegistered Car":0,"4 or More Owners":4,"Other":5}
trans_dict = {"Automatic":3,"Clutchless Manual (IMT)":2,"Manual":1}
fuel_dict = {"Petrol":1,"CNG":2,"Diesel":3,"Electric":4,"Hybrid":5}

def get_dict(col,num):
  dff = df.groupby(col)["price"].median().sort_values(ascending=True).reset_index().reset_index()
  dff['ordinal'] = (dff['index']+1)*num
  dff= dff[[col,"ordinal"]].set_index(col,drop=True)
  brand_dict = dff["ordinal"].to_dict()
  return brand_dict

bodytype_dict = get_dict("bodytype",50)
brand_dict = get_dict("brand",400)

def get_model_dict(col,num):
    model_dict = {}
    for key in brand_dict.keys():
        dff = df[df['brand']==key].groupby([col])['price'].median().sort_values(ascending=True).reset_index().reset_index()
        dff['ordinal'] = (dff['index']+1)*num
        dff= dff[[col,"ordinal"]].set_index(col,drop=True)
        dict1 = dff["ordinal"].to_dict()
        model_dict = model_dict | dict1
    return model_dict    

model_dict = get_model_dict("model",200)
modeltype_dict = get_model_dict("model_type",100)

dict_map = {
   "owners":owners_dict,
   "transmission":trans_dict,
   "fuel":fuel_dict,
   "body_type":bodytype_dict,
   "brand":brand_dict,
   "model":model_dict,
   "model_type":modeltype_dict
}

with open("dict_map.pkl", "wb") as f:
    pickle.dump(dict_map, f)

# lets map this dictionaries to categorical cols.
df["owners_ordi"] = df["numberofowners"].map(owners_dict)
df["transmission_ordi"] = df["tranmission"].map(trans_dict)
df["fuel_ordi"] = df["fueltype"].map(fuel_dict)
df["bodytype_ordi"] = df["bodytype"].map(bodytype_dict)
df["brand_ordi"] = df["brand"].map(brand_dict)
df["model_ordi"] = df["model"].map(model_dict)
df["modeltype_ordi"] = df["model_type"].map(modeltype_dict)
df_num = df.select_dtypes(include="number")
# print(df_num)

# lets start training model by separating dependent and independent variable
X = df_num.drop(columns=["price"])
y = df['price']

# lets apply train test splits
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=142)


with open("rf_regressor.pkl", "rb") as file:
    rcv = pickle.load(file)    

from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error

def evaluation_metric(actual,predict,feature):
  MSE  = mean_squared_error(actual, predict)
  RMSE = np.sqrt(MSE)
  MAE = mean_absolute_error(actual, predict)
  r2 = r2_score(actual, predict)
  Adjusted_r2 = 1-(1-r2_score((actual), (predict)))*((feature.shape[0]-1)/(feature.shape[0]-feature.shape[1]-1))
  return {'MSE':MSE,'RMSE':RMSE,'MAE':MAE,'r2':r2,'Adjusted r2':Adjusted_r2}

print(evaluation_metric(y_train,rcv.predict(X_train),X_train))
