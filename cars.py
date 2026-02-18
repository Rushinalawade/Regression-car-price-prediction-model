import pandas as pd
import numpy as np
import seaborn as sns
import pickle
from category_encoders import TargetEncoder

df = pd.read_csv("dataset\cars_data_clean.csv")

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


# lets map number of owners
owners_dict = {"First Owner":1,"Second Owner":2,"Third Owner":3,"UnRegistered Car":0,"4 or More Owners":4}
df["numberofowners"] = df["numberofowners"].map(owners_dict)

df["model"] = df["model"].apply(lambda x: x.title())
df["model_type"] = df["model_type"].apply(lambda x: x.title())

X = df.drop(columns=["price"])
y = df['price']

# lets apply train test splits
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=142)

# lets apply target encoding to the categorical features
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from category_encoders import TargetEncoder
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

cat_col = ['bodytype','tranmission','fueltype']
num_col = ["model_year","kilometer","seatingcapacity","numberofowners"]
target_col = ["brand","model","model_type"]

high_card_pipeline = Pipeline([
    ("target", TargetEncoder()),
    ("scaler", StandardScaler())
])

preprocessor_scaled = ColumnTransformer(
    transformers=[
        ("scale",StandardScaler(),num_col),
        ("low_cat", OneHotEncoder(handle_unknown="ignore"), cat_col),
        ("high_cat", high_card_pipeline, target_col)
    ],
    remainder="passthrough"   # keep other columns as they are
)

preprocessor = ColumnTransformer(
    transformers=[
        ("low_cat", OneHotEncoder(handle_unknown="ignore"), cat_col),
        ("high_cat", high_card_pipeline, target_col)
    ],
    remainder="passthrough"   # keep other columns as they are
)

X_encoded_train = preprocessor.fit_transform(X_train,y_train)
X_encoded_test = preprocessor.transform(X_test)

X_encoded_train_scaled = preprocessor_scaled.fit_transform(X_train,y_train)
X_encoded_test_scaled = preprocessor_scaled.transform(X_test)

