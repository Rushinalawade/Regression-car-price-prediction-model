from flask import Flask, render_template, request
import json
import predicts
import pandas as pd

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("form.html")


@app.route("/predict", methods=["POST"])
def predict():

    dict_in = {
        'brand': request.form['brand'],
        'model': request.form['model'],
        'model_type': request.form['model_type'],
        'bodytype': request.form['bodytype'],
        'model_year': int(request.form['model_year']),
        'kilometer': int(request.form['kilometer']),
        'owners_ordi': int(request.form['owners_ordi']),
        'tranmission': request.form['tranmission'],
        'fueltype': request.form['fueltype'],
        'seatingcapacity': int(request.form['seatingcapacity'])
    }
    
    print("Received Data:", dict_in)

    price = predicts.get_prediction(dict_in)

    return render_template("form.html", data=dict_in ,price=price)


if __name__ == "__main__":
    app.run(debug=True)
