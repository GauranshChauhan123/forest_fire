from flask import Flask,request,render_template,jsonify
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler

app= Flask(__name__)
ridge_model=pickle.load(open('models/ridge.pkl','rb'))
scaler_model=pickle.load(open('models/scaler.pkl','rb'))
@app.route('/')
def home():
    return render_template('index.html')
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == "POST":
        try:
            # Safely extract and convert inputs
            Temperature = float(request.form.get("Temperature", 0))
            RH = float(request.form.get("RH", 0))
            Ws = float(request.form.get("ws", 0))
            Rain = float(request.form.get("Rain", 0))
            FFMC = float(request.form.get("FFMC", 0))
            DMC = float(request.form.get("DMC", 0))
            ISI = float(request.form.get("ISI", 0))
            Classes = float(request.form.get("Classes", 0))
            Region = float(request.form.get("Region", 0))

            # Scale and predict
            data = scaler_model.transform([[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]])
            result = ridge_model.predict(data)

            return render_template('form.html', result=result[0])
        
        except Exception as e:
            # Show error on the page (only in dev mode)
            return f"Error: {e}", 500

    else:
        return render_template('form.html')

    

if __name__=="__main__":
    app.run(host="0.0.0.0")