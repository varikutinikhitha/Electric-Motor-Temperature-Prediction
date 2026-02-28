import numpy as np
from flask import Flask, request, render_template
import joblib

app = Flask(__name__)

model = joblib.load('model.save')
trans = joblib.load('transform.save')


@app.route('/')
def index():
    return render_template('Manual_predict.html')


@app.route('/y_predict', methods=['POST'])
def y_predict():
    x_test = [[float(x) for x in request.form.values()]]
    print('Raw input:', x_test)
    x_test_scaled = trans.transform(x_test)
    print('Scaled input:', x_test_scaled)
    pred = model.predict(x_test_scaled)
    predicted_temp = round(float(pred[0]), 4)
    print('Prediction:', predicted_temp)
    prediction_text = f'Permanent Magnet Surface Temperature: {predicted_temp} °C'
    return render_template('Manual_predict.html', prediction_text=prediction_text)


if __name__ == '__main__':
    app.run(host='0.0.0.0', debug=True)
