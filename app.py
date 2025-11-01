from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# load model
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    cgpa = float(request.form['cgpa'])
    iq = float(request.form['iq'])

    features = np.array([[cgpa, iq]])
    result = model.predict(features)[0]

    if result == 1:
        output = " The student is likely to get placed!"
    else:
        output = " The student might not get placed."

    return render_template('index.html', prediction_text=output)

if __name__ == '__main__':
    app.run(debug=True)
