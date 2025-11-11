import numpy as np
from flask import Flask, request, jsonify, render_template
import pickle

app = Flask(__name__)

# Load Model
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    For rendering results on HTML GUI
    """

    data = list(request.form.values())  # get all form inputs

    processed = []
    for x in data:
        x = x.strip().lower()

        # Yes/No mapping
        if x == "yes":
            processed.append(1)
        elif x == "no":
            processed.append(0)

        # Gender Mapping
        elif x in ["male", "m"]:
            processed.append(1)
        elif x in ["female", "f"]:
            processed.append(0)

        else:
            try:
                processed.append(float(x))  # Convert numeric fields
            except:
                processed.append(0)  # If something unexpected appears

    # Convert to 2D array (required by sklearn)
    final_features = np.array([processed])

    prediction = model.predict(final_features)[0]

    if prediction == 0:
        result_text = 'The patient is not suffering from Autism disorder'
    else:
        result_text = 'The patient is suffering from Autism disorder'

    return render_template('index.html', prediction_text=result_text)

@app.route('/predict_api', methods=['POST'])
def predict_api():
    """
    For direct API calls through Postman / API clients
    """
    data = request.get_json(force=True)
    final_features = np.array([list(data.values())])
    prediction = model.predict(final_features)
    output = prediction[0]
    return jsonify(output)

if __name__ == "__main__":
    app.run(debug=True)
