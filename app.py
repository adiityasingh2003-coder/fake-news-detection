from flask import Flask, request, jsonify, render_template
import pickle

app = Flask(__name__)
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json["news"]

    vec = vectorizer.transform([data])

    prediction = model.predict(vec)[0]

    if prediction == 1:
        result = "Real News"
    else:
        result = "Fake News"

    return jsonify({"prediction": result})


if __name__ == "__main__":
    app.run(debug=True)