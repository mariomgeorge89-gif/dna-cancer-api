%%writefile app.py
from flask import Flask, request, jsonify
import joblib
import numpy as np
import re
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

model = joblib.load("dna_logistic_model.pkl")
sim_vectorizer = joblib.load("similarity_vectorizer.pkl")
X_sim = joblib.load("similarity_matrix.pkl")
df_cancer = joblib.load("cancer_database.pkl")

def get_kmers(sequence, k=6):
    return " ".join(sequence[i:i+k] for i in range(len(sequence)-k+1))

def predict_sequence(sequence):

    sequence = sequence.upper()

    kmers = get_kmers(sequence)

    pred = model.predict([kmers])[0]

    if pred == 0:
        return {"Status":"Healthy"}

    input_vec = sim_vectorizer.transform([kmers])

    similarities = cosine_similarity(input_vec, X_sim)[0]

    idx = similarities.argmax()

    row = df_cancer.iloc[idx]

    return {
        "Status":"Cancer",
        "Type":row["cancer_type"],
        "Risk Level":row["risk_level"]
    }

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    sequence = data["sequence"]

    result = predict_sequence(sequence)

    return jsonify(result)

app.run(host="0.0.0.0", port=5000)
