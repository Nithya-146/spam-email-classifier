from flask import Flask, request, jsonify, render_template
import joblib
from classifier import preprocess_text
import nltk

app = Flask(__name__)

# Load model and vectorizer at startup
model = None
vectorizer = None

def load_models():
    global model, vectorizer
    print("Loading models...")
    try:
        model = joblib.load("model.pkl")
        vectorizer = joblib.load("vectorizer.pkl")
        nltk.download('stopwords', quiet=True)
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        print("Models loaded successfully.")
    except Exception as e:
        print(f"Error loading models: {e}")
        print("Please run 'python classifier.py' first to train and save the model.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or vectorizer is None:
        return jsonify({"error": "Model not loaded. Please train the model first."}), 500

    data = request.get_json()
    message = data.get("message", "")
    
    if not message.strip():
        return jsonify({"error": "Empty message"}), 400

    processed_msg = preprocess_text(message)
    vectorized_msg = vectorizer.transform([processed_msg])
    prediction = model.predict(vectorized_msg)[0]
    prob = model.predict_proba(vectorized_msg)[0]

    label = "SPAM" if prediction == 1 else "HAM"
    confidence = float(prob[prediction] * 100)

    return jsonify({
        "prediction": label,
        "confidence": round(confidence, 2),
        "message": message
    })

if __name__ == "__main__":
    load_models()
    app.run(debug=True, port=5000)
