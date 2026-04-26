import os
import zipfile
import urllib.request
import joblib
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Configuration
DATA_DIR = "data"
DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
ZIP_PATH = os.path.join(DATA_DIR, "smsspamcollection.zip")
EXTRACTED_FILE = os.path.join(DATA_DIR, "SMSSpamCollection")

def download_dataset():
    """Downloads and extracts the SMS Spam Collection dataset."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        
    if not os.path.exists(EXTRACTED_FILE):
        print(f"Downloading dataset from {DATASET_URL}...")
        urllib.request.urlretrieve(DATASET_URL, ZIP_PATH)
        print("Extracting...")
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(DATA_DIR)
        print("Download and extraction complete.")
    else:
        print("Dataset already exists.")

def setup_nltk():
    """Downloads required NLTK resources."""
    print("Downloading NLTK resources...")
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)

def load_data():
    """Loads the dataset into a Pandas DataFrame."""
    print("Loading data...")
    # The dataset is tab-separated: label \t text
    df = pd.read_csv(EXTRACTED_FILE, sep='\t', header=None, names=['label', 'text'])
    
    # Map labels to binary values: spam=1, ham=0
    df['label'] = df['label'].map({'spam': 1, 'ham': 0})
    return df

def preprocess_text(text):
    """
    Preprocesses the text:
    - Lowercases
    - Tokenizes
    - Removes stopwords and non-alphabetic tokens
    """
    text = text.lower()
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    # Filter out stopwords and non-alphabetic characters
    filtered_tokens = [word for word in tokens if word.isalpha() and word not in stop_words]
    return " ".join(filtered_tokens)

def main():
    download_dataset()
    setup_nltk()
    
    df = load_data()
    
    print("Preprocessing text data...")
    # Apply preprocessing (this might take a few seconds)
    df['processed_text'] = df['text'].apply(preprocess_text)
    
    # Split data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        df['processed_text'], df['label'], test_size=0.2, random_state=42
    )
    
    print("Vectorizing with TF-IDF...")
    vectorizer = TfidfVectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print("Training Naive Bayes classifier...")
    classifier = MultinomialNB()
    classifier.fit(X_train_tfidf, y_train)
    
    print("Evaluating model...")
    y_pred = classifier.predict(X_test_tfidf)
    
    print("\n--- Confusion Matrix ---")
    print(confusion_matrix(y_test, y_pred))
    
    print("\n--- Classification Report ---")
    # target_names: 0='ham', 1='spam'
    print(classification_report(y_test, y_pred, target_names=['ham', 'spam']))
    
    # Predict demo function
    def predict_message(message):
        processed_msg = preprocess_text(message)
        vectorized_msg = vectorizer.transform([processed_msg])
        prediction = classifier.predict(vectorized_msg)[0]
        prob = classifier.predict_proba(vectorized_msg)[0]
        
        label = "SPAM" if prediction == 1 else "HAM"
        confidence = prob[prediction] * 100
        
        print(f"Message: '{message}'")
        print(f"Prediction: {label} (Confidence: {confidence:.2f}%)")
        print("-" * 30)

    print("\n--- Demo Predictions ---")
    predict_message("Congratulations! You've won a $1,000 Walmart gift card. Click here to claim now.")
    predict_message("Hey, are we still on for lunch tomorrow at noon?")
    predict_message("URGENT! Your account has been compromised. Reply with your PIN to secure it.")
    predict_message("Can you send me the report by Friday? Thanks.")

    print("\nSaving model and vectorizer...")
    joblib.dump(classifier, "model.pkl")
    joblib.dump(vectorizer, "vectorizer.pkl")
    print("Model saved to model.pkl and vectorizer.pkl.")

if __name__ == "__main__":
    main()
