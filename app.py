from flask import Flask, render_template, request, jsonify
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Download required NLTK data
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

app = Flask(__name__)

# Load model and vectorizer
model = joblib.load("twitter_sentiment_rf_model.pkl")
v = joblib.load("count_vectorizer.pkl")

def processword(text):
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuations
    text = re.sub(r"[^\w\s]", "", text)
    
    # Remove numbers
    text = re.sub(r"\d+", "", text)
    
    # Split text into tokens
    tokens = word_tokenize(text)
    
    # Remove stopwords
    stop_wprds = set(stopwords.words("english"))
    tokens = [word for word in tokens if word not in stop_wprds]
    
    # Stemmer
    stemmer = PorterStemmer()
    stemmer_token = [stemmer.stem(token) for token in tokens]
    
    # Lemmatizer
    lematizer = WordNetLemmatizer()
    lemmatize_token = [lematizer.lemmatize(token) for token in stemmer_token]
    
    return " ".join(lemmatize_token)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        text = request.json['text']
        
        # Preprocess the text
        processed_text = processword(text)
        
        # Transform and predict
        X_new = v.transform([processed_text])
        prediction = model.predict(X_new)[0]
        
        return jsonify({
            'success': True,
            'sentiment': str(prediction),
            'original_text': text
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True)