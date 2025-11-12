import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer , WordNetLemmatizer

nltk.download("stopwords")
nltk.download("words")
nltk.download("punkt")
nltk.download('wordnet')

nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')

# Load model and vectorizer
model = joblib.load("twitter_sentiment_rf_model.pkl")
v = joblib.load("count_vectorizer.pkl")

def processword(text):
    # smaller convert
    text = text.lower()

    # remove puntuations
    text = re.sub(r"[^\w\s]", "", text)

    # remove numbers
    text = re.sub(r"\d+", "", text)

    #split text into tokens
    tokens = word_tokenize(text)

    #remove stopwords
    stop_wprds = set(stopwords.words("English"))
    tokens = [word for word in tokens if word not in stop_wprds]

    # Stemmer
    stemmer = PorterStemmer()
    stemmer_token = [stemmer.stem(token) for token in tokens]

    ## Lemmatizer
    lematizer = WordNetLemmatizer()
    lemmatize_token = [lematizer.lemmatize(token) for token in stemmer_token]

    return " ".join(lemmatize_token)


def predict_sentiment(Text):
    processed_Text = processword(Text)

    # Transform the preprocessed text into CountVectorizer vectors
    X_new = v.transform([processed_Text])

    # Make predictions
    predicted_sentiment = model.predict(X_new) # prediction using RandomForest model

    # Print the predicted sentiment
    print("Predicted sentiment:", predicted_sentiment)



predict_sentiment("panchayath road is still not fixed")
