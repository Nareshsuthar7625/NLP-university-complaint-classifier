import string
import joblib
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

def remove_punc(text):
    exclude = string.punctuation
    if not isinstance(text, str):
        text = str(text)
    return text.translate(str.maketrans('','',exclude))

ps = PorterStemmer()              
def stemming(text):
    if not isinstance(text, str):
        text = str(text)
    return " ".join(ps.stem(word) for word in text.split())

def clean_text(text):
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = remove_punc(text)
    text = stemming(text)
    return text.strip()


def predict_genre(new_texts):
    model = joblib.load("best_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")

    if isinstance(new_texts, str):
        new_texts = [new_texts]

    cleaned = [clean_text(text) for text in new_texts]
    features = vectorizer.transform(cleaned)
    predictions = model.predict(features)

    return predictions


#input and predict
for i in range(0,100):
    comp = input("enter your issue : ")
    if comp == "no":
        break
    print(predict_genre(comp))
