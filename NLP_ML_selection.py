import pandas as pd
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer


df = pd.read_csv("finalData.csv")

def toLower(text):
    if not isinstance(text, str):
        text = str(text)
    return text.lower()

def remove_punc(text):
    exclude = string.punctuation
    if not isinstance(text, str):
        text = str(text)
    return text.translate(str.maketrans('','',exclude))

def remove_stopword(text):
    new_text = []
    for word in text.split():
        if word in stopwords.words('english'):
            new_text.append('')
        else:
            new_text.append(word)
    x = new_text[:]
    new_text.clear()
    return " ".join(x)

ps = PorterStemmer()              
def stemming(text):
    if not isinstance(text, str):
        text = str(text)
    return " ".join(ps.stem(word) for word in text.split())

def tokenize(text):                    
    return text.split()

def preprocessing(text):
    text = toLower(text)
    text = remove_punc(text)
    text = remove_stopword(text)
    text = stemming(text)
    text = tokenize(text)
    return text

df['Reports'] = df['Reports'].apply(preprocessing)


X_train, X_test, y_train, y_test = train_test_split(df['Reports'], df['Genre'],test_size=0.2, random_state=42, stratify=df['Genre'])
X_train = X_train.astype(str)
X_test = X_test.astype(str)

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_train_tfidf = tfidf.fit_transform(X_train.values)
X_test_tfidf = tfidf.transform(X_test.values)



models = {
    "LogisticRegression": LogisticRegression(),
    "NaiveBayes": MultinomialNB(),
    "scm": LinearSVC(),
    "RandomForest": RandomForestClassifier()
}

best_model = None
best_acc = 0

for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    preds = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, preds)
    print(f"{name} Accuracy: {acc:.4f}")
    if acc > best_acc:
        best_acc = acc
        best_model = model

print("best model is :",best_model)
print(best_model,"having accuracy : ",best_acc)

joblib.dump(best_model, "best_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("finish")