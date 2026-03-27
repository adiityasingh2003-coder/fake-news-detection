

import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


nltk.download('stopwords')


data = pd.read_csv("15_fake_news_detection.csv", header=None)
data.columns = ["title", "text", "label"]

# Combine title and text
data["content"] = data["title"] + " " + data["text"]

# Clean labels
data["label"] = data["label"].astype(str).str.strip().str.lower()
data["label"] = data["label"].map({"real":1, "fake":0})

# Remove invalid rows
data = data.dropna()


stop_words = set(stopwords.words("english"))
ps = PorterStemmer()

def preprocess(text):

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation and numbers
    text = re.sub('[^a-zA-Z]', ' ', text)

    # Tokenization
    words = text.split()

    # Remove stopwords + apply stemming
    words = [ps.stem(word) for word in words if word not in stop_words]

    return " ".join(words)


data["content"] = data["content"].apply(preprocess)

X = data["content"]
y = data["label"]




X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)




vectorizer = TfidfVectorizer(max_features=5000)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)




models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier()
}

accuracies = {}

plt.figure(figsize=(15,4))


for i,(name,model) in enumerate(models.items()):

    # Train
    model.fit(X_train_vec,y_train)

    # Predict
    y_pred = model.predict(X_test_vec)

    # Accuracy
    acc = accuracy_score(y_test,y_pred)
    accuracies[name] = acc

    print(f"{name} Accuracy:",acc)

    # Confusion Matrix
    cm = confusion_matrix(y_test,y_pred)

    plt.subplot(1,3,i+1)
    sns.heatmap(cm,annot=True,fmt="d",cmap="Blues")
    plt.title(name)


plt.show()




plt.figure(figsize=(6,6))

plt.pie(
    accuracies.values(),
    labels=accuracies.keys(),
    autopct="%1.2f%%",
    startangle=140
)

plt.title("Model Accuracy Comparison")

plt.show()




plt.figure(figsize=(8,5))

plt.bar(accuracies.keys(), accuracies.values())

plt.title("Model Accuracy Comparison")

plt.xlabel("Models")

plt.ylabel("Accuracy")

plt.show()




best_model_name = max(accuracies,key=accuracies.get)
print("\nBest Model:",best_model_name)

best_model = models[best_model_name]




pickle.dump(best_model,open("model.pkl","wb"))
pickle.dump(vectorizer,open("vectorizer.pkl","wb"))

print("Best model saved successfully")