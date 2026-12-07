import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = {
    "text": [
        # spam
        "win a free prize now",
        "free offer just for you",
        "claim your free gift today",
        "limited offer buy now",
        "congratulations you won cash prize",
        "get cheap loans fast",
        "free entry win cash now",
        "exclusive offer click here",
        "earn money fast free",
        "urgent offer claim your prize",
        # ham
        "meeting at 10 am tomorrow",
        "please review the project report",
        "lunch with the team today",
        "can we reschedule the call",
        "see attached notes from class",
        "happy birthday have a great day",
        "dinner at home tonight",
        "assignment due on friday",
        "thanks for your help yesterday",
        "schedule the project meeting",
    ],
    "label": ["spam"] * 10 + ["ham"] * 10,
}
df = pd.DataFrame(data)
print(df.shape)
print(df.head(7))

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2)
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)   
X_test_vec = vectorizer.transform(X_test)         
print("Vocabulary size:", len(vectorizer.vocabulary_))

model = MultinomialNB(alpha=1.0)
model.fit(X_train_vec, y_train)
print("Model is successfully trained")

y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion matrix (rows = actual, cols = predicted):")
print(confusion_matrix(y_test, y_pred, labels=["ham", "spam"]))
print("\n", classification_report(y_test, y_pred, zero_division=0))

new_emails = [
    "free offer win cash now",
    "project meeting tomorrow",
]
new_vec = vectorizer.transform(new_emails)
predictions = model.predict(new_vec)
probabilities = model.predict_proba(new_vec)

for email, pred, prob in zip(new_emails, predictions, probabilities):
    print(f"'{email}' -> {pred}  (ham: {prob[0]:.2f}, spam: {prob[1]:.2f})")