import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

classes = ["spam", "primary", "promotion", "social"]

data = {
    "text": [
        # spam
        "win a free cash prize now",
        "congratulations you won a lottery",
        "urgent verify your bank account immediately",
        "get cheap loans fast no credit check",
        "free entry win cash today",
        "click here to claim your inheritance",
        "earn money fast working from home",
        "your account is suspended click link",
        "free gift card claim immediately",
        "guaranteed weight loss pills order now",
        # primary
        "meeting at 10 am tomorrow",
        "please review the project report",
        "can we reschedule the call",
        "see attached notes from class",
        "assignment due on friday",
        "thanks for your help yesterday",
        "schedule the project meeting",
        "your flight itinerary is confirmed",
        "monthly bank statement is ready",
        "doctor appointment reminder for monday",
        # promotion
        "50 percent off sale ends tonight",
        "limited time offer buy one get one free",
        "exclusive discount coupon inside",
        "flash sale on all electronics",
        "free shipping on your next order",
        "subscribe now and save big",
        "special deal just for you",
        "clearance event up to 70 percent off",
        "summer collection is now live shop now",
        "weekend mega sale starts today",
        # social
        "john commented on your photo",
        "you have a new friend request",
        "sarah tagged you in a post",
        "someone liked your recent video",
        "new message in the group chat",
        "alex started following your profile",
        "check out trending posts from friends",
        "you were mentioned in a tweet",
        "invitation to join the community event",
        "happy birthday wishes on your wall",
    ],
    "label": (
        ["spam"] * 10
        + ["primary"] * 10
        + ["promotion"] * 10
        + ["social"] * 10
    ),
}

df = pd.DataFrame(data)
print("Dataset shape:", df.shape)
print(df.head())

# Stratified split keeps all 4 classes balanced in train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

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
print(confusion_matrix(y_test, y_pred, labels=classes))
print("\n", classification_report(y_test, y_pred, zero_division=0))

new_emails = [
    "urgent click here to win free cash prize",
    "project meeting tomorrow at 10 am",
    "flash sale 50 percent discount coupon today",
    "sarah liked and commented on your photo",
]
new_vec = vectorizer.transform(new_emails)
predictions = model.predict(new_vec)
probabilities = model.predict_proba(new_vec)

for email, pred, prob in zip(new_emails, predictions, probabilities):
  prob_str = ", ".join(
      f"{cls}: {p:.2f}" for cls, p in zip(model.classes_, prob)
  )
  print(f"'{email}' -> {pred}  ({prob_str})")
