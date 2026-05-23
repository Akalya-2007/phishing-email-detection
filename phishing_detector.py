import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load Dataset
data = pd.read_csv("emails.csv")

# Convert text into features
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data["text"])
y = data["label"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = MultinomialNB()
model.fit(X_train, y_train)

# Test Model
y_pred = model.predict(X_test)

# Results
print("========== MODEL PERFORMANCE ==========")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Function to detect phishing indicators
def analyze_email(email):

    score = 0

    suspicious_keywords = [
        "click here",
        "verify",
        "urgent",
        "reward",
        "free",
        "winner",
        "account suspended",
        "password",
        "bank"
    ]

    print("\n========== EMAIL ANALYSIS ==========")

    # Condition 1 - URL Detection
    if re.search(r"http[s]?://", email):
        print("⚠ URL Found")
        score += 1

    # Condition 2 - Suspicious Keywords
    for word in suspicious_keywords:
        if word.lower() in email.lower():
            print(f"⚠ Suspicious Keyword: {word}")
            score += 1

    # Condition 3 - Excessive Exclamation Marks
    if email.count("!") > 2:
        print("⚠ Too many exclamation marks")
        score += 1

    # ML Prediction
    email_vector = vectorizer.transform([email])
    prediction = model.predict(email_vector)

    print("\nMachine Learning Prediction:", prediction[0])

    if score >= 2:
        print("Risk Level: HIGH")
    elif score == 1:
        print("Risk Level: MEDIUM")
    else:
        print("Risk Level: LOW")


# User Input
user_email = input("\nEnter Email Content:\n")
analyze_email(user_email)