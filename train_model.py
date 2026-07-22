"""
train_model.py
----------------
Trains a simple SMS Spam Classifier using Scikit-learn.

Model pipeline:
1. TF-IDF Vectorizer -> converts raw text into numerical features
2. Multinomial Naive Bayes -> classic, fast, effective algorithm for text classification

This script:
- Loads a small built-in labeled dataset (spam / ham messages)
- Splits it into train/test sets
- Trains the model
- Evaluates accuracy
- Saves the trained model + vectorizer to disk (model.pkl)

Run with: python train_model.py
"""

import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

# -----------------------------------------------------
# 1. Sample labeled dataset (in a real project, you'd load
#    this from a CSV -- e.g. the public "SMS Spam Collection" dataset)
# -----------------------------------------------------
data = [
    ("Congratulations! You've won a $1000 Walmart gift card. Click here to claim now!", "spam"),
    ("URGENT: Your account has been suspended. Verify your details immediately.", "spam"),
    ("FREE entry into our $5000 prize draw, text WIN to 80086 now!", "spam"),
    ("You have been selected for a cash reward. Reply YES to claim.", "spam"),
    ("Get cheap meds online, no prescription needed! Click now.", "spam"),
    ("Limited time offer! Buy one get one free, click the link now.", "spam"),
    ("Your loan has been approved, click here to receive $10,000 instantly.", "spam"),
    ("WINNER! As a valued customer you have been selected for a prize.", "spam"),
    ("Claim your free iPhone now by clicking this link!!!", "spam"),
    ("Act now! Your subscription is about to expire, renew for a discount.", "spam"),
    ("Hey, are we still meeting for lunch tomorrow?", "ham"),
    ("Can you send me the report before end of day?", "ham"),
    ("Happy birthday! Hope you have a great day.", "ham"),
    ("Don't forget to pick up milk on your way home.", "ham"),
    ("The meeting has been rescheduled to 3 PM.", "ham"),
    ("Thanks for helping me move last weekend, really appreciate it.", "ham"),
    ("Let's catch up over coffee this week.", "ham"),
    ("I'll call you once I'm done with work.", "ham"),
    ("Did you watch the game last night? It was great.", "ham"),
    ("Please review the attached document and let me know your thoughts.", "ham"),
    ("Reminder: your dentist appointment is tomorrow at 10 AM.", "ham"),
    ("Can we reschedule our call to next week?", "ham"),
    ("You just won a free cruise! Call now to claim your prize.", "spam"),
    ("Exclusive deal just for you, 90% off, buy now before it's gone!", "spam"),
    ("Hi mom, I'll be home late tonight, don't wait up for dinner.", "ham"),
    ("Your package has been delivered to your front door.", "ham"),
    ("Congratulations, you've been chosen to receive a free vacation package!", "spam"),
    ("Team lunch is scheduled for Friday at noon.", "ham"),
    ("Get rich quick! Invest now and double your money in a week.", "spam"),
    ("See you at the gym later today.", "ham"),
]

texts = [t[0] for t in data]
labels = [t[1] for t in data]

# -----------------------------------------------------
# 2. Split into train/test sets
# -----------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.25, random_state=42, stratify=labels
)

# -----------------------------------------------------
# 3. Build a pipeline: TF-IDF -> Naive Bayes
# -----------------------------------------------------
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("clf", MultinomialNB())
])

pipeline.fit(X_train, y_train)

# -----------------------------------------------------
# 4. Evaluate
# -----------------------------------------------------
y_pred = pipeline.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -----------------------------------------------------
# 5. Save the trained pipeline (vectorizer + model together)
# -----------------------------------------------------
with open("model.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("\nModel trained and saved to model.pkl")
