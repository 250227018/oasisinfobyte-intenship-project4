import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# ==========================
# 1. Load Dataset
# ==========================

df = pd.read_csv("C:/Users/hp/OneDrive/Desktop/datasets/Twitter_Data.csv")

print("Dataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

# ==========================
# 2. Data Cleaning
# ==========================

df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

print("\nShape After Cleaning:", df.shape)

# Save cleaned dataset
df.to_csv("cleaned_twitter_data.csv", index=False)

# ==========================
# 3. Sentiment Distribution
# ==========================

plt.figure(figsize=(6,4))
df["category"].value_counts().plot(kind="bar")

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")

plt.tight_layout()

plt.savefig("sentiment_distribution.png")
plt.show()

# ==========================
# 4. Feature Engineering
# ==========================

X = df["clean_text"]
y = df["category"]

vectorizer = TfidfVectorizer(stop_words="english")

X = vectorizer.fit_transform(X)

# ==========================
# 5. Train Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# 6. Train Model
# ==========================

model = MultinomialNB()

model.fit(X_train, y_train)

# ==========================
# 7. Prediction
# ==========================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==========================
# 8. Save Results
# ==========================

with open("model_results.txt", "w") as file:
    file.write("Twitter Sentiment Analysis Results\n")
    file.write("="*40 + "\n\n")

    file.write(f"Accuracy: {accuracy}\n\n")

    file.write("Classification Report:\n")
    file.write(classification_report(y_test, y_pred))

print("\nFiles Saved Successfully!")
print("1. cleaned_twitter_data.csv")
print("2. sentiment_distribution.png")
print("3. model_results.txt")