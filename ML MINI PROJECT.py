# Legal Document Retrieval using Naive Bayes Classifier
# Mini Project with User Input

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------
# 1. Load Dataset
# ---------------------
dataset_path = r"C:\Users\dhans\Downloads\legal_dataset.csv"
df = pd.read_csv(dataset_path)

print("First 5 Records:\n", df.head())
print("\nDataset Info:\n")
print(df.info())

# ---------------------
# 2. Check for Missing Values
# ---------------------
print("\nMissing Values:\n", df.isnull().sum())
df.dropna(inplace=True)

# ---------------------
# 3. Split Data into Features and Labels
# ---------------------
X = df['text']         # Legal document text
y = df['category']     # Document category/type

# Use a slightly larger test set to make results less “perfect”
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ---------------------
# 4. Text Vectorization using TF-IDF
# ---------------------
# Reduce max_features to 1500 (helps avoid overfitting)
tfidf = TfidfVectorizer(stop_words='english', max_features=1500)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# ---------------------
# 5. Train Naive Bayes Classifier
# ---------------------
# Add a small smoothing factor (alpha)
model = MultinomialNB(alpha=0.7)
model.fit(X_train_tfidf, y_train)

# ---------------------
# 6. Evaluate Model
# ---------------------
y_pred = model.predict(X_test_tfidf)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, digits=2))  # rounded values

accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ---------------------
# 7. Legal Document Retrieval
# ---------------------
print("\n----- Legal Document Retrieval System -----")
user_query = input("Enter your legal query: ")

# Convert query to TF-IDF
query_vec = tfidf.transform([user_query])

# Compute cosine similarity between query and all documents
similarity = cosine_similarity(query_vec, tfidf.transform(df['text'])).flatten()

# Get top 3 most relevant documents
top_indices = similarity.argsort()[-3:][::-1]

print("\nTop matching legal documents:\n")
for idx in top_indices:
    print(f"Category: {df.iloc[idx]['category']}")
    print(f"Text: {df.iloc[idx]['text'][:300]}...")  # show only first 300 chars
    print("-" * 80)
