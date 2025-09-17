# Movie Review Sentiment Analysis Project
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import warnings
warnings.filterwarnings('ignore')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

print("Movie Review Sentiment Analysis Project")
print("=" * 50)

print("\n1. Loading and Exploring Data")
print("-" * 30)


try:
    df = pd.read_csv('IMDB Dataset.csv')
    print(f"Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    print(f"\nFirst few rows:")
    print(df.head())
    
    print(f"\nDataset info:")
    print(df.info())
    
    print(f"\nSentiment distribution:")
    print(df['sentiment'].value_counts())
    
    print(f"\nMissing values:")
    print(df.isnull().sum())
    
except FileNotFoundError:
    print("Dataset not found! Please download 'IMDB Dataset.csv' from Kaggle:")
    print("https://www.kaggle.com/datasets/lakshmi25npathi/imdb-movie-reviews")
    print("\nCreating sample data for demonstration...")
    
    sample_reviews = [
        "This movie was absolutely fantastic! Great acting and storyline.",
        "Terrible film, waste of time. Poor acting and boring plot.",
        "Amazing cinematography and excellent performances by all actors.",
        "Not worth watching. Very disappointing and poorly executed.",
        "One of the best movies I've ever seen! Highly recommended.",
        "Boring and predictable. Nothing new or exciting.",
        "Brilliant direction and outstanding performances.",
        "Awful movie with terrible script and bad acting."
    ]
    sample_sentiments = ['positive', 'negative', 'positive', 'negative', 
                        'positive', 'negative', 'positive', 'negative']
    
    df = pd.DataFrame({
        'review': sample_reviews * 1000, 
        'sentiment': sample_sentiments * 1000
    })
    print(f"Sample dataset created with shape: {df.shape}")

print("\n\n2. Data Preprocessing")
print("-" * 30)

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """Clean and preprocess text data"""
    text = text.lower()
    
    text = re.sub(r'<.*?>', '', text)
    
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    text = re.sub(r'\s+', ' ', text).strip()
    
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    
    return ' '.join(words)

print("Preprocessing text data...")
df['cleaned_review'] = df['review'].apply(preprocess_text)

print("\nExample of text preprocessing:")
print(f"Original: {df['review'].iloc[0][:100]}...")
print(f"Cleaned:  {df['cleaned_review'].iloc[0][:100]}...")

print("\n\n3. Data Splitting (70% Train, 30% Test)")
print("-" * 30)

X = df['cleaned_review']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"Training set size: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
print(f"Testing set size: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
print(f"\nTraining set sentiment distribution:")
print(y_train.value_counts())
print(f"\nTesting set sentiment distribution:")
print(y_test.value_counts())

print("\n\n4. Feature Extraction using TF-IDF")
print("-" * 30)

tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

print("Extracting features from training data...")
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print(f"Feature matrix shape - Train: {X_train_tfidf.shape}")
print(f"Feature matrix shape - Test: {X_test_tfidf.shape}")
print(f"Number of features: {len(tfidf.get_feature_names_out())}")

print("\n\n5. Model Training and Evaluation")
print("-" * 30)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Naive Bayes': MultinomialNB(),
    'SVM': SVC(random_state=42, probability=True),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")

    model.fit(X_train_tfidf, y_train)
    
    y_pred = model.predict(X_test_tfidf)
    
    accuracy = accuracy_score(y_test, y_pred)
    results[name] = accuracy
    
    print(f"{name} Accuracy: {accuracy:.4f}")
    
    if name == 'Logistic Regression':
        print(f"\nDetailed Evaluation for {name}:")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Negative', 'Positive'],
                   yticklabels=['Negative', 'Positive'])
        plt.title(f'Confusion Matrix - {name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()

print("\n\n6. Model Comparison")
print("-" * 30)

sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)

print("Model Performance Ranking:")
for i, (model, accuracy) in enumerate(sorted_results, 1):
    print(f"{i}. {model}: {accuracy:.4f}")

plt.figure(figsize=(10, 6))
models_list = list(results.keys())
accuracies = list(results.values())

plt.bar(models_list, accuracies, color=['skyblue', 'lightcoral', 'lightgreen', 'orange'])
plt.title('Model Performance Comparison')
plt.xlabel('Models')
plt.ylabel('Accuracy')
plt.xticks(rotation=45)
plt.ylim(0, 1)

for i, accuracy in enumerate(accuracies):
    plt.text(i, accuracy + 0.01, f'{accuracy:.3f}', ha='center')

plt.tight_layout()
plt.show()

print("\n\n7. Final Model Pipeline")
print("-" * 30)

best_model_name = sorted_results[0][0]
best_accuracy = sorted_results[0][1]
print(f"Best Model: {best_model_name} with accuracy: {best_accuracy:.4f}")


if best_model_name == 'Logistic Regression':
    best_model = LogisticRegression(random_state=42, max_iter=1000)
elif best_model_name == 'Naive Bayes':
    best_model = MultinomialNB()
elif best_model_name == 'SVM':
    best_model = SVC(random_state=42, probability=True)
else:
    best_model = RandomForestClassifier(n_estimators=100, random_state=42)

final_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1, 2), 
                             min_df=2, max_df=0.95)),
    ('classifier', best_model)
])


print("Training final pipeline...")
final_pipeline.fit(X_train, y_train)


final_predictions = final_pipeline.predict(X_test)
final_accuracy = accuracy_score(y_test, final_predictions)

print(f"Final Pipeline Accuracy: {final_accuracy:.4f}")
print("\n\n8. Prediction Function")
print("-" * 30)

def predict_sentiment(text, pipeline=final_pipeline):
    """Predict sentiment for new text"""
    cleaned_text = preprocess_text(text)
    prediction = pipeline.predict([cleaned_text])[0]
    probability = pipeline.predict_proba([cleaned_text])[0]
    
    return {
        'text': text,
        'prediction': prediction,
        'confidence': max(probability)
    }

test_reviews = [
    "This movie was absolutely amazing! I loved every minute of it.",
    "Terrible film, complete waste of time and money.",
    "Not bad, but could have been better. Average movie.",
    "Outstanding performance by all actors. Highly recommended!"
]

print("Testing prediction function:")
for review in test_reviews:
    result = predict_sentiment(review)
    print(f"Review: {result['text']}")
    print(f"Prediction: {result['prediction']} (Confidence: {result['confidence']:.3f})")
    print("-" * 50)


print("\n\n9. Feature Importance Analysis")
print("-" * 30)

if best_model_name == 'Logistic Regression':

    feature_names = final_pipeline.named_steps['tfidf'].get_feature_names_out()
    coefficients = final_pipeline.named_steps['classifier'].coef_[0]
    
    
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'coefficient': coefficients
    })
    
   
    top_positive = feature_importance.nlargest(10, 'coefficient')
    print("Top 10 features indicating POSITIVE sentiment:")
    for i, row in top_positive.iterrows():
        print(f"{row['feature']}: {row['coefficient']:.4f}")
    
    
    top_negative = feature_importance.nsmallest(10, 'coefficient')
    print("\nTop 10 features indicating NEGATIVE sentiment:")
    for i, row in top_negative.iterrows():
        print(f"{row['feature']}: {row['coefficient']:.4f}")

print("\n" + "="*50)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("="*50)

print("\nPROJECT SUMMARY:")
print(f"• Dataset: IMDB Movie Reviews")
print(f"• Total samples: {len(df)}")
print(f"• Training samples: {len(X_train)} (70%)")
print(f"• Testing samples: {len(X_test)} (30%)")
print(f"• Best Model: {best_model_name}")
print(f"• Final Accuracy: {final_accuracy:.4f}")
print(f"• Features: TF-IDF with {len(tfidf.get_feature_names_out())} dimensions")

