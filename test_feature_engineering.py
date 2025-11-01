import os
import sys

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,project_root)

from src.data_loader import load_email_data
from src.data_preprocessor import TextPreprocessor
from src.feature_engineering import FeatureEngineering

filePath = 'data/raw/email.csv'

df = load_email_data(filePath)
print(f"Loaded data of {len(df)}")
preprocessor = TextPreprocessor(remove_punctuation=True, lowercase=True, remove_number=False, remove_stop_words=True)

print("\nPreprocessing Started")
df['Message_cleaned'] = df['Message'].apply(preprocessor.clean_text)
print("\nPreprocessing Completed")

#Split data into spam and ham

spam_messages = df[df['Category'] == 'spam']['Message_cleaned']
ham_messages = df[df['Category'] == 'ham']['Message_cleaned']

#Create feature extractor
print("\n" + "=" * 80)
print("CREATING TF-IDF FEATURES")
print("=" * 80)

feature_extractor = FeatureEngineering(max_features=1000, ngram_range=(1,2), min_df=2)

all_messages = df['Message_cleaned']
tfidf_matrix = feature_extractor.fit_transform(all_messages)

#Get Top Features overall

print("\n" + "=" * 80)
print("TOP 20 FEATURES (OVERALL)")
print("=" * 80)

top_features = feature_extractor.get_top_features(tfidf_matrx=tfidf_matrix, top_n=20)

for i, (feature, avg_score) in enumerate(top_features, 1):
    print(f"{i:2}. {feature:30} : {avg_score:.4f}")

# Analyze spam vs ham separately
print("\n" + "=" * 80)
print("TOP FEATURES IN SPAM MESSAGES")
print("=" * 80)

spam_tfidf_matrix = feature_extractor.transform(spam_messages)
spam_top_features = feature_extractor.get_top_features(spam_tfidf_matrix)

for i, (spam_feature, spam_score) in enumerate(spam_top_features,1):
    print(f"{i:2}. {spam_feature:30} : {spam_score:.4f}")

print("\n" + "=" * 80)
print("TOP FEATURES IN HAM MESSAGES")
print("=" * 80)

ham_tfidf_matrix = feature_extractor.transform(ham_messages)
ham_top_features = feature_extractor.get_top_features(ham_tfidf_matrix)

for i, (ham_feature, ham_score) in enumerate(ham_top_features,1):
    print(f"{i:2}. {ham_feature:30} : {ham_score:.4f}")    


print("\n" + "=" * 80)
print("EXAMPLE: FEATURE VECTOR FOR ONE MESSAGE")
print("=" * 80)
sample_msg = df.iloc[0]['Message_cleaned']
sample_vector = feature_extractor.transform([sample_msg])


print(f"Message: {sample_msg[:100]}...")
print(f"\nFeature vector shape: {sample_vector.shape}")
print(f"Number of non-zero features: {sample_vector.nnz}")
print(f"\nTop 10 features in this message:")

# Get feature indices and scores
feature_names = feature_extractor.get_features_name()
sample_array = sample_vector.toarray()[0]
feature_scores = [(feature_names[i], sample_array[i]) for i in range(len(sample_array)) if sample_array[i] > 0]
feature_scores.sort(key=lambda x: x[1], reverse=True)

for feature, score in feature_scores[:10]:
    print(f"  {feature:30} : {score:.4f}")


# Checking unigram bigram features separately

feature_names = feature_extractor.get_features_name()

unigrams =  [f for f in feature_names if ' ' not in f]
bigrams =  [f for f in feature_names if ' ' in f]

total_feature_names = len(feature_names)

print(f"Total Features Names count {total_feature_names}")
print(f"Uni Features Names count {len(unigrams)}")
print(f"Bigrams Feature Names count {len(bigrams)}")

#Show top bigrams in spam
print("\n" + "=" * 80)
print("TOP BIGRAMS IN SPAM MESSAGES")
print("=" * 80)

spam_array = spam_tfidf_matrix.mean(axis=0).A1 # A1 flatten to 1D Array

#Get only bigram scores

bigram_scores = [(feature_names[i], spam_array[i]) for i in range(len(feature_names)) if ' ' in feature_names[i]]
bigram_scores.sort(key=lambda x : x[1], reverse=True)

for i , (bigram, score) in enumerate(bigram_scores[:20], 1 ):
    print(f"{i:2}. {bigram:30}: {score:.4f}")

