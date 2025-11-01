import sys
import os
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

import pandas as pd
from src.data_loader import load_email_data
from src.data_preprocessor import TextPreprocessor
from src.feature_engineering import FeatureEngineering

print("=" * 80)
print("TESTING COMBINED FEATURES")
print("=" * 80)

# Load and preprocess data
df = load_email_data('data/raw/email.csv')

preprocessor = TextPreprocessor(
    lowercase=True,
    remove_punctuation=True,
    remove_number=False,
    remove_stop_words=True
)

print("\n🧹 Preprocessing...")
df['Message_cleaned'] = df['Message'].apply(preprocessor.clean_text)

# Create TF-IDF features
feature_extractor = FeatureEngineering(max_features=1000, ngram_range=(1, 2), min_df=2)
tfidf_matrix = feature_extractor.fit_transform(df['Message_cleaned'])

# Create combined features
combined_features = feature_extractor.create_combined_features(
    df=df,
    text_column='Message_cleaned',
    tfidf_matrix=tfidf_matrix
)

print("\n" + "=" * 80)
print("FEATURE SUMMARY")
print("=" * 80)
print(f"Total samples: {len(combined_features)}")
print(f"Total features: {len(combined_features.columns)}")
print(f"\nSamples per feature: {len(combined_features) / len(combined_features.columns):.2f}")

# Show sample of additional features
print("\n" + "=" * 80)
print("ADDITIONAL FEATURES - SPAM vs HAM COMPARISON")
print("=" * 80)

additional_cols = [col for col in combined_features.columns if not col.startswith('tfidf_')]
additional_features_df = combined_features[additional_cols].copy()
additional_features_df['Category'] = df['Category'].values

spam_stats = additional_features_df[additional_features_df['Category'] == 'spam'].describe()
ham_stats = additional_features_df[additional_features_df['Category'] == 'ham'].describe()

print("\nSPAM STATISTICS:")
print(spam_stats.loc['mean'].to_string())

print("\n\nHAM STATISTICS:")
print(ham_stats.loc['mean'].to_string())

# Show correlation of additional features with spam
print("\n" + "=" * 80)
print("ADDITIONAL FEATURE CORRELATIONS WITH SPAM")
print("=" * 80)

additional_features_df['is_spam'] = (additional_features_df['Category'] == 'spam').astype(int)
correlations = additional_features_df[additional_cols].corrwith(additional_features_df['is_spam'])
correlations_sorted = correlations.sort_values(ascending=False)

for feature, corr in correlations_sorted.items():
    print(f"{feature:25} : {corr:7.4f}")

# Save combined features for model training
output_df = combined_features.copy()
output_df['Category'] = df['Category'].values
output_df.to_csv('data/processed/features_combined.csv', index=False)
print(f"\n Combined features saved to: data/processed/features_combined.csv")

# Show example
print("\n" + "=" * 80)
print("EXAMPLE: FEATURE VECTOR FOR ONE SPAM MESSAGE")
print("=" * 80)

spam_idx = df[df['Category'] == 'spam'].index[0]
print(f"\nOriginal: {df.loc[spam_idx, 'Message'][:100]}...")
print(f"\nCleaned: {df.loc[spam_idx, 'Message_cleaned'][:100]}...")

print(f"\nAdditional features:")
for col in additional_cols:
    print(f"  {col:25} : {combined_features.loc[spam_idx, col]}")

print(f"\nTop 10 TF-IDF features:")
tfidf_cols = [col for col in combined_features.columns if col.startswith('tfidf_')]
row_values = combined_features.loc[spam_idx, tfidf_cols]
top_tfidf = row_values.nlargest(10)
for col, val in top_tfidf.items():
    feature_name = col.replace('tfidf_', '')
    print(f"  {feature_name:25} : {val:.4f}")