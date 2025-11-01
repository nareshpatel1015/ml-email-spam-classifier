import sys
import os

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,project_root)

from src.data_preprocessor import TextPreprocessor
from src.data_loader import load_email_data

file_path = 'data/raw/email.csv'
data = load_email_data(file_path)
# Test messages
test_messages = [
    "FREE!!! Win $1000 NOW! Call 12345",
    "Hello, how are you today?",
    "URGENT: You've won a PRIZE!!! Text 54321"
]

print("*"*70)
print("TESTING TEXT PREPROCESSING ")
print("*"*70)

preprocessor1 = TextPreprocessor(remove_punctuation=True, lowercase=True, remove_number=True, trim_whitespace=True)
preprocessor2 = TextPreprocessor(remove_punctuation=True, lowercase=True, remove_number=False, trim_whitespace=False)

preprocessor1.clean_text(test_messages)

for test_message in test_messages:
    cleaned_msg1 = preprocessor1.clean_text(test_message)
    print(f"\n Original Message ; {test_message} ")
    print(f"\nCleaned Message 1: {cleaned_msg1}")   

print("\n" + "=" * 70)
print("Configuration 2: Remove numbers False and trimming False")

for test_message in test_messages:
    cleaned_msg2 = preprocessor2.clean_text(test_message)
    print(f"\n Original Message ; {test_message} ")
    print(f"\nCleaned Message 2: {cleaned_msg2}")   

preprocessor = TextPreprocessor(remove_number=False)

df_cleaned = preprocessor.clean_dataframe(data, ['Message'])


print("\n📊 Before and After Examples:")
print("-" * 70)
for i in range(3):
    print(f"\n{i+1}. Category: {df_cleaned.iloc[i]['Category']}")
    print(f"   Original:  {df_cleaned.iloc[i]['Message'][:80]}...")
    print(f"   Cleaned:   {df_cleaned.iloc[i]['Message_cleaned'][:80]}...")

# Save cleaned data
output_path = 'data/processed/emails_cleaned.csv'
df_cleaned.to_csv(output_path, index=False)
print(f"\n✅ Cleaned data saved to: {output_path}")