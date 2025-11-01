import sys
import os

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,project_root)

from src.data_preprocessor import TextPreprocessor

# Test message
test_msg = "FREE!!! You've WON a $1000 prize! Call us NOW at 12345. You're the WINNER!"

print("="*80)
print("COMPARING PREPROCESSING STRATEGY")
print("="*80)


print(f"\nOriginal Message\n {test_msg}\n")


#Basic Strategy
print("Strategy 1 : Basic Cleaning")
basic_preprocessor1 = TextPreprocessor(remove_punctuation=True, remove_number=True, lowercase=True)
basic_cleaned_msg = basic_preprocessor1.clean_text(test_msg)
print(f"Result : {basic_cleaned_msg}\n")

print("-"*80)
print("Strategy 2 : Basic Cleaning and keepign numbers for spam detection")
basic_preprocessor2 = TextPreprocessor(remove_punctuation=True, remove_number=False, lowercase=True)
basic_cleaned_msg = basic_preprocessor2.clean_text(test_msg)
print(f"Result : {basic_cleaned_msg}\n")


print("-"*80)
print("Strategy 3 : Remove Stopwords")
adv_preprocessor1 = TextPreprocessor(remove_punctuation=True, remove_number=False, lowercase=True, remove_stop_words=True)
remove_stop_words_msg = adv_preprocessor1.clean_text(test_msg)
print(f"Result : {remove_stop_words_msg}\n")


print("-"*80)
print("Strategy 4 : Use Stemming")
adv_preprocessor2 = TextPreprocessor(remove_punctuation=True, remove_number=False, lowercase=True, remove_stop_words=True, use_stemming=True)
use_stemming_msg = adv_preprocessor2.clean_text(test_msg)
print(f"Result : {use_stemming_msg}\n")

print("-"*80)
print("Strategy 5 : Use Lemmatization")
adv_preprocessor3 = TextPreprocessor(remove_punctuation=True, remove_number=False, lowercase=True, remove_stop_words=True, use_stemming=False, use_lemmatization=True)
use_lemmatization_msg = adv_preprocessor3.clean_text(test_msg)
print(f"Result : {use_lemmatization_msg}\n")

