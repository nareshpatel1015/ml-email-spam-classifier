import sys
import os

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,project_root)

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split,  StratifiedKFold, cross_val_score, cross_validate
import time

from src.data_loader import load_email_data, get_data_info
from src.data_preprocessor import TextPreprocessor
from src.feature_engineering import FeatureEngineering
from src.model import SpamClassifier


print("-" * 80)
print("EMAIL SPAM CLASSIFIER - TRAINING PIPELINE WITH CROSS-VALIDATION")
print("-" * 80)


# ==========================================================================================
# STEP 1: LOAD DATA
# ==========================================================================================

print("\n" + "-" * 80)
print("STEP 1: LOADING DATA")
print("-" * 80)

filePath = 'data/raw/email.csv'
df = load_email_data(filePath)

print(f"Loaded {len(df)} emails")
print(f"Spam: {(df['Category'] == 'spam').sum()}")
print(f"Ham: {(df['Category'] == 'ham').sum()}")

# ==========================================================================================
# STEP 2: PREPROCESS TEXT
# ==========================================================================================

print("\n" + "-" * 80)
print("STEP 2: PREPROCESSING DATA")
print("-" * 80)

preprocessor = TextPreprocessor(remove_punctuation=True, lowercase=True, remove_number=False, remove_stop_words=True)

df['Message_cleaned'] = df['Message'].apply(preprocessor.clean_text)
print("Text Preprocessing Complete")

# ==========================================================================================
# STEP 3: FEATURE ENGINEERING
# ==========================================================================================

print("\n" + "-" * 80)
print("STEP 3: FEATURE ENGINEERING")
print("-" * 80)

feature_extractor = FeatureEngineering(
    max_features=1000,
    ngram_range = (1,2), # Unigram Bigram
    min_df = 2
)

tfidf_matrix = feature_extractor.fit_transform(df['Message_cleaned'])

#Combine with additional features

combined_features = feature_extractor.create_combined_features(df=df, text_column='Message_cleaned', tfidf_matrix=tfidf_matrix)

print(f"\n Feature Engineering Complete")
print(f"\n Total Features: {combined_features.shape[1]}")

# ==========================================================================================
# STEP 4: TRAIN-TEST-SPLIT
# ==========================================================================================

print("\n" + "-" * 80)
print("STEP 4: TRAIN-TEST-SPLIT")
print("-" * 80)

#Prepare features and labels
X = combined_features.values
y = df['Category'].values


# Add these lines before train_test_split
print("\n🔍 DEBUG: Checking y values...")
print(f"y shape: {y.shape}")
print(f"y type: {type(y)}")
print(f"Unique values in y: {np.unique(y, return_counts=True)}")
print(f"First 10 values: {y[:10]}")
print(f"Last 10 values: {y[-10:]}")

#Split: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state = 42,
    stratify=y # Maintain class disctributin in both sets
)

print(f"\n Data split Complete")
print(f"Training Samples: {len(X_train)} {len(X_train)/len(X)*100:.1f}%")
print(f"Test Samples: {len(X_test)} {len(X_test)/len(X)*100:.1f}%")

print("\n  Training distribution:")
print(f"Spam {(y_train == 'spam').sum()} ({(y_train == 'spam').sum() / len(y_train):.1f}%)")
print(f"Ham {(y_train == 'ham').sum()} ({(y_train == 'ham').sum() / len(y_train):.1f}%)")


print(f" Testing Distribution:")
print(f"   Spam: {(y_test == 'spam').sum()} ({(y_test == 'spam').sum()/ len(y_test == 'spam'):.1f}%)")
print(f"   Ham: {(y_test == 'ham').sum()} ({(y_test == 'ham').sum()/ len(y_test == 'ham'):.1f}%)")


# ==========================================================================================
# STEP 5: CROSS-VALIDATION-SETUP
# ==========================================================================================

print("\n" + "-" * 80)
print("STEP 4: CROSS-VALIDATION-SETUP")
print("-" * 80)

#Stratified K-fold to maintain class balance in each fold
cv_folds = 5

skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

print(f"Using Stratified {cv_folds} Cross-Validation")
print(f" Each fold maintains ~13% spam Ratio")
print(f" Total CV iterations per model : {cv_folds}")


# ==========================================================================================
# STEP 6: TRAIN-MODEL WITH CROSS VALIDATIONS
# ==========================================================================================

print("\n" + "-" * 80)
print("STEP 6: TRAINNING MODELS WITH CROSS-VALIDATION")
print("-" * 80)

#Define Models

model_configs = {
    'Logistic Regression' : 'logistic_regression',
    'Naive Bayes' : 'naive_bayes',
    'Random Forest' : 'random_forest'
}

#Store results
cv_results = {}
final_results = {}
trainned_models = {}

#Scoring metrics for cross-validation

scoring = {
    'accuracy' : 'accuracy',
    'precision' : 'precision_macro',
    'recall' : 'recall_macro',
    'f1' : 'f1_macro'
}

for model_name, model_type in model_configs.items():
    print("\n" + "="*80)
    print(f"MODEL: {model_name}")
    print("="*80)

    #Initialize Model
    classifier = SpamClassifier(model_type = model_type, random_state=42)

    # ========================================================================
    # PHASE 1: CROSS-VALIDATION ON TRAINING SET
    # ========================================================================
    print(f"\n Phase 1: Cross-Validation on Training Set")
    print(f"{'-'*80}")

    start_time = time.time()
    
    cv_scores = cross_validate(
        classifier.model,
        X_train, y_train,
        scoring = scoring,
        cv=skf,
        return_train_score = True,
        n_jobs= -1
    )
    
    cv_time = time.time() - start_time

    #Store CV Results
    cv_results[model_name] = {
        'test_accuracy' : cv_scores['test_accuracy'],
        'test_precision' : cv_scores['test_precision'],
        'test_recall' : cv_scores['test_recall'],
        'test_f1' : cv_scores['test_f1'],
        'train_accuracy' : cv_scores['train_accuracy'],
        'train_f1' : cv_scores['train_f1'],
        'time' : cv_time
    }

    #Print CV Results
    print(f"\n   Cross-Validation Results ({cv_folds} folds):")
    print(f"   {'Metric':<15} {'Mean':<10} {'Std Dev':<10} {'Min':<10} {'Max':<10}")
    print(f"   {'-'*55}")

    for metric in ['accuracy', 'precision', 'recall', 'f1']:
        scores = cv_scores[f"test_{metric}"]
        print(f" {metric.capitalize():<15}  {scores.mean():.4f}  ±{scores.std():.4f}  {scores.min():.4f}   {scores.max():.4f}")

    print(f"\n Time taken: {cv_time:.2f} seconds")

    #Check for overfitting
    train_f1_mean = cv_scores['train_f1'].mean()
    test_f1_mean = cv_scores['test_f1'].mean()
    f1_gap = train_f1_mean - test_f1_mean

    print(f"\n Overfitting check:")
    print(f"Train F1 {train_f1_mean:.4f}")
    print(f"Test F1 {test_f1_mean:.4f}")
    print(f"F1 Gap : {f1_gap:.4f}")

    if f1_gap > 0.05:
        print(f"   Warning: Possible overfitting detected (gap > 0.05)")
    elif f1_gap < -0.02:
        print(f"   Warning: Unusual - validation better than training!")
    else:
        print(f"   Good fit - low overfitting")
    
    #Stability
    test_f1_std = cv_scores['test_f1'].std()

    if test_f1_std > 0.05:
        print(f"   Warning: High variance (std={test_f1_std:.4f}) - model unstable")
    else:
        print(f"   Stable model (low variance)")

    
    # ========================================================================
    # PHASE 2: TRAIN ON FULL TRAINNING SET
    # ========================================================================
    print(f"\n Phase 2: Trainning on full trainning set")
    print(f"{'-'*80}")

    classifier.train(X_train, y_train)
    trainned_models[model_name] = classifier

    # ========================================================================
    # PHASE 3: EVALUATION ON TEST SET
    # ========================================================================
    print(f"\n Phase 3: Final Evaluation on test set")
    print(f"{'-'*80}")

    metrics = classifier.evaluate(X_test, y_test)
    final_results[model_name] = metrics

    # Print test results
    print(f"\n   Final Test Set Results:")
    print(f"   Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"   Precision: {metrics['precision']:.4f}")
    print(f"   Recall:    {metrics['recall']:.4f}")
    print(f"   F1-Score:  {metrics['f1_score']:.4f}")
    
    print(f"\n   Confusion Matrix:")
    print(f"                Predicted")
    print(f"                Ham    Spam")
    print(f"   Actual Ham   {metrics['confusion_matrix'][0][0]:4}   {metrics['confusion_matrix'][0][1]:4}   (FP: False Positives)")
    print(f"   Actual Spam  {metrics['confusion_matrix'][1][0]:4}   {metrics['confusion_matrix'][1][1]:4}   (FN: False Negatives)")

    #Calculate Error Types
    tn, fp, fn, tp = metrics['confusion_matrix'].ravel()

    print(f"\n  Error Analysis")
    print(f"    False Positive (Ham marked as Spam): {fp} ({fp/len(y_test)*100:.2f}%)")
    print(f"    False Negative (Spam missed) {fn} ({fn/len(y_test)*100:.2f}%)")

    #Save Model
    model_path = f"models/{model_name.lower().replace(' ', '_')}_model.pkl"
    classifier.save_model(file_path=model_path)


# ==========================================================================================
# STEP 7: CROSS-VALIDATION COMPARISION
# ==========================================================================================    

print("\n" + "-" * 80)
print("STEP 7: CROSS-VALIDATION COMPARISION")
print("-" * 80)


cv_comparision = pd.DataFrame({
    'Model' : list(cv_results.keys()),
    'CV_F1_Mean' : [cv_results[m]['test_f1'].mean() for m in cv_results.keys()],
    'CV_F1_Std' : [cv_results[m]['test_f1'].std() for m in cv_results.keys()],
    'CV_Accuracy_Mean' : [cv_results[m]['test_accuracy'].mean() for m in cv_results.keys()],
    'Train_F1_mean' : [cv_results[m]['train_f1'].mean() for m in cv_results.keys()],
    'Overfitting_Gap': [cv_results[m]['train_f1'].mean() - cv_results[m]['test_f1'].mean() for m in cv_results.keys()],
    'CV_Time_Sec' : [cv_results[m]['time'] for m in cv_results.keys()]
})

cv_comparision = cv_comparision.sort_values('CV_F1_Mean', ascending=False)

print(f"\n Cross-Validation Performance :")
print(cv_comparision.to_string(index=False))

print("\n Interpretation:")
print("   - CV_F1_Mean: Average F1 across all folds (higher = better)")
print("   - CV_F1_Std: Variance across folds (lower = more stable)")
print("   - Overfitting_Gap: Train F1 - Val F1 (lower = less overfitting)")

#Identify best model based on CV
best_cv_model = cv_comparision.iloc[0]['Model']
best_cv_f1 = cv_comparision.iloc[0]['CV_F1_Mean']
best_cv_std = cv_comparision.iloc[0]['CV_F1_Std']

print(f"Best Model Cross-Validation {best_cv_model}")
print(f"CV F1 Scores {best_cv_f1:.4f} ±{best_cv_std:.4f}")


# ==========================================================================================
# STEP 8: FINAL TEST SET COMAPARISION
# ==========================================================================================    

print("\n" + "-" * 80)
print("STEP 8: FINAL TEST SET COMPARISION")
print("-" * 80)

test_comparision = pd.DataFrame({
    'Model' : list(final_results.keys()),
    'Test_Accuracy' : [final_results[m]['accuracy'] for m in final_results.keys()],
    'Test_Precision' : [final_results[m]['precision'] for m in final_results.keys()],
    'Test_Recall' : [final_results[m]['recall'] for m in final_results.keys()],
    'Test_F1_Score' : [final_results[m]['f1_score'] for m in final_results.keys()],
    'False Positive' : [final_results[m]['confusion_matrix'][0][1] for m in final_results.keys()],
    'False Negative' : [final_results[m]['confusion_matrix'][1][0] for m in final_results.keys()]
})

test_comparision = test_comparision.sort_values('Test_F1_Score', ascending=False)

print(f"\n Final Test Test Performance")
print(test_comparision.to_string(index=False))

#Identify the best model based on test
best_test_model = test_comparision.iloc[0]['Model']
best_test_f1_score = test_comparision.iloc[0]['Test_F1_Score']

print(f"\nBest Model(test-set) {best_test_model}")
print(f"    Test F1 Scores : {best_test_f1_score:.4f}")


# ==========================================================================================
# STEP 9: FINAL RECOMMENDATION
# ==========================================================================================  
print("\n" + "-" * 80)
print("STEP 9: FINAL RECOMMENDATION")
print("-" * 80)

print(f"\n Model Selection Analysis ")
print(f"\n Cross-Validation Winner : {best_cv_model} (F1: {best_cv_f1:.4f} ±{best_cv_std:.4f})")
print(f"\n Test Set Winner {best_test_model} (F1: {best_test_f1_score:.4f})")

if best_cv_model == best_test_model:
    print(f"\n      AGREEMENT: Both CV and test set agree on {best_cv_model}")
    print(f"   This is the most reliable choice!")
    recommended_model = best_cv_model
else:
    print(f"\n      DISAGREEMENT: CV and test set chose different models")
    print(f"   Recommendation: Choose {best_cv_model} (CV is more reliable)")
    print(f"   Reason: CV uses 5 different validation sets, reducing lucky splits")
    recommended_model = best_cv_model

#Detailed analysis of recommended model
print("\n" + "-" * 80)
print(f"RECOMMENDED MODEL: {recommended_model}")
print("-" * 80)

print("\nDetailed Performance:")
print(final_results[recommended_model]['classification_report'])

print("\nDetailed Performance:")
print(final_results[recommended_model]['classification_report'])

print("\nWhy this model?")
cv_model_data = cv_comparision[cv_comparision['Model'] == recommended_model].iloc[0]
test_model_data = test_comparision[test_comparision['Model'] == recommended_model].iloc[0]

print(f"   1. Cross-Validation F1: {cv_model_data['CV_F1_Mean']:.4f} ± {cv_model_data['CV_F1_Std']:.4f}")
print(f"      - {'Low variance (stable)' if cv_model_data['CV_F1_Std'] < 0.05 else 'High variance (less stable)'}")
print(f"   2. Overfitting Gap: {cv_model_data['Overfitting_Gap']:.4f}")
print(f"      - {'Minimal overfitting' if cv_model_data['Overfitting_Gap'] < 0.05 else 'Some overfitting detected'}")
print(f"   3. Test F1-Score: {test_model_data['Test_F1_Score']:.4f}")
print(f"   4. Error Analysis:")
print(f"      - False Positives: {int(test_model_data['False Positive'])} (ham emails marked as spam)")
print(f"      - False Negatives: {int(test_model_data['False Negative'])} (spam emails missed)")


# ==========================================================================================
# STEP 10: SAVE SUMMARY
# ==========================================================================================

print("\n" + "-" * 80)
print("STEP 10: SAVE RESULTS")
print("-" * 80)

# Save CV results
cv_comparision.to_csv('models/cross_validation_results.csv', index=False)
print("Cross-validation results saved to: models/cross_validation_results.csv")

# Save test results
test_comparision.to_csv('models/test_results.csv', index=False)
print("Test results saved to: models/test_results.csv")

# Save detailed results
with open('models/training_summary.txt', 'w') as f:
    f.write("EMAIL SPAM CLASSIFIER - TRAINING SUMMARY\n")
    f.write("="*80 + "\n\n")
    f.write(f"Recommended Model: {recommended_model}\n")
    f.write(f"Cross-Validation F1: {cv_model_data['CV_F1_Mean']:.4f} ± {cv_model_data['CV_F1_Std']:.4f}\n")
    f.write(f"Test F1-Score: {test_model_data['Test_F1_Score']:.4f}\n")
    f.write(f"Test Accuracy: {test_model_data['Test_Accuracy']:.4f}\n")
    f.write(f"\n" + final_results[recommended_model]['classification_report'])

print("Training summary saved to: models/training_summary.txt")

print("\n" + "=" * 80)
print("TRAINING COMPLETE! ")
print("=" * 80)
print(f"\nAll models trained and evaluated with cross-validation")
print(f"Recommended model: {recommended_model}")
print(f"Models saved to 'models/' directory")
print(f" Results saved for analysis")
print(f"\n Key Takeaway:")
print(f"   Your spam classifier achieved {test_model_data['Test_F1_Score']:.2%} F1-Score!")
print(f"   It correctly identifies spam with {test_model_data['Test_Precision']:.2%} precision")
print(f"   and catches {test_model_data['Test_Recall']:.2%} of all spam emails.")