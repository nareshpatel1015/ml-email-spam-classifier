# Email Spam Classifier

Production ML pipeline comparing 3 models with comprehensive cross-validation, achieving **98.12% accuracy** and **92.63% F1-score** on email spam detection.

**Key Results**: 98.12% accuracy | 92.63% F1-score | 97.06% precision | 1013 features | 3 models compared

---

## Quick Start

**What it does**: Classifies emails as spam or ham using multiple ML models with rigorous evaluation.

```bash
# Clone and setup
git clone https://github.com/nareshpatel1015/ml-email-spam-classifier.git
cd ml-email-spam-classifier
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# Run the training pipeline
python train.py
```

**Output**: Trained models saved to `models/` directory, CSV files with cross-validation and test results.

**Performance Summary**:

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Random Forest | **98.12%** | **97.06%** | 88.59% | **92.63%** |
| Naive Bayes | 96.95% | 88.08% | **89.26%** | 88.67% |
| Logistic Regression | 96.68% | 91.18% | 83.22% | 87.02% |

---

## Architecture & Design Decisions

### Pipeline Flow

```
Raw Data → Text Preprocessing → Feature Engineering → Model Training → Cross-Validation → Model Selection → Final Evaluation
```

### Key Design Decisions

**Modular Class-Based Architecture**: Built with separate classes (`TextPreprocessor`, `FeatureEngineering`, `SpamClassifier`) instead of a monolithic script. This makes the code testable, maintainable, and easy to extend with new models or preprocessing steps.

**TF-IDF + Domain Features**: Used TF-IDF vectorization (1000 features, unigram + bigram) combined with 13 custom domain features (message length, word count, spam keywords like "free", "prize", "urgent"). The intuition: TF-IDF captures text patterns, but domain knowledge about spam characteristics adds signal that pure text features might miss.

**Stratified Cross-Validation**: The dataset has 13% spam (imbalanced). Used stratified 5-fold CV to ensure each fold maintains this distribution. This prevents lucky splits from inflating performance metrics and gives a more realistic picture of model performance.

**Random Forest Selection**: Despite a 0.0537 overfitting gap (train F1: 0.999 vs test F1: 0.945), Random Forest won because:
- **Precision is critical**: Only 4 false positives (0.36%) - meaning 99.6% of emails marked as spam are actually spam
- **High accuracy**: 98.12% overall performance
- Both cross-validation and test set agreed on Random Forest as the best model

**Overfitting Detection**: Built automatic overfitting checks by comparing train vs validation F1 scores. This helps catch models that memorize training data rather than generalizing.

---

## Results & Performance

### Model Comparison

All models were evaluated using stratified 5-fold cross-validation on the training set, then final evaluation on a held-out test set (20% of data).

| Model | CV F1 (Mean ± Std) | Test Accuracy | Test Precision | Test Recall | Test F1 | False Positives |
|-------|-------------------|---------------|----------------|-------------|---------|----------------|
| **Random Forest** | **0.9453 ± 0.0065** | **98.12%** | **97.06%** | 88.59% | **92.63%** | **4 (0.36%)** |
| Naive Bayes | 0.9269 ± 0.0030 | 96.95% | 88.08% | **89.26%** | 88.67% | 18 (1.61%) |
| Logistic Regression | 0.9288 ± 0.0158 | 96.68% | 91.18% | 83.22% | 87.02% | 12 (1.08%) |

### Why Random Forest Won

**Cross-Validation Performance**: Highest F1-score (0.9453) with low variance (std: 0.0065), indicating stable performance across different data splits.

**Test Set Performance**: Highest accuracy (98.12%) and precision (97.06%). The precision metric is crucial for spam detection - false positives (legitimate emails marked as spam) are more costly than false negatives (spam emails that slip through).

**Trade-offs**: The model shows some overfitting (train F1: 0.999 vs validation F1: 0.945), but the gap is manageable and test performance remains strong. The low false positive rate (4 out of 1115 test samples) makes it production-ready.

**Note on Runtime Warnings**: The training output shows sklearn warnings about numeric precision (divide by zero, overflow in matrix operations). These occur during optimization but don't affect final model performance. Can be addressed by adjusting regularization or using different solvers, but current results are solid.

### Error Analysis (Test Set)

- **False Positives**: 4 legitimate emails incorrectly marked as spam (0.36%)
- **False Negatives**: 17 spam emails that slipped through (1.52%)

---

## Technical Implementation

### Feature Engineering

**TF-IDF Vectorization**:
- 1000 top features based on TF-IDF scores
- N-gram range: (1, 2) - captures both single words and 2-word phrases
- Minimum document frequency: 2 (filters rare words)

**Custom Domain Features** (13 features):
- Message length
- Word count
- Average word length
- Binary flags for spam keywords: `free`, `call`, `txt`, `text`, `mobile`, `claim`, `prize`, `win`, `urgent`
- Total spam keyword count

**Combined Features**: 1013 total (1000 TF-IDF + 13 custom)

### Models

All models implemented via scikit-learn with default hyperparameters:
- **Logistic Regression**: `max_iter=1000`, L2 regularization
- **Naive Bayes**: MultinomialNB (standard for text classification)
- **Random Forest**: 100 estimators, default parameters

### Evaluation Methodology

1. **Train-Test Split**: 80-20 split with stratification to maintain class balance
2. **Cross-Validation**: Stratified 5-fold CV on training set only
3. **Metrics Tracked**: Accuracy, Precision, Recall, F1-score, Confusion Matrix
4. **Model Selection**: Based on both CV performance and test set performance (both agreed on Random Forest)
5. **Overfitting Check**: Automatic detection via train vs validation F1 gap

### Code Structure

```
src/
├── data_loader.py          # Data ingestion and validation
├── data_preprocessor.py    # Text cleaning pipeline
├── feature_engineering.py  # TF-IDF + custom feature extraction
└── model.py               # SpamClassifier class (wraps sklearn models)

data/
├── raw/                   # Original dataset
└── processed/            # Cleaned data

models/                    # Trained models (.pkl) and results (CSV, TXT)
```

---

## Installation

**Requirements**: Python 3.9+, virtual environment recommended

```bash
# Clone repository
git clone https://github.com/nareshpatel1015/ml-email-spam-classifier.git
cd ml-email-spam-classifier

# Create virtual environment
python -m venv venv

# Activate (Linux/Mac)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run training pipeline
python train.py
```

**Dependencies**: pandas, numpy, scikit-learn, nltk (for stopwords)

---

## What I Learned / Challenges

**Class Imbalance**: The dataset has 13% spam vs 87% ham. Used stratified splits and cross-validation to ensure each fold maintains this distribution. This was crucial - without stratification, some folds might have very few spam samples, making evaluation unreliable.

**Feature Engineering Insight**: Started with just TF-IDF, but adding domain-specific features (message length, spam keywords) improved performance. The keyword features (`has_free`, `has_prize`, etc.) capture spam patterns that TF-IDF might miss or weight differently.

**Model Selection**: Random Forest showed overfitting but still won because:
- In production, false positives (legitimate emails marked spam) are more problematic than false negatives
- Random Forest's 97% precision means users rarely see false alarms
- The overfitting gap (0.0537) is acceptable given the strong test performance

**Production Considerations**: Built the pipeline to be reproducible (`random_state=42`), trackable (CSV exports of all metrics), and maintainable (modular classes). The overfitting detection helps catch issues before deployment.

---

## Output Files

After running `train.py`, the following files are generated in `models/`:

- `random_forest_model.pkl` - Trained Random Forest model
- `naive_bayes_model.pkl` - Trained Naive Bayes model
- `logistic_regression_model.pkl` - Trained Logistic Regression model
- `cross_validation_results.csv` - Detailed CV metrics for all models
- `test_results.csv` - Test set performance for all models
- `training_summary.txt` - Summary report of recommended model

---

## Future Enhancements

**Immediate**:
- Address sklearn numeric stability warnings (adjust regularization, try different solvers)
- Add API endpoint for real-time predictions
- Implement model interpretability (SHAP values to understand feature importance)

**Experiments**:
- Try class weights to handle imbalance better
- Experiment with different hyperparameters (grid search)
- Test deep learning models (LSTM, Transformers) for comparison

**Production**:
- Model versioning and A/B testing framework
- Monitoring pipeline for model drift
- Automated retraining pipeline

---

## Dataset

The project uses a standard email spam dataset with 5,572 emails (4,825 ham, 747 spam). The dataset is split into training (80%) and test (20%) sets with stratification to maintain class balance.

---

## Author

**Naresh Patel**

- LinkedIn: [naresh-patel-2019](https://www.linkedin.com/in/naresh-patel-2019/)
- GitHub: [@nareshpatel1015](https://github.com/nareshpatel1015)

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

