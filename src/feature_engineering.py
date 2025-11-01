import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

class FeatureEngineering:

    """
    A class for extracting features from text data for ML models.
    """
    
    def __init__(self, max_features=1000, ngram_range=(1,2), min_df=2):
        """
        
        Initialize the FeatureEngineering class.
        
        Parameters
        ----------
        max_features : int, default=1000
            Maximum number of features (words) to keep
        ngram_range : tuple, default=(1, 2)
            Range of n-grams to extract
            (1, 1) = only single words
            (1, 2) = single words + 2-word combinations
        min_df : int, default=2
            Minimum document frequency - ignore words appearing in fewer documents

        """

        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self. is_fitted = False #flag to prevent accidental calling of fit_transform

        self.tfidf_vectorizer = TfidfVectorizer(max_features=self.max_features, ngram_range=self.ngram_range, min_df=self.min_df)

    def fit_transform(self, texts):
        """

        Fit the TF-IDF vectorizer and transform texts to features.
        
        Use this on TRAINING data.

        Parameters
        ----------
        texts : array-like of strings
            Text documents to fit and transform
            
        Returns
        -------
        scipy.sparse.csr_matrix
            TF-IDF feature matrix

        """

        print(f"Fitting TF-IDF vectorizer on {len(texts)} documents...")

        tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
        self.is_fitted = True

        return tfidf_matrix

    def transform(self, texts):

        if not self.is_fitted:
            raise ValueError("Vectorizer not fitted yet! Call fit_transform first.")

        print(f"🔄 Transforming {len(texts)} documents...")
        tfidf_matrix = self.tfidf_vectorizer.transform(texts)
        print(f"Transformation Complete! shape {tfidf_matrix.shape}")
        
        return tfidf_matrix;

    def get_features_name(self):

        if not self.is_fitted:
            raise ValueError("Vectorizer not fitted yet! Call fit_transform first.")

        return self.tfidf_vectorizer.get_feature_names_out()
    
    def get_top_features(self, tfidf_matrx, top_n=20):
        """
        Get the top N features with highest average TF-IDF scores.
        
        Parameters
        ----------
        tfidf_matrix : scipy.sparse.csr_matrix
            TF-IDF feature matrix
        top_n : int, default=20
            Number of top features to return
            
        Returns
        -------
        list of tuples
            List of (feature_name, average_score) sorted by score
        """

        avg_scores = tfidf_matrx.mean(axis=0).A1
        feature_names = self.get_features_name()

        feature_scores = list(zip(feature_names, avg_scores))
        feature_scores.sort(key=lambda x:x[1], reverse = True)

        return feature_scores[:top_n]


    def create_combined_features(self, df, text_column, tfidf_matrix):
        """
        Combine TF-IDF features with additional custom features.
        """
        
        print("\n Creating additional features...")
        
        # Create additional features
        additional_features = pd.DataFrame()

         # Use safe text series (handle missing)
        text_series = df[text_column].fillna('')

        
        # Length-based features
        additional_features['message_length'] = text_series.str.len()
        additional_features['word_count'] = text_series.str.split().str.len().fillna(0)

        # Avoid division by zero for avg_word_length
        additional_features['avg_word_length'] = additional_features.apply(lambda row: row['message_length'] / row['word_count'] if row['word_count'] > 0 else 0, axis=1)
        
        # Keyword-based features (from your correlation analysis!)
        spam_keywords = ['free', 'call', 'txt', 'text', 'mobile', 'claim', 'prize', 'win', 'urgent']
        
        for keyword in spam_keywords:
            additional_features[f'has_{keyword}'] = text_series.str.contains(keyword, na=False).astype(int)
        
        # Count total spam keywords
        additional_features['spam_keyword_count'] = additional_features[[f'has_{kw}' for kw in spam_keywords]].sum(axis=1)
        
        #Clean any remaining NaN/inf in additional features
        additional_features = additional_features.replace([np.inf, -np.inf], 0).fillna(0)
        print(f"Created {len(additional_features.columns)} additional features")
        print(f"   Features: {list(additional_features.columns)}")
        
        # Combine TF-IDF with additional features
        # Convert TF-IDF sparse matrix to DataFrame
        tfidf_df = pd.DataFrame(
            tfidf_matrix.toarray(),
            columns=[f'tfidf_{name}' for name in self.get_features_name()]
        )
        
        # Combine
        combined_features = pd.concat([tfidf_df, additional_features.reset_index(drop=True)], axis=1)
        
        print(f"\nCombined features created!")
        print(f"   TF-IDF features: {tfidf_df.shape[1]}")
        print(f"   Additional features: {additional_features.shape[1]}")
        print(f"   Total features: {combined_features.shape[1]}")
        
        return combined_features
