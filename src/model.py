import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.preprocessing import StandardScaler
import pickle

class SpamClassifier:
    """
    A Class for training and evaluating spam classification model
    """

    def __init__(self, model_type='logistic_regression', random_state=42):
        """
        model_type : Type of Models that can be trainned 'logistic_regression', 'naive_bayes', 'random_forest'
        random_state : 42, Random seed for reproducability
        """

        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.is_trained = False

        if model_type == 'logistic_regression':
            self.model = LogisticRegression(random_state=random_state, max_iter=1000)
            self.scaler = StandardScaler(with_mean=False)  
        elif model_type == 'naive_bayes':
            self.model = MultinomialNB()
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=100, random_state=random_state)
        else:
            raise ValueError(f"Unknow model type {model_type}")
        
        print(f"SpamClassifier initialize with model {model_type}")

    def train(self, X_train, y_train):
        """
        Train the model
        
        Parameters

        X_train : array like training features
        y_train : array like Training labels

        """

        print(f"\n Training of model : {self.model_type}")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Features: {X_train.shape[1]}")

        #Train
        self.model.fit(X_train, y_train)
        self.is_trained = True

        print(f"Training Complete!")
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model and return metrics

        Parameters
        X_test  : array-like Test features
        y_test  : array-like Test labels
        
        Return
            dictionary of evaluation metrics
        """

        if not self.is_trained:
            raise ValueError("Model is not trained yet!")
        
        print(f"Evaluating the model {self.model_type}")

        #Predict
        y_pred = self.model.predict(X_test)

        #Calcluating Metrics pos_label: labelling to positive class
        metrics = {
            'accuracy' : accuracy_score(y_test, y_pred),
            'precision' : precision_score(y_test, y_pred, pos_label='spam'),
            'recall' : recall_score(y_test, y_pred, pos_label='spam'),
            'f1_score' : f1_score(y_test, y_pred, pos_label='spam')
        }

        #Confusion Matrix
        cm = confusion_matrix(y_test, y_pred, labels=['ham', 'spam'])
        metrics['confusion_matrix'] = cm

        #Classification Report
        metrics['classification_report'] = classification_report(y_test, y_pred)

        return metrics
    
    def predict(self , X):
        """
            Make predictions

            Parameters
            X : array-like Features to predict
        """
        if not self.is_trained:
            raise ValueError("Model is not trained yet!")
        
        return self.model.predict(X)
    
    def save_model(self, file_path):
        """
        Save the trained model

        Parameters
        file_path : str Path to save the model
        """

        if not self.is_trained:
            raise ValueError("Model is not trained yet!")

        with open(file_path, 'wb') as f : 
            pickle.dump(self.model, f)
        
        print(f"Model saved to {file_path}")
    
    @staticmethod
    def load_model(file_path):
        """
        Load the saved model from disk
        Parameters
        file_path : str path to the saved model

        Return
            Loaded model
        """
        if not self.is_trained:
            raise ValueError("Model is not trained yet!")

        with open (file_path, 'rb') as f:
            model = pickle.load(f)
        
        print(f"Model loaded successfully from {file_path}")

        return model




