import string

import nltk
# nltk.download('stopwords')
# nltk.download('wordnet')
# nltk.download('omw-1.4')

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

class TextPreprocessor:
    
    def __init__(self, remove_punctuation= True, lowercase=True, remove_number=False, trim_whitespace=False, remove_stop_words=False, use_stemming=False, use_lemmatization = False):
        self.remove_punctuation = remove_punctuation
        self.lowercase = lowercase
        self.remove_number = remove_number
        self.trim_whitespace = trim_whitespace
        self.remove_stop_words = remove_stop_words
        self.use_stemming= use_stemming
        self.use_lemmatization = use_lemmatization

        if self.remove_stop_words:
            self.stop_words = set(stopwords.words('english'))
        
        if self.use_stemming:
            self.stemmer = PorterStemmer()
        
        if self.use_lemmatization:
            self.lemmatizer = WordNetLemmatizer()

        if self.use_stemming and self.use_lemmatization:
            raise ValueError("Cannot use both stemming and lemmatization. Choose one")
        
        
    def clean_text(self, text):
        if not isinstance(text, str):
            return text
        
        if self.lowercase:
            text = text.lower()
        
        if self.trim_whitespace:
            text = " ".join(text.split())

        if self.remove_number:
            text = text.translate(str.maketrans('','',string.digits))
        
        if self.remove_punctuation:
            text = text.translate(str.maketrans('','',string.punctuation))
        
        words = text.split()
        if self.remove_stop_words:
            words = [word for word in words if word not in self.stop_words]
        
        if self.use_stemming:
            words = [ self.stemmer.stem(word) for word in words]
        
        if self.use_lemmatization:
            words = [self.lemmatizer.lemmatize(word, pos='v') for word in words]
        
        return " ".join(words)

    
    def clean_dataframe(self, df, column_names):
        for column_name in column_names :
            df[f"{column_name}_cleaned"] = df[column_name].apply(self.clean_text)
        
        return df
    