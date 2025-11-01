import os
import pandas as pd
def load_email_data(file_path):
    """
    Load email data from a CSV file and return a pandas dataFrame
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exists")
    
    try:
        df = pd.read_csv(file_path)
    except pd.errors.EmptyDataError:
        raise ValueError(f"The {file_path} is empty")
    except Exception as e:
        raise ValueError(f"Error reading the file {file_path} : {str(e)}")
    
    # Only keep valid categories: 'ham' and 'spam'
    valid_categories = ['ham', 'spam']

    df = df[df['Category'].isin(valid_categories)].copy()
    df = df.reset_index(drop=True)  # Reset index
    
    if df.empty:
        raise ValueError(f"The file {file_path} contains no data")
    
    return df

def get_data_info(df):
    """
    Get information about email data

    """
    info = {
        'column_names' : df.columns.tolist(),
        'number_of_columns' : len(df.columns),
        'total_emails' : len(df),
        'missing_values' : df.isnull().sum().to_dict(),
        'spam_count' : (df['Category'] == 'spam').sum(),
        'ham_count' : (df['Category'] == 'ham').sum(),
        'spam_percentage' : (df['Category'] == 'spam').sum()/len(df) * 100,
        'avg_message_length' : df['Message'].str.len().mean(),
        'max_message_length' : df['Message'].str.len().max(),
        'min_message_length' : df['Message'].str.len().min(),
        'avg_word_count' : df['Message'].str.split().str.len().mean(),
        'duplicate_count' : df.duplicated().sum(),
        'unique_messages' : df['Message'].nunique()
    }
    return info;
    
    