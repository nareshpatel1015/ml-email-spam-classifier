import sys
import os

project_root  = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,project_root)

from src.data_loader import load_email_data, get_data_info


filePath = "/Users/naresh/Documents/Naresh/Projects/ML/Projects/ml-email-spam-filter/data/raw/email.csv"
df = load_email_data(filePath)

print("Data loaded successfully")


info = get_data_info(df)
print("=" * 50)
print("DATASET INFORMATION")
print("=" * 50)

print(f"Total emails : {info['total_emails']} ")
print(f"Number of columns {info['number_of_columns']}")
print(f"Column Names : {info['column_names']}")
print(f"Missing values : {info['missing_values']}")
print(f"spam count {info['spam_count']}")
print(f"ham count {info['ham_count']}")
print(f"spam percentage {info['spam_percentage']}")
print(f"Average message length {info['avg_message_length']}")
print(f"Max message length {info['max_message_length']}")
print(f"Min message length {info['min_message_length']}")
print(f"Average word count {info['avg_word_count']}")
print(f"Duplicate count {info['duplicate_count']}")
print(f"Unique messages {info['unique_messages']}")

