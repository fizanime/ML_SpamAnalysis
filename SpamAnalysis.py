'''Level: Advanced You've been hired by a leading cybersecurity company to create an 
intelligent system that can filter out spam emails. Train a machine-learning model to 
separate important emails from spam using data and algorithms. 
You will need to master text preprocessing and feature extraction techniques.
'''

import pandas as pd
import numpy as np
import os
import email
from email import policy
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib


hard_ham_path = r"F:\Python_L\archive\hard_ham" #raw string to handle backslashes or \\ or /
spam_path = r"F:\Python_L\archive\spam_2"
easy_ham_path = r"F:\Python_L\archive\easy_ham"

def load_emails_from_folder(folder_path, label):  #label 1 for spam, 0 for ham
    """Recursively loads all emails from a folder and assigns a label."""
    emails = []
    for root, _, files in os.walk(folder_path):  #Go through the folder (and any subfolders) to get all files inside.
        #root: the current folder we’re looking at.  _: subfolders (we ignore them with _).
        #files: list of file names in this folder.

        for filename in files:
            file_path = os.path.join(root, filename) #Build the full file path, e.g. F:\Python_L\archive\spam_2\0001.txt.
            try:
                with open(file_path, 'rb') as f:  #Open the file in binary mode (rb = read binary). Emails may have special characters, so binary mode is safer.
                    msg = email.message_from_binary_file(f, policy=policy.default) #Parse the file into a structured email object so we can read its text parts, subject, etc.
                    content = ""  #Initialize an empty string to hold the email content.
                    if msg.is_multipart():  #Check if the email has multiple parts (like text and attachments).
                        for part in msg.walk(): #Loop through each part of the email.
                            if part.get_content_type() == 'text/plain':
                                content += part.get_content()  #If the part is plain text, add its content to our string.
                    else:
                        content = msg.get_content()
                    if content.strip():  # Only add if not empty
                        emails.append((content, label))
            except Exception as e:
                print(f"⚠️ Skipping {file_path}: {e}")  #If there’s an error reading the file, print a warning and skip it.
    return emails

# Load data
spam_emails = load_emails_from_folder(spam_path, 1)   # 1 for spam
easy_ham_emails = load_emails_from_folder(easy_ham_path, 0) # 0 for ham
hard_ham_emails = load_emails_from_folder(hard_ham_path, 0)

#combine
all_emails = spam_emails + easy_ham_emails + hard_ham_emails

#create dataset
df = pd.DataFrame(all_emails, columns=['text', 'label'])

print("Spam emails loaded:", len(spam_emails))
print("Easy ham emails loaded:", len(easy_ham_emails))
print("Hard ham emails loaded:", len(hard_ham_emails))
print("Total:", len(df))

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)

# Convert text to numerical feature vectors
vectorizer = TfidfVectorizer(stop_words ='english', lowercase=True)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Make predictions
y_pred = model.predict(X_test_vec)
# Evaluate model
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy}')

# Classification report
print(classification_report(y_test, y_pred))
# Save model and vectorizer
joblib.dump(model, 'spam_classifier.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')

'''A confusion matrix shows counts of:

True Positives (Spam correctly flagged)

True Negatives (Ham correctly kept)

False Positives (Ham wrongly flagged)

False Negatives (Spam missed)'''

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])  # [Ham, Spam]
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Ham", "Spam"])
disp.plot(cmap=plt.cm.Blues)
plt.title("Spam Detection Confusion Matrix")
plt.show()