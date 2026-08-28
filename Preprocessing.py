import pandas as pd
import re
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize

nltk.download("punkt")

# Read text file
with open("Dataset/rawtext.txt", "r", encoding="utf-8") as file:
    text = file.read()

print("Original Text:\n")
print(text)

# Convert to lowercase
text = text.lower()

# Remove numbers
text = re.sub(r"\d+", "", text)

# Remove punctuation
text = re.sub(r"[^\w\s]", "", text)

# Remove extra spaces
text = re.sub(r"\s+", " ", text).strip()

print("\nCleaned Text:\n")
print(text)

# Sentence tokenization
sentences = sent_tokenize(text)

print("\nSentence Tokens:")
for sentence in sentences:
    print(sentence)

# Word tokenization
words = word_tokenize(text)

print("\nWord Tokens:")
print(words)

# Save cleaned text
pd.DataFrame({"Clean_Text": [text]}).to_csv(
    "Dataset/clean_text.csv",
    index=False
)

# Save tokens
pd.DataFrame({"Token": words}).to_csv(
    "Dataset/tokens.csv",
    index=False
)

print("\nFiles saved successfully.")