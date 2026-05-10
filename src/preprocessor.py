import re
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

def clean_text(text: str) -> str:
    if not isinstance(text, str) or len(text.strip()) == 0:
        return ""

    # Step 1 — lowercase
    text = text.lower()

    # Step 2 — remove URLs
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"www\S+", "", text)

    # Step 3 — remove emails
    text = re.sub(r"\S+@\S+", "", text)

    # Step 4 — remove special characters and numbers
    text = re.sub(r"[^a-z\s]", "", text)

    # Step 5 — tokenise
    tokens = word_tokenize(text)

    # Step 6 — remove stopwords and short tokens
    stop_words = set(stopwords.words("english"))
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]

    # Step 7 — stem
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(t) for t in tokens]

    # Step 8 — join back into string
    return " ".join(tokens)


def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    print("Cleaning text...")
    df["clean_text"] = df["description"].apply(clean_text)

    # Remove rows where cleaning produced empty text
    df = df[df["clean_text"].str.len() > 20]
    df = df.reset_index(drop=True)

    print(f"Preprocessed {len(df)} job postings")
    print(f"\nExample — before cleaning:")
    print(df["description"].iloc[0][:200])
    print(f"\nExample — after cleaning:")
    print(df["clean_text"].iloc[0][:200])

    return df