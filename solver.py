import hashlib
import re
import os
import csv
from typing import Tuple, List

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import shap
import nltk


try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

STUDENT_ID = "STU027"
NUMERIC_ID = str(int(STUDENT_ID[3:]))  # "027" -> "27"


def compute_id_hash_prefix(student_id: str) -> str:
    h = hashlib.sha256(student_id.encode("utf-8")).hexdigest().upper()
    return h[:8]


def first_8_non_space(title: str) -> str:
    no_space = title.replace(" ", "")
    return no_space[:8]


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_candidate_books(books_path: str) -> pd.DataFrame:
    df = pd.read_csv(
        books_path,
        engine="python",
        on_bad_lines="skip",
    )
   
    return df[(df["rating_number"] == 1234) & (df["average_rating"] == 5.0)].copy()


def find_book_and_review(
    reviews_path: str,
    candidate_books: pd.DataFrame,
    hash_prefix: str,
    text_col: str = "text",
    book_id_col: str = "book_id",
) -> Tuple[str, str, str]:
    """
    Scan reviews line-by-line for hash_prefix (case-insensitive) in text_col.
    Returns (book_id, review_id, review_text) for the matching review.
    """
    hash_lower = hash_prefix.lower()
    candidate_ids = set(candidate_books[book_id_col].astype(str).tolist())

    with open(reviews_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        if book_id_col not in reader.fieldnames:
            raise KeyError(f"Column {book_id_col} not found in reviews.csv header: {reader.fieldnames}")
        if text_col not in reader.fieldnames:
            raise KeyError(f"Column {text_col} not found in reviews.csv header: {reader.fieldnames}")

        for idx, row in enumerate(reader):
            try:
                book_id_val = str(row.get(book_id_col, ""))
                if book_id_val not in candidate_ids:
                    continue
                text_val = str(row.get(text_col, "") or "")
                if hash_lower in text_val.lower():
                    review_id = str(row.get("review_id", idx))
                    return book_id_val, review_id, text_val
            except Exception:
                # Skip any malformed line
                continue

    # If nothing is found, indicate this with Nones instead of raising
    return None, None, None


def label_suspicion(text: str, rating: float) -> int:
    """
    Heuristic label:
    - Suspicious (1): 5-star + short + superlatives.
    - Genuine (0): 5-star + detailed + domain-specific language.
    Otherwise: -1 (ignore).
    """
    if pd.isna(text):
        return -1
    text_str = str(text).lower()
    words = text_str.split()
    length = len(words)

    superlatives = [
        "amazing", "incredible", "perfect", "best", "awesome",
        "must-read", "life-changing", "unbelievable", "flawless"
    ]
    domain_words = [
        "character", "characters", "plot", "story", "narrative",
        "world-building", "prose", "pacing", "dialogue", "theme",
        "setting", "writing", "development", "arc"
    ]

    has_superlative = any(w in text_str for w in superlatives)
    has_domain = any(w in text_str for w in domain_words)

    if rating == 5:
        if length <= 12 and has_superlative:
            return 1  # suspicious
        if length >= 25 and has_domain:
            return 0  # genuine

    return -1  # ignore


def collect_book_reviews(
    reviews_path: str,
    target_book_id: str,
    book_id_col: str = "book_id",
    text_col: str = "text",
    rating_col: str = "rating",
) -> pd.DataFrame:
    rows = []
    chunksize = 100_000
    for chunk in pd.read_csv(
        reviews_path,
        chunksize=chunksize,
        engine="python",
        on_bad_lines="skip",
    ):
        if book_id_col not in chunk.columns:
            raise KeyError(f"Column {book_id_col} not found in reviews.csv")
        if text_col not in chunk.columns:
            raise KeyError(f"Column {text_col} not found in reviews.csv")
        if rating_col not in chunk.columns:
            raise KeyError(f"Column {rating_col} not found in reviews.csv")

        sub = chunk[chunk[book_id_col].astype(str) == str(target_book_id)].copy()
        if sub.empty:
            continue
        rows.append(sub)

    if not rows:
        raise RuntimeError(f"No reviews found for book_id={target_book_id}")

    df = pd.concat(rows, ignore_index=True)
    return df


def train_suspicion_model(df_book: pd.DataFrame) -> Tuple[Pipeline, pd.DataFrame]:
    df = df_book.copy()
    df["label"] = [
        label_suspicion(t, float(r)) for t, r in zip(df["text"], df["rating"])
    ]
    df = df[df["label"] != -1].copy()
    if df["label"].nunique() < 2:
        raise RuntimeError("Not enough labeled data to train model.")

    X = df["text"].astype(str)
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)),
            ("logreg", LogisticRegression(max_iter=1000)),
        ]
    )
    clf.fit(X_train, y_train)
    acc = clf.score(X_test, y_test)
    print(f"Suspicion model accuracy (hold-out): {acc:.3f}")

    return clf, df


def get_top3_words_reducing_suspicion(
    clf: Pipeline,
    df_labeled: pd.DataFrame,
) -> List[str]:
    # Genuine reviews -> label 0
    genuine = df_labeled[df_labeled["label"] == 0].copy()
    if genuine.empty:
        raise RuntimeError("No genuine reviews available for SHAP analysis.")

    X_text = genuine["text"].astype(str).tolist()

    vectorizer: TfidfVectorizer = clf.named_steps["tfidf"]
    logreg: LogisticRegression = clf.named_steps["logreg"]

    X_vec = vectorizer.transform(X_text)

    print("Running SHAP LinearExplainer on genuine reviews...")
    explainer = shap.LinearExplainer(logreg, X_vec, feature_perturbation="interventional")
    shap_values = explainer.shap_values(X_vec)[1]  # class 1 = suspicious

    # Define "low suspicion" as predicted P(suspicious) < 0.3
    proba = clf.predict_proba(X_text)[:, 1]
    low_susp_mask = proba < 0.3
    if not low_susp_mask.any():
        # fall back to all genuine reviews
        low_susp_mask = np.ones_like(proba, dtype=bool)

    shap_low = shap_values[low_susp_mask]
    # Average SHAP value per feature
    mean_shap = shap_low.mean(axis=0).A1  # to 1D array
    # Negative SHAP -> reduces suspicion
    feature_names = np.array(vectorizer.get_feature_names_out())

    # Pick 3 most negative (strongest suspicion-reducing)
    idx_sorted = np.argsort(mean_shap)  # ascending
    top3_indices = idx_sorted[:3]
    top3_words = feature_names[top3_indices].tolist()
    print("Top 3 suspicion-reducing words:", top3_words)
    return top3_words


def main():
    books_path = "/content/books.csv"
    reviews_path = "/content/reviews.csv"

    if not os.path.exists(books_path) or not os.path.exists(reviews_path):
        raise FileNotFoundError("Place books.csv and reviews.csv in the same folder as solver.py.")

    # Step 1 – compute ID hash prefix
    hash_prefix = compute_id_hash_prefix(STUDENT_ID)
    print(f"SHA256({STUDENT_ID}) first 8 hex (uppercase): {hash_prefix}")

    # Step 1 – candidate books
    print("Loading candidate books...")
    candidate_books = load_candidate_books(books_path)
    print(f"Found {len(candidate_books)} candidate books with rating_number=1234 & average_rating=5.0")

    if candidate_books.empty:
        raise RuntimeError("No candidate books found. Check column names or filters.")

    # Step 1 – find the specific book via reviews containing hash_prefix
    print("Scanning reviews to locate the book with embedded hash...")
    target_book_id, fake_review_id, fake_review_text = find_book_and_review(
        reviews_path=reviews_path,
        candidate_books=candidate_books,
        hash_prefix=hash_prefix,
        text_col="text",            
        book_id_col="parent_asin",   
    )
    if target_book_id is None:
        print("No review containing the hash was found for any candidate book.")
        print("Exiting without computing flags, since the target book cannot be identified.")
        return

    print(f"Target book_id: {target_book_id}")
    print(f"Fake review id: {fake_review_id}")

    book_row = candidate_books[candidate_books["parent_asin"].astype(str) == str(target_book_id)].iloc[0]
    book_title = str(book_row["title"])
    print("Book title:", book_title)

    title_8 = first_8_non_space(book_title)
    flag1 = sha256_hex(title_8)
    print("Title first 8 non-space chars:", title_8)
    print("FLAG1 =", flag1)

 
    flag2_inner = hash_prefix
    flag2 = f"FLAG2{{{flag2_inner}}}"
    print("FLAG2 =", flag2)

  
    print("Collecting all reviews for the target book...")
    df_book = collect_book_reviews(
        reviews_path=reviews_path,
        target_book_id=target_book_id,
        book_id_col="parent_asin",
        text_col="text",
        rating_col="rating",
    )

    print(f"Total reviews for target book: {len(df_book)}")

    clf, df_labeled = train_suspicion_model(df_book)

    top3_words = get_top3_words_reducing_suspicion(clf, df_labeled)


    concat_str = "".join(top3_words) + NUMERIC_ID
    flag3_hash = sha256_hex(concat_str)[:10]
    flag3 = f"FLAG3{{{flag3_hash}}}"
    print("Concatenated for FLAG3:", concat_str)
    print("FLAG3 =", flag3)


    with open("flags.txt", "w", encoding="utf-8") as f:
        f.write(f"FLAG1 = {flag1}\n")
        f.write(f"FLAG2 = {flag2}\n")
        f.write(f"FLAG3 = {flag3}\n")

    print("\nAll flags written to flags.txt")


if __name__ == "__main__":
    main()