"""
Feature preparation bridge between Module 2 (Preprocessing) and Module 3 (Classification).

Boundary of responsibility:
- Module 2 (here): Cleans text (`clean_text`), tokenizes if needed (`extract_tokens`),
  and prepares a `DisasterReportInput` containing `cleaned_text`.
- Module 3 (`classification/baseline_model.py`): Owns the trained `PureTfidfVectorizer`
  and `PureNaiveBayesClassifier`. Module 2 never fits a separate TF-IDF vectorizer.
"""

from typing import List

from classification.baseline_model import tokenize as classifier_tokenize
from classification.schemas import DisasterReportInput
from preprocessing.schemas import PreprocessedReport


def extract_tokens(cleaned_text: str) -> List[str]:
    """Tokenize cleaned text using the exact tokenizer used by the classifier."""
    if not cleaned_text or not isinstance(cleaned_text, str):
        return []
    return classifier_tokenize(cleaned_text)


def to_classifier_input(preprocessed: PreprocessedReport) -> DisasterReportInput:
    """
    Convert a PreprocessedReport into a DisasterReportInput ready for
    `DisasterClassifier.predict()` or `process_report()`.
    """
    return DisasterReportInput(
        report_id=preprocessed.report_id,
        text=preprocessed.cleaned_text,
        timestamp=preprocessed.timestamp,
        location=preprocessed.location,
        modalities_available=preprocessed.modalities_available,
        metadata={
            **(preprocessed.metadata or {}),
            "original_text": preprocessed.original_text,
            "preprocessing_version": preprocessed.preprocessing_version,
        },
    )
