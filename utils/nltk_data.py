"""Access tokenizers and corpora in the repository's local NLTK data directory."""

from pathlib import Path


PROJECT_NLTK_DATA_DIR = str(Path(__file__).resolve().parents[1] / "dataset" / "nltk_data")


def register_project_nltk_data() -> str:
    """Make the local data discoverable without requiring an NLTK_DATA setting."""
    from nltk import data

    if PROJECT_NLTK_DATA_DIR not in data.path:
        data.path.insert(0, PROJECT_NLTK_DATA_DIR)
    return PROJECT_NLTK_DATA_DIR


def sent_tokenize(text: str, language: str = "english") -> list[str]:
    from nltk.tokenize import sent_tokenize as tokenize

    register_project_nltk_data()
    return tokenize(text, language=language)


def word_tokenize(
    text: str, language: str = "english", preserve_line: bool = False
) -> list[str]:
    from nltk.tokenize import word_tokenize as tokenize

    register_project_nltk_data()
    return tokenize(text, language=language, preserve_line=preserve_line)
