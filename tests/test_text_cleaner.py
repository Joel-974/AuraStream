"""
Unit tests for Module 2 text cleaning (`preprocessing/text_cleaner.py`).
"""

from preprocessing.text_cleaner import clean_text


def test_normal_text():
    out = clean_text("Flood water has entered 20 houses in Alappuzha.")
    assert out == "flood water has entered 20 houses in alappuzha."


def test_empty_and_null_text():
    assert clean_text("") == ""
    assert clean_text("   \n\t  ") == ""
    assert clean_text(None) == ""
    assert clean_text(12345) == ""


def test_extra_whitespace_and_uppercase():
    out = clean_text("  FLOOD   water\n\thas   entered   ")
    assert out == "flood water has entered"


def test_urls_mentions_and_hashtags():
    raw = "RT @rescue_unit: #FloodRelief needed at https://t.co/abc123 immediately!"
    out = clean_text(raw)
    assert "https://t.co/abc123" not in out
    assert "@rescue_unit" not in out
    assert "floodrelief" in out
    assert "immediately!" in out


def test_repeated_punctuation_and_html():
    raw = "Help us!!! 5 people trapped &amp; injured???"
    out = clean_text(raw)
    assert out == "help us! 5 people trapped & injured?"


def test_unicode_and_disaster_preservation():
    raw = "Not safe: 0 rescuers, no power in Kochi — 12 injured."
    out = clean_text(raw)
    assert "not" in out
    assert "no" in out
    assert "0" in out
    assert "12" in out
    assert "injured" in out
