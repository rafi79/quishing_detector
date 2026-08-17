"""
content_features.py
--------------------
Second-layer analysis: given the HTML of a landing page (fetched by whatever
production crawler/sandbox you wire up), extract features that indicate
phishing intent -- login forms harvesting credentials, urgency language,
brand-domain mismatch, hidden/obfuscated elements, etc.

NOTE: This module does NOT fetch URLs itself. In this prototype it is
deliberately decoupled from live crawling for two reasons:
  1. Safety: a phishing-detection pipeline should fetch suspicious URLs only
     inside an isolated sandbox/headless browser with no credentials, not
     from a general-purpose environment.
  2. Testability: keeping HTML-in -> features-out lets you unit test this
     layer with saved/synthetic pages before wiring up a real fetcher.

Wire this up in production as:
    html = sandboxed_fetch(url)              # your crawler
    feats = extract_content_features(html, url)
"""

import re
from collections import Counter

URGENCY_WORDS = [
    "urgent", "immediately", "suspended", "verify now", "act now",
    "limited time", "expires", "your account will be", "unusual activity",
    "click here", "confirm your identity", "restricted",
]

BRAND_NAMES = [
    "paypal", "apple", "microsoft", "google", "amazon", "netflix",
    "bank", "chase", "wellsfargo", "facebook", "instagram", "dhl", "fedex",
]


def _text_only(html: str) -> str:
    text = re.sub(r"<script.*?</script>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def extract_content_features(html: str, url: str = "") -> dict:
    """Compute page-content features from raw HTML string."""
    html_l = html.lower()
    text = _text_only(html)
    url_l = url.lower()

    num_password_fields = len(re.findall(r'type=["\']password["\']', html_l))
    num_forms = len(re.findall(r"<form", html_l))
    num_external_scripts = len(re.findall(r'<script[^>]+src=["\']https?://', html_l))
    num_iframes = len(re.findall(r"<iframe", html_l))
    has_favicon_mismatch = 0  # placeholder: compare favicon domain vs page domain in production

    brand_mentions = [b for b in BRAND_NAMES if b in text]
    brand_in_domain = any(b in url_l for b in brand_mentions) if brand_mentions else True
    # brand mentioned in page text but NOT in the domain -> classic impersonation signal
    brand_domain_mismatch = int(len(brand_mentions) > 0 and not brand_in_domain)

    urgency_hits = sum(text.count(w) for w in URGENCY_WORDS)

    features = {
        "num_password_fields": num_password_fields,
        "has_login_form": int(num_password_fields > 0 or "login" in text or "sign in" in text),
        "num_forms": num_forms,
        "num_external_scripts": num_external_scripts,
        "num_iframes": num_iframes,
        "has_favicon_mismatch": has_favicon_mismatch,
        "brand_mentions_count": len(brand_mentions),
        "brand_domain_mismatch": brand_domain_mismatch,
        "urgency_keyword_count": urgency_hits,
        "text_length": len(text),
        "hidden_elements": len(re.findall(r'display:\s*none|visibility:\s*hidden', html_l)),
        "obfuscated_js": int(bool(re.search(r"eval\(|unescape\(|fromCharCode", html_l))),
    }
    return features


FEATURE_NAMES = list(extract_content_features("<html></html>").keys())


if __name__ == "__main__":
    fake_paypal_html = """
    <html><body>
    <h1>PayPal Account Verification</h1>
    <p>Your account will be suspended. Verify now to avoid restricted access.</p>
    <form><input type="text"><input type="password"></form>
    <iframe src="http://tracker.example/x"></iframe>
    </body></html>
    """
    print(extract_content_features(fake_paypal_html, url="paypal-verify.tk/login"))
