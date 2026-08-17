"""
url_features.py
----------------
Extracts lexical / structural features from a URL that are known indicators
of phishing in the security literature (IP-based hosts, excessive subdomains,
suspicious characters, URL shorteners, entropy, suspicious TLDs, etc).

These features do NOT require visiting the URL — they are fast and safe to
compute on every URL extracted from a QR code, which is why they form the
first line of defense in the framework (low computational overhead).
"""

import re
import math
from urllib.parse import urlparse
from collections import Counter

# A short, illustrative list of known URL-shortening services.
SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "cutt.ly", "rebrand.ly", "shorturl.at", "tiny.cc", "rb.gy",
}

# TLDs frequently abused in phishing campaigns (illustrative, not exhaustive).
SUSPICIOUS_TLDS = {
    "zip", "review", "country", "kim", "cricket", "science", "work", "party",
    "gq", "link", "xyz", "top", "click", "loan", "men",
}

SUSPICIOUS_KEYWORDS = [
    "login", "verify", "secure", "account", "update", "confirm", "signin",
    "banking", "password", "billing", "suspend", "unlock", "wallet",
    "reset", "webscr", "invoice",
]


def _shannon_entropy(s: str) -> float:
    """Shannon entropy of a string — random-looking/obfuscated hosts score higher."""
    if not s:
        return 0.0
    freq = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in freq.values())


def _normalize_url(url: str) -> str:
    url = url.strip()
    if not re.match(r"^\w+://", url):
        url = "http://" + url
    return url


def extract_features(raw_url: str) -> dict:
    """
    Compute a dict of numeric/boolean features for a single URL.
    Safe to call on arbitrary/untrusted strings (no network access here).
    """
    url = _normalize_url(raw_url)
    try:
        parsed = urlparse(url)
        host = parsed.netloc.split(":")[0].lower()
        path = parsed.path or ""
        query = parsed.query or ""
        scheme = parsed.scheme
        port = parsed.port
        netloc = parsed.netloc
    except ValueError:
        # Malformed URL (e.g. stray '[' ']' breaking IPv6 bracket parsing,
        # common in noisy real-world phishing datasets). Fall back to a
        # best-effort manual split so a single bad sample can't crash training.
        scheme = "https" if url.lower().startswith("https://") else "http"
        rest = re.sub(r"^\w+://", "", url)
        host = rest.split("/")[0].split(":")[0].lower()
        path = "/" + "/".join(rest.split("/")[1:]) if "/" in rest else ""
        query = path.split("?", 1)[1] if "?" in path else ""
        port = None
        netloc = rest.split("/")[0]

    full = url.lower()
    labels = host.split(".") if host else []
    tld = labels[-1] if len(labels) > 0 else ""

    features = {
        "url_length": len(url),
        "host_length": len(host),
        "path_length": len(path),
        "num_dots": host.count("."),
        "num_hyphens": full.count("-"),
        "num_digits": sum(c.isdigit() for c in full),
        "num_subdomains": max(len(labels) - 2, 0),
        "num_query_params": query.count("=") if query else 0,
        "num_special_chars": len(re.findall(r"[^a-zA-Z0-9.\-/:_]", full)),
        "has_at_symbol": int("@" in full),
        "has_ip_address": int(bool(re.match(
            r"^(\d{1,3}\.){3}\d{1,3}$", host))),
        "has_https": int(scheme == "https"),
        "is_shortener": int(host in SHORTENER_DOMAINS),
        "suspicious_tld": int(tld in SUSPICIOUS_TLDS),
        "has_suspicious_keyword": int(any(k in full for k in SUSPICIOUS_KEYWORDS)),
        "num_suspicious_keywords": sum(k in full for k in SUSPICIOUS_KEYWORDS),
        "host_entropy": round(_shannon_entropy(host), 3),
        "digit_ratio_host": round(sum(c.isdigit() for c in host) / len(host), 3) if host else 0.0,
        "path_depth": path.count("/"),
        "has_port": int(port is not None) if netloc else 0,
        "double_slash_in_path": int("//" in path),
    }
    return features


FEATURE_NAMES = list(extract_features("http://example.com/").keys())


if __name__ == "__main__":
    samples = [
        "google.com",
        "paypal-secure-login.verify-account.info/webscr?cmd=confirm",
        "192.168.10.5/login.php",
        "bit.ly/3xAbCd",
    ]
    for s in samples:
        print(s, "->", extract_features(s))
