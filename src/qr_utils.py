"""
qr_utils.py
-----------
Generate QR code images (for building test samples) and decode QR images
back into their embedded string/URL (the real-world entry point of the
pipeline: a user scans a QR code -> we get a raw string -> analyze it).

Decoding uses OpenCV's built-in QRCodeDetector as the primary method. Unlike
pyzbar, this needs no external system library (no zbar DLL/.so to install),
which avoids a common Windows failure mode where pyzbar can't find
libzbar/libiconv at runtime even though the Python package installed fine.
pyzbar is tried as a secondary fallback only if it's importable and OpenCV
didn't find a code (e.g. for some unusual/low-contrast codes it handles
better) -- but nothing here requires pyzbar to work.
"""

import cv2
import qrcode


def generate_qr(data: str, path: str) -> str:
    """Encode `data` (e.g. a URL) into a QR code PNG saved at `path`."""
    img = qrcode.make(data)
    img.save(path)
    return path


def _decode_with_opencv(path: str) -> list[str]:
    img = cv2.imread(path)
    if img is None:
        return []
    detector = cv2.QRCodeDetector()
    # detectAndDecodeMulti handles multiple codes in one image; falls back
    # to the single-code method for older OpenCV builds that lack it.
    try:
        ok, decoded_info, points, _ = detector.detectAndDecodeMulti(img)
        if ok:
            return [s for s in decoded_info if s]
    except AttributeError:
        pass
    data, points, _ = detector.detectAndDecode(img)
    return [data] if data else []


def _decode_with_pyzbar(path: str) -> list[str]:
    try:
        from pyzbar.pyzbar import decode as zbar_decode
        from PIL import Image
    except (ImportError, OSError):
        return []
    try:
        img = Image.open(path)
        results = zbar_decode(img)
        return [r.data.decode("utf-8") for r in results]
    except Exception:
        return []


def decode_qr(path: str) -> list[str]:
    """
    Decode a QR code image file into its embedded string(s).
    Returns a list because an image could theoretically contain multiple codes.
    """
    results = _decode_with_opencv(path)
    if results:
        return results
    return _decode_with_pyzbar(path)


if __name__ == "__main__":
    import tempfile
    import os

    test_url = "http://paypal-secure-login.verify-account.info/webscr"
    tmp_path = os.path.join(tempfile.gettempdir(), "test_qr.png")
    generate_qr(test_url, tmp_path)
    decoded = decode_qr(tmp_path)
    print("Encoded :", test_url)
    print("Decoded :", decoded)
    assert decoded[0] == test_url, "round-trip mismatch!"
    print("Round-trip OK")

