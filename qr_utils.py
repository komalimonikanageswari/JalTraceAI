"""QR code generation and decoding helpers for JalTrace AI (R1).

Uses `qrcode` (with Pillow) for generating delivery-point / household QR codes
and OpenCV's `cv2.QRCodeDetector` for decoding captured camera images or
uploaded image files.

No Streamlit or database dependency so this module can be unit-tested directly.
"""

from io import BytesIO
from typing import Dict, Optional
import numpy as np

QR_PREFIX = "JALTRACE-POINT"
QR_VERSION = "v1"


def build_qr_payload(household_id: str, locality: str) -> str:
    """Build a stable, human-inspectable QR payload for a household drop point."""
    hid = str(household_id or "").strip()
    loc = str(locality or "").strip()
    if not hid:
        raise ValueError("household_id is required to build a QR payload")
    if not loc:
        raise ValueError("locality is required to build a QR payload")
    return f"{QR_PREFIX}|{QR_VERSION}|{hid}|{loc}"


def parse_qr_payload(payload: Optional[str]) -> Dict[str, str]:
    """Validate and parse a JalTrace AI QR payload string.

    Raises ValueError if the payload is blank, malformed, or not issued for a
    JalTrace AI delivery point.
    """
    if not payload or not isinstance(payload, str):
        raise ValueError("QR payload is empty or invalid.")
    parts = [p.strip() for p in payload.strip().split("|")]
    if len(parts) != 4:
        raise ValueError("Invalid QR code format. Expected a JalTrace delivery point QR.")
    prefix, version, household_id, locality = parts
    if prefix != QR_PREFIX or version != QR_VERSION:
        raise ValueError("Unrecognized QR code. Please scan an official JalTrace drop-point QR.")
    if not household_id or not locality:
        raise ValueError("QR code is missing household ID or area information.")
    return {
        "payload": f"{prefix}|{version}|{household_id}|{locality}",
        "household_id": household_id,
        "locality": locality,
    }


def generate_qr_png_bytes(payload: str, box_size: int = 8, border: int = 4) -> bytes:
    """Generate a crisp PNG QR code image as raw bytes."""
    import qrcode

    clean = str(payload or "").strip()
    if not clean:
        raise ValueError("QR payload cannot be empty.")

    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=max(2, int(box_size)),
        border=max(1, int(border)),
    )
    qr.add_data(clean)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def decode_qr_from_bytes(image_bytes: Optional[bytes]) -> Optional[str]:
    """Decode a QR code from raw PNG/JPEG image bytes using OpenCV QRCodeDetector.

    Returns the decoded text string, or None if no valid QR code is found or if
    the image cannot be read.
    """
    if not image_bytes or not isinstance(image_bytes, (bytes, bytearray)):
        return None

    import cv2

    np_buf = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return None

    detector = cv2.QRCodeDetector()

    # Pass 1: direct decode on original image
    data, _, _ = detector.detectAndDecode(image)
    if data and data.strip():
        return data.strip()

    # Pass 2: grayscale + mild contrast/upscale fallback for webcam shots
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    data, _, _ = detector.detectAndDecode(gray)
    if data and data.strip():
        return data.strip()

    if min(gray.shape[:2]) < 400:
        enlarged = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        data, _, _ = detector.detectAndDecode(enlarged)
        if data and data.strip():
            return data.strip()

    return None


def decode_and_parse_qr(image_bytes: Optional[bytes]) -> Dict[str, object]:
    """Decode a QR image and validate it as a JalTrace AI drop-point payload."""
    decoded = decode_qr_from_bytes(image_bytes)
    if decoded is None:
        return {
            "valid": False,
            "error": "No QR code could be read from the image. Ensure the QR code is clear and well-lit.",
        }
    try:
        parsed = parse_qr_payload(decoded)
        return {
            "valid": True,
            "payload": parsed["payload"],
            "household_id": parsed["household_id"],
            "locality": parsed["locality"],
        }
    except ValueError as err:
        return {
            "valid": False,
            "error": str(err),
            "raw_data": decoded,
        }
