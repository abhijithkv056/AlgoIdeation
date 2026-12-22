"""FYERS API v3 authentication supporting headless TOTP (server) and local token flow."""

from __future__ import annotations

import hashlib
import logging
from urllib.parse import parse_qs, urlparse

from common.config import Settings

try:
    import pyotp
    import requests
    from fyers_apiv3 import fyersModel
except ImportError:  # pragma: no cover - optional for offline/local paper runs
    pyotp = None
    requests = None
    fyersModel = None


def _generate_app_id_hash(app_id: str, secret_id: str) -> str:
    raw = f"{app_id}:{secret_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def headless_fyers_login(settings: Settings, logger: logging.Logger | None = None) -> str:
    """Programmatically obtain a daily FYERS access_token using TOTP + PIN (no browser)."""
    log = logger or logging.getLogger(__name__)
    if pyotp is None or requests is None or fyersModel is None:
        raise RuntimeError("fyers-apiv3, pyotp, and requests are required for live FYERS login.")

    required = {
        "FYERS_APP_ID": settings.fyers_app_id,
        "FYERS_SECRET_ID": settings.fyers_secret_id,
        "FYERS_USER_ID": settings.fyers_user_id,
        "FYERS_PIN": settings.fyers_pin,
        "FYERS_TOTP_SECRET": settings.fyers_totp_secret,
    }
    missing = [k for k, v in required.items() if not v]
    if missing:
        raise ValueError(f"Missing FYERS credentials in .env: {', '.join(missing)}")

    base = "https://api-t2.fyers.in/vagator/v2"
    s = requests.Session()

    # Step 1: Send login OTP request
    r1 = s.post(f"{base}/send_login_otp", json={"fy_id": settings.fyers_user_id, "app_id": "2"}, timeout=10)
    r1.raise_for_status()
    request_key = r1.json()["request_key"]

    # Step 2: Verify TOTP
    otp = pyotp.TOTP(settings.fyers_totp_secret).now()
    r2 = s.post(f"{base}/verify_otp", json={"request_key": request_key, "otp": otp}, timeout=10)
    r2.raise_for_status()
    request_key_2 = r2.json()["request_key"]

    # Step 3: Verify 4-digit PIN
    r3 = s.post(
        f"{base}/verify_pin",
        json={"request_key": request_key_2, "identity_type": "pin", "identifier": settings.fyers_pin},
        timeout=10,
    )
    r3.raise_for_status()
    bearer_token = r3.json()["data"]["access_token"]

    # Step 4: Request auth_code via token endpoint
    token_payload = {
        "fyers_id": settings.fyers_user_id,
        "app_id": settings.fyers_app_id.split("-")[0],
        "redirect_uri": settings.fyers_redirect_uri,
        "appType": "100",
        "code_challenge": "",
        "state": "algo_ideation",
        "scope": "",
        "nonce": "",
        "response_type": "code",
        "create_cookie": True,
    }
    r4 = s.post(
        "https://api-t1.fyers.in/api/v3/token",
        headers={"Authorization": f"Bearer {bearer_token}"},
        json=token_payload,
        timeout=10,
    )
    r4.raise_for_status()
    redirect_url = r4.json()["Url"]
    auth_code = parse_qs(urlparse(redirect_url).query)["auth_code"][0]

    # Step 5: Exchange auth_code for daily access_token
    session = fyersModel.SessionModel(
        client_id=settings.fyers_app_id,
        secret_key=settings.fyers_secret_id,
        redirect_uri=settings.fyers_redirect_uri,
        response_type="code",
        grant_type="authorization_code",
    )
    session.set_token(auth_code)
    token_resp = session.generate_token()
    access_token = token_resp["access_token"]
    log.info("FYERS headless TOTP authentication succeeded.")
    return access_token


def authenticate_fyers(settings: Settings, logger: logging.Logger | None = None) -> object:
    """Return an authenticated FyersModel client."""
    if fyersModel is None:
        raise RuntimeError("fyers-apiv3 is not installed. Run `uv sync` or `pip install fyers-apiv3`.")
    access_token = headless_fyers_login(settings, logger=logger)
    return fyersModel.FyersModel(
        client_id=settings.fyers_app_id,
        token=access_token,
        is_async=False,
        log_path=str(settings.log_dir),
    )
