"""Stripe Checkout subscriptions over plain HTTPS (no SDK needed)."""

import hashlib
import hmac
import time

import httpx

from .config import Settings


async def create_checkout(settings: Settings, plan: str, email: str, account_id: int) -> str:
    price = getattr(settings, f"stripe_price_{plan}")
    data = {
        "mode": "subscription",
        "customer_email": email,
        "client_reference_id": str(account_id),
        "line_items[0][price]": price,
        "line_items[0][quantity]": "1",
        "success_url": f"{settings.public_url}/?paid=1",
        "cancel_url": f"{settings.public_url}/?paid=0",
    }
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post("https://api.stripe.com/v1/checkout/sessions",
                                     data=data, auth=(settings.stripe_secret, ""))
    response.raise_for_status()
    return response.json()["url"]


def verify_signature(payload: bytes, header: str, secret: str, tolerance: int = 300) -> bool:
    """Check the Stripe-Signature header (HMAC-SHA256 over '<timestamp>.<body>')."""
    if not secret:
        return False
    parts = [item.split("=", 1) for item in header.split(",") if "=" in item]
    timestamp = next((v for k, v in parts if k == "t"), "")
    if not timestamp.isdigit() or abs(time.time() - int(timestamp)) > tolerance:
        return False
    expected = hmac.new(secret.encode(), timestamp.encode() + b"." + payload,
                        hashlib.sha256).hexdigest()
    return any(k == "v1" and hmac.compare_digest(v.encode(), expected.encode())
               for k, v in parts)
