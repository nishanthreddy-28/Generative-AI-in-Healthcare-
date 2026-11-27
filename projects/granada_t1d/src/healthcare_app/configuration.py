"""Optional credentials from the user's private local Python configuration."""
import os


def local_groq_key():
    if os.environ.get("APP_USE_LOCAL_CREDENTIALS") == "0" or os.environ.get("APP_PUBLIC_DEPLOYMENT") == "1":
        return ""
    try:
        from .local_credentials import GROQ_API_KEY
    except ImportError:
        return ""
    return GROQ_API_KEY.strip() if isinstance(GROQ_API_KEY, str) else ""
