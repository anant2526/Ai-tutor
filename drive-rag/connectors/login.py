"""Sign in to Google Drive once. Run: python -m connectors.login"""
import sys

from core.config import Settings

from .base import ConnectorError
from .google_drive import login

if __name__ == "__main__":
    try:
        print("Signed in. Token saved to", login(Settings()))
    except ConnectorError as e:
        sys.exit(str(e))
