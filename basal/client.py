"""basal.client is basal_sdk.client, the same module (the Python client is the basal-sdk distribution since 3.0, and
basal-engine installs it at its own version): code written for basal 2.x keeps importing it from here, and a monkeypatch
of basal.client patches basal_sdk.client."""
import sys

from basal_sdk import client

sys.modules[__name__] = client
