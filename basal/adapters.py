"""basal.adapters is basal_sdk.adapters, the same module (the Python client is the basal-sdk distribution since 3.0, and
basal-engine installs it at its own version): code written for basal 2.x keeps importing it from here, and a monkeypatch
of basal.adapters patches basal_sdk.adapters."""
import sys

from basal_sdk import adapters

sys.modules[__name__] = adapters
