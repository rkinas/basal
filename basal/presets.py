"""basal.presets is basal_sdk.presets, the same module (the Python client is the basal-sdk distribution since 3.0, and
basal-engine installs it at its own version): code written for basal 2.x keeps importing it from here, and a monkeypatch
of basal.presets patches basal_sdk.presets."""
import sys

from basal_sdk import presets

sys.modules[__name__] = presets
