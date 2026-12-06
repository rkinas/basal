"""basal-sdk: the Python client of basal-serve (POST /v1/systemone), its preset question sets and the agent-framework
adapters, with httpx as its only dependency (no torch, no model). basal-engine installs it at its own version, and
there basal.client, basal.presets and basal.adapters are these same modules.

  from basal_sdk import Basal, choice, yes_no
  b = Basal("http://127.0.0.1:8000")
  b.decide(state, {"dept": choice("Which department?", {"billing": "Billing", "tech": "Technical support"}),
                   "urgent": yes_no("Is it urgent?")})

basal_sdk.client (Basal, AsyncBasal, the errors and question types), basal_sdk.presets (ready question sets, guard and
route), basal_sdk.adapters (LangChain, LlamaIndex, CrewAI tools)."""
from .client import (BUILTIN_RULE, AsyncBasal, AuthError, Basal, BasalError, Decision, EngineStalled, InvalidRequest,
                     NotReady, OutOfMemory, QuestionError, ServerError, act, choice, classify, complete, compress, decision_of,
                     extract, fails_open, media_type, multi, rank, retryable, score, tool, verify, yes_no)

# basal-engine's: the two are released together (tests/test_versions.py)
__version__ = "3.0.5"
__all__ = ["BUILTIN_RULE", "AsyncBasal", "AuthError", "Basal", "BasalError", "Decision", "EngineStalled",
           "InvalidRequest", "NotReady",
           "OutOfMemory", "QuestionError", "ServerError", "act", "choice", "classify", "complete", "compress",
           "decision_of", "extract", "fails_open", "media_type", "multi", "rank", "retryable", "score", "tool",
           "verify", "yes_no"]
