# basal-sdk

The Python client of [basal](https://github.com/rkinas/basal)'s server, basal-serve: typed decisions (choice, yes-no,
score and the other question types of `POST /v1/systemone`) with calibrated probabilities. Blocking (`Basal`) or
asyncio (`AsyncBasal`), with timeouts, retries and fail-open; ready question sets (`basal_sdk.presets`) and tools for
LangChain, LlamaIndex and CrewAI (`basal_sdk.adapters`). Its only dependency is httpx: no torch, no model.

```bash
pip install basal-sdk
```

```python
from basal_sdk import Basal, choice, yes_no

b = Basal("http://127.0.0.1:8000", timeout=10, retries=2)
a = b.decide("Since 7:40 no card terminal works in the Gdańsk branch; only cash.",
             {"dept": choice("Which department?", {"it": "IT", "tills": "Tills"}),
              "card": yes_no("Is it about card payments?")})
print(a["dept"]["choice"], a["card"]["noul"])
```

Which install gives which import:

| Install | Imports |
|---|---|
| `pip install basal-sdk` (an application that calls a server) | `basal_sdk` |
| `pip install basal-engine` (the server; it installs basal-sdk of the same version) | `basal` and `basal_sdk`; `basal.client`, `basal.presets` and `basal.adapters` are the modules of `basal_sdk` |

basal-sdk and basal-engine are released together, at one version. The methods, errors and options are described in
[docs/INSTALL.md](https://github.com/rkinas/basal/blob/main/docs/INSTALL.md#python-client) and the request and answer
shapes in [docs/API.md](https://github.com/rkinas/basal/blob/main/docs/API.md). Apache-2.0.
