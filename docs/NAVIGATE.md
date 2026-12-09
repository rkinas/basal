# Navigate and rank (experimental, 2.5)

Two features for retrieval with typed decisions, after *Retriever-Free Retrieval: Navigating Documents with Decision
Models* (Wan, Jünger, Du, Liu, Krishnan and Weinberger, arXiv 2610.35868):

- the **`rank` question type**: one request ranks thousands of candidates, more than the 255 options of a choice
  question;
- **`basal-navigate`**: retrieval without an index. The corpus is a tree (topics, pages, sections, passages); at each
  level the model judges the candidates together and only the best branches are opened.

*Experimental* (see [FEATURES.md](FEATURES.md)): the API may change in a minor release, and the models were not trained
on these prompts. Check the quality on your own data.

## Rank thousands of candidates

```json
{"state": "User's question: how long does a visa take?",
 "questions": {"best": {"type": "rank",
   "instructions": "Does {candidate} contain information needed to answer the user's question?",
   "candidates": [{"key": "visa#3", "text": "Visas take two weeks.", "group": "Visa guide"},
                  {"key": "visa#4", "text": "Adults pay 60.", "group": "Visa guide"},
                  {"key": "tax#1", "text": "Pay your tax online.", "group": "Taxes"}],
   "label": "Passage", "list_title": "Passages", "top": 20}}}
```

1. **Screening.** The candidates are numbered in a list (`Passage 7: <text>`, under a `[<group>]` line; the lines of a
   text after its first are indented by two spaces, and a group name is put on one line, so neither can pass for an
   entry) and packed, in their order, into requests of `chunk` candidates (default 50; a group stays in one request
   when it fits). Each request's state is your state plus its list, and every candidate in it is one yes / no
   question, `{candidate}` in the instructions naming it. A request reads its state once and judges its candidates
   side by side, which makes their probabilities comparable; the paper found this gain levels off at about 50
   candidates per request. The requests go through the server's queue together, so they are batched: up to 256 at
   once (the 200 of 10,000 candidates at the default `chunk` all together), and at most half of `--max-requests`,
   counted over every rank request on the server together. They do not count against `--max-requests` themselves,
   so rank requests never make the server refuse another client's request.
2. **Final choice** (`top` >= 2, default 20): one choice question over the top candidates by P(yes), its options their
   names in the list. Its probabilities reorder them; the others keep their order. When one request held every
   candidate, the choice reads that request's state again: with `basal-serve --state-cache-gb N` the state is a cache
   hit and only the question is computed. Otherwise it reads your state with a list of only the shortlisted candidates.

| field | default | |
|---|---|---|
| `instructions` | (required) | the yes / no question; `{candidate}` names the candidate (`Passage 7`) |
| `candidates` | (required) | `{key: text}`, `[text, ...]` (keys `"0"`, `"1"`, ...) or `[{"key", "text", "group"}]`; at most 10,000 per request, all its rank questions together (`basal-serve --rank-max-candidates N`) |
| `label`, `list_title` | `Candidate`, none | how the list names its entries, and its heading line (non-empty strings; `list_title` may be null) |
| `chunk` | 50 | candidates per request; 0 = all in one request when it fits the model's context and the server's `--max-branches`, else 50 |
| `top` | 20 | the final choice's shortlist, at most the model's options per question; 0 = no choice |
| `choice_instructions` | `Which candidate is the best match?` | the final choice's question |
| `choice_context` | `auto` | `screen` (the screening state; needs one request), `shortlist`, or `auto` (screen when it can) |
| `order` | `state_first` | `candidates_first` puts the list before your state, so requests about the same candidates share a cached prefix (`--state-cache-gb`) across different states |
| `prior` | none | `{key: weight}` (or null): a candidate's score is P(yes) x weight (e.g. its page's probability) |
| `limit` | all | ranking entries returned |

The answer: `{"type": "rank", "ranking": [{"key", "score", "choice"?, "yes"?}, ...], "top": "<key>", "candidates": n,
"requests": n, "experimental": true}`, best first; `choice` on the shortlisted entries, `yes` (P(yes) before the prior)
when a prior is given. `usage` sums all requests (`usage.requests`). Other questions of the same request are answered
as usual over your state. Not available with media, `ask_if`, `coverage`, `max_error` or `evidence`.

In Python: `Basal(url, timeout=600).rank(state, "Does {candidate} ...?", candidates, top=20)` (`basal_sdk`); a large
ranking takes many engine calls, so give the client a timeout to match. `GET /health` counts each request of a rank
question as in flight, and `--log-decisions` logs each of them.

**Known limits (2.5).**

- **Latency is seconds to a minute per query, not the paper's 0.7-1.8 s** (measured there with a hosted decision model
  and many requests in parallel). basal-omni-1.0-max on one H100: a median of 24.1 s per MultiDoc2Dial turn and
  64.0 s per ConditionalQA question at 8 concurrent clients ([Measured results](#measured-results)).
- **Cost is one judgment per candidate.** basal-omni-1.0-max (`--mode fast`, one H100) made 78-135 judgments per
  second over 2k-15k-token states. A ConditionalQA question (652 guides, then the paragraphs of the top 3) took 932
  judgments on average: 14 requests of guide titles and one request of 279 paragraphs on average, plus the choice.
- **CPU time per request.** The server tokenizes the part a request's prompts share (template, state and list) once
  and each question's own tail after it, for the tokenizers of the basal models (Gemma 4, Qwen3.5, Bielik v3); with
  other tokenizers it tokenizes every prompt whole. One request of 300 passages over a 12,514-token state: 0.14 s of
  CPU instead of 5.77 s on one thread of an H100 server (0.13 s instead of 1.05 s with the tokenizer's threads); 0.08 s
  instead of 3.4 s on one thread of an Apple M4 Pro (0.52 s with the threads).

## basal-navigate

```bash
basal-navigate build docs/ -o tree.jsonl                  # Markdown, HTML, text, JSONL or PDF documents
basal-serve --model Remek/basal-omni-1.0-max --state-cache-gb 16 &
basal-navigate search tree.jsonl "How long does a visa take?" --url http://127.0.0.1:8000
```

```python
from basal.navigate import Navigator, Tree
from basal_sdk import Basal

nav = Navigator(Basal("http://127.0.0.1:8000", timeout=600), Tree.load("tree.jsonl"),
                levels=[{"keep": 2, "sure": 0.8}, {"keep": 10}], final={"top": 20})
for hit in nav.search("How long does a visa take?", k=5)["passages"]:
    print(hit["score"], hit["id"], hit["text"][:80])
```

For agents, `basal-serve --mcp on --mcp-tree tree.jsonl` (or `basal-mcp --tree tree.jsonl`) serves the same search as
the MCP tools `navigate` and `read_page` ([MCP.md](MCP.md#navigate-a-document-collection-30)).

At each level, one `rank` request (yes / no only) judges the candidates under the branches kept so far: the state is
the query and every candidate's description, the question for a page "Is the information needed to answer the user's
question on Page n?". The best branches within the level's budget are opened, the others pruned for this query. The
passages reached are judged in one shared context, grouped under their pages in reading order, and a final choice
reorders the top 20. The number of sequential requests grows with the depth of the tree, not with the size of the
corpus.

- **Budgets** (`levels`, one per depth; the last one repeats): `keep` (at most this many branches, default 10),
  `min_p` (only branches with at least this probability, always at least one), `sure` (only the top branch when its
  probability is at least this), `chunk` (candidates per request). A level that fits its budget needs no request.
- **Last stage** (`final`): `top` (default 20; 0 = no choice), `chunk` (default 0: one shared context when it fits),
  `multiply` (a passage's score times its nearest scored ancestor's score (page or section)), `choice_context`,
  `per_page` (passages per page by the page's rank: `[[3, 0], [10, 10], [30, 3]]` takes every passage of the top 3
  pages, the first 10 of pages 4-10 and the first 3 of pages 11-30).
- **`search(query, k, pin, extra)`**: `query` is a question, or a conversation (a list of `{"role", "text"}` turns; the
  last six are read and the questions ask about the agent's next reply). `pin`: node ids always kept at their level,
  also when a branch above them was pruned (e.g. the pages a conversation used recently and their help center).
  `extra`: passage ids added to the last stage, e.g. the top passages of a dense retriever, which recovers evidence
  that pruning lost.
- **Language**: English or Polish questions and labels, from the query (`lang` to set it); `wording` replaces the
  question of a kind (`{"page": "... {candidate} ...", "choice": "..."}`).
- The result: `{"passages": [{"id", "score", "choice"?, "text"}], "stages": [{"depth", "candidates", "kept",
  "requests", "ms"}], "latency_ms"}`. `basal-navigate search --queries q.jsonl` runs a file of queries (`{"id",
  "query" | "turns", "pin"?, "extra"?}` per line) and writes one JSON line per query.

### A calibrated cut-off: how many pages to open (3.0)

A fixed `keep` opens the same number of pages for every query: too many for an easy one, sometimes too few for a hard
one. `basal-navigate calibrate` fits, on your labelled queries, the score a branch needs at each level to be opened,
so that the page with the answer is opened with at least the probability you ask for:

```bash
basal-navigate calibrate tree.jsonl labels.jsonl --url http://127.0.0.1:8000 --coverage 0.9 -o cutoff.json
basal-navigate search tree.jsonl "How long does a visa take?" --levels @cutoff.json
```

- **Labels** (JSONL): `{"id"?, "query" | "turns", "pages": [page ids] | "passages": [passage ids]}` per line: the
  pages that hold the answer (a passage counts its page). It needs labelled queries of your own, like those the search
  will get: the guarantee is for queries drawn the same way, on this tree, with this model and these settings. A few
  hundred is a good start; the tool says how many a level needs.
- **Method**: the queries are split into FIT and CERT (`--cert-share`, 0.5; `--seed`). From the top, level by level,
  each FIT query whose answer can still be reached is searched down to that level, with the levels above it already
  cut, and the score of its answer's branch there is kept. With n scores and `alpha = (1 - coverage) / L` for the L
  levels down to the deepest answer page, the level's cut-off is the `floor((n + 1) * alpha)`-th smallest score
  (split conformal). A new query's answer branch then scores at least that with probability at least `1 - alpha`, so
  every level keeps it with probability at least `coverage` (a union bound: conservative). When `n < 1 / alpha - 1`
  that quantile does not exist, and the tool stops and says how many queries the level needs, rather than rounding.
  Each level searches its queries again from the top. If the server's scores have moved since the last pass (a warm
  `--state-cache-gb` server, see below), a level above can now prune an answer branch that sat at its cut-off. That
  query is then lost there, as a new one would be: the level is fitted on the others, and the report counts it
  (`lost`).
- **The levels it writes**: `{"min_p": <cut-off>, "keep": --max-keep}` for each level down to the answer pages (at
  least one branch, at most `--max-keep`, 50; the cap can only cost coverage, and CERT measures it with the cap), then
  `--levels` for the levels inside the pages (default `keep` 10).
- **The report**, also in the file: per level the n, alpha, cut-off and FIT queries lost; on CERT, the share of
  queries whose answer page was opened and the pages opened (mean, 90th percentile, max), and the same for the given
  `--levels`. On a stub tree of 30 pages (`tests/test_navcut.py`, 8 seeds of 160 synthetic queries) `--coverage 0.9`
  opened 2.4 pages on average with a CERT coverage of 0.92, where `keep` 10 opened 10.
- **`--levels @cutoff.json`** checks the file against the server: a cut-off fitted on another model (name or revision
  in `GET /v1/models`) stops the search unless `--force`, since its scores are that model's; another mode or noul
  temperature, another tree (its sha256) or other settings (`--style`, `--lang`, `--chunk`, `--order`) warn. `@FILE`
  may also hold a plain list of levels; a file saved on Windows (a BOM, UTF-16) is read as the tree is.

### The tree

A JSONL file, one node per line, children in reading order: `{"id", "parent" (null at the top), "kind" ("topic",
"page", "section", "passage" or your own), "text" (what the model reads: a description, a title, the passage), "title"
(optional: the heading its children are listed under), "path" (optional: a passage's heading path)}`. A node without
children is a passage. Trees need not be uniform: a long page may have sections while a short one holds its passages
directly.

`basal-navigate build` makes one from documents:

- pages are files (or JSONL lines `{"id"?, "title"?, "text" | "markdown" | "html", "group"?}`); a page reads as its
  title and top headings; passages are paragraphs, list items and table rows (HTML: `p`, `li`, `tr`, `dt`, `dd`,
  `pre`, `blockquote`) with their heading path; longer than `--max-chars` (2,000) they are split at sentence ends, and
  a sentence still longer is cut at whitespace (3.0.5); Markdown and text files with a BOM or in UTF-16 are read as
  such, and bytes that are not UTF-8 are named on stderr (3.0.5); a
  page's id is its path in its input without the suffix (`guide/install`), with the input's folder in front when two
  inputs give the same id (`docs1/index`, `docs2/index`); the `-o` file is never read as a document, and it is
  written whole or not at all (a build that fails or is interrupted leaves the tree that was there); a JSONL line that
  is not a JSON object stops the build with its file and line, as it stops `search` in the tree or in `--queries`;
- a PDF (3.0; `uv pip install 'basal-engine[pdf]'`: pypdf, pure Python, BSD-3-Clause) gives one page per PDF page with
  text: `manual/p12`, titled `manual (p. 12)`, its passages the page's paragraphs (split at sentence ends past
  `--max-chars`) under the heading path of the PDF's outline at that page; the page reads as its title, the outline
  headings that start on it and the start of its text. Pages without text (scanned: run OCR first) and pages pypdf
  cannot read are left out and counted on stderr. A character a broken font map gives that UTF-8 cannot hold (a lone
  surrogate) is read as U+FFFD (�). An encrypted PDF is read when it opens without a password. Without the extra, a
  PDF stops the build with the install line;
- a PDF is read in a separate process within limits, so a hostile file cannot take the build's memory or time: at
  most `--pdf-max-mb` (100) on disk, checked before it is opened, `--pdf-max-pages` (2,000) and `--pdf-seconds` (300,
  wall clock; the reader's CPU time too), 100,000 characters kept per page and 10 million per file, and 2 GB of
  memory for the reader on Linux (where the kernel enforces it). pypdf itself gives up a stream that decompresses past
  75 MB; that page is left out. A file beyond `--pdf-max-mb`, `--pdf-max-pages` or `--pdf-seconds` stops the build
  with that option to raise; one past the 10 million characters or the reader's memory stops it too, at a fixed limit
  that no option raises (split such a PDF);
- `--split-long N` adds a section per top heading under pages with more than N passages;
- `--group-dirs` makes folders (or JSONL `group`) topics above their pages, and a PDF the topic of its pages
  (`Document manual: <its top outline headings>`);
- `--clusters K [--max-children M]` groups the pages into K topics by k-means over TF-IDF vectors of their title and
  first passage, splitting a topic of more than M pages again; a topic reads as its most central titles and top terms.
  It needs `pip install 'basal-engine[navigate]'` (scikit-learn); in Python, `basal.navtree.cluster(texts, k, embed=fn)`
  takes your own embedding function. The default install needs nothing new.

Descriptions decide what can be found: a branch whose description does not show what it holds is pruned. Pruning is
for this query only, and a larger `keep` trades requests for recall.

### Very large collections (experimental)

By default each level goes out as one request, and basal-serve refuses a request with more than 10,000 `rank`
candidates (HTTP 422; `basal-serve --rank-max-candidates N` sets the limit). When a level of your tree can hold more
candidates than that, there are two ways:

- **One request per level:** raise the server's limit, e.g. `basal-serve ... --rank-max-candidates 50000`.
- **`--split-at N`** (experimental, off by default; `Navigator(..., split_at=N)` in Python): a level with more than N
  candidates goes out as several requests of at most N each, so the server keeps its limit (set N to the server's
  `--rank-max-candidates`). The requests are cut where the server's requests of `chunk` candidates end, so every
  candidate is judged in the same prompt as in one request, but the engine batches the requests differently, so
  **scores can differ slightly from a one-request run**. A level of at most N candidates sends the same single request
  as without the setting. The last stage, when it has a final choice (`top` above 0) or one shared context
  (`--final-chunk` 0), must still fit one request: lower `keep` or `--per-page` if it does not.

`--split-at` makes no search faster; what it gives is a large collection without refused requests at the server's
default limit.

```bash
basal-serve --model Remek/basal-omni-1.0-max --mode fast --state-cache-gb 16 &
basal-navigate search tree.jsonl --queries questions.jsonl --split-at 10000 \
  --levels '[{"keep": 100}, {"keep": 30}]' --per-page '[[3, 0], [10, 10], [30, 3]]' --multiply --top 5
```

Measured once, for 2.5, on Natural Questions (DAPR test, the first 100 questions; 2.68 million paragraphs of 108,626
pages under 1,000 k-means topics) with basal-omni-1.0-max (`--mode fast --state-cache-gb 16`, one H100 80 GB) and the
settings above: keep 100 topics, then 30 pages, then every passage of the top 3 pages, the first 10 of pages 4-10 and
the first 3 of pages 11-30 (213 passages on average), a choice over the top 5. The page level held 11,676 candidates
on average (9,760-14,159), so `--split-at 10000` sent it as two requests for 99 of the 100 questions.

| | one request per level, 1 client | `--split-at 10000`, 1 client | `--split-at 10000`, 8 clients |
|---|---|---|---|
| questions (failed) | 100 (0) | 81 (0), time limit | 100 (0) |
| median time per question | 51.4 s | 51.6 s | 403 s |
| wall time per question | 52.7 s | 53.2 s | 51.8 s |
| GPU memory peak (whole card) | 77.8 GB | 79.1 GB, after the 8-client run on the same server | 79.1 GB |

- **Same answers as one request per level, slightly different scores.** On the same questions, the first passage was
  the same for all 81 (1 client) and all 100 (8 clients) questions, and the top 10 were the same passages in the same
  order for all of them. 99% of the candidate scores matched to within 0.0001; the largest difference was 0.0012 at
  one client and 0.045 at 8 clients, where the engine batches requests of different searches together.
- **Memory:** at 8 concurrent clients the card reached 79.1 of its 80 GB (no request failed). 8 clients finished no
  sooner per question than one, so for headroom run one search at a time on an 80 GB card.

### Reusing states across queries (3.0)

With `basal-serve --state-cache-gb N`, a request whose state begins as a cached one computes only the rest. What a
search reuses from earlier searches:

- **`--order candidates_first` is required.** It puts each request's list before the query (the list, then `User's
  question: ...`), so a later request over the same list continues the cached one and computes only its query and
  questions. With the default `state_first` the query comes first and no state is shared between queries;
  `basal-navigate search` says so in one line when the server keeps its states on disk (`--state-cache-dir`). The
  order changes the prompts, so scores differ from `state_first`'s ([the measured results](#measured-results) of
  2.5 used `state_first`).
- **Across queries, the top level and identical frontiers.** The top level's list is the same for every query. A
  deeper level is the children of the branches kept above it, so its lists are the same only when another query kept
  the same branches; a level reached through other branches is computed. (A level's requests are packed 50 candidates
  at a time with a node's children together, so a request can also share the beginning of its list, such as a large
  page's first passages.)
- **The same query again** reads every state from the cache, while it holds them.
- **After a restart** `basal-serve --state-cache-dir DIR` reads the stored states back from disk
  ([SERVING.md](SERVING.md#the-state-caches-disk-tier-30)), with the answers they gave from memory. On an H100 that
  is no faster than computing them (below).
- **Scores can move slightly.** A search that reads cached states, from memory or disk, can give scores that differ
  from a cold run's, as before 3.0: the forwards over a cached state have other shapes than a cold one's. In the run
  below, the same 8 queries again kept their top 10 passages in the same order, with scores within 0.0024 of the cold
  run's from memory and 0.0051 from disk. After 8 other queries had filled the cache, scores moved by up to 0.036
  against a cold run: 4 of 8 queries swapped 1 or 2 of their top 10 passages, 1 of them its first. A branch near a
  level's cut-off (`keep`) can then be kept or pruned the other way.

Measured once, for 3.0, with basal-omni-1.0-mini (`--mode fast --state-cache-gb 40`, one H100 80 GB), on a tree of
this repository's docs (24 pages, 3,100 passages; the last stage read 977 to 1,709 passages in 24 to 42 requests),
two sets of 8 questions (Q and P) with `--order candidates_first`, one search at a time:

| | time for 8 searches | |
|---|---|---|
| Q, cold | 45.4 s | |
| Q again, same server (memory) | 25.8 s | 1.76x faster |
| Q again after a restart (`--state-cache-dir`: from disk) | 48.3 s | 0.94x (slower) |
| P, cold | 42.0 s | |
| P after Q (the top level and identical frontiers, memory) | 35.6 s | 1.18x faster |

- **Memory pays off, disk does not here.** A request's state (50 passages, a few thousand tokens) is a file of about
  100 MB; reading it back took longer than computing it. Writing the files cost nothing measurable (Q again: 25.9 s
  without the disk tier, 25.8 s with it).
- **The cache must hold a run.** With `--state-cache-gb 8` (about 77 such states, under a third of what 8 searches
  store) the same queries again were only 1.22x faster (40.2 s against 48.9 s cold).
- **States read back give the answers they gave from memory.** 24 such requests (6 lists, 4 queries each, one at a
  time so that every state was written) were byte-identical after a restart. In the search runs, a level's 24 to 42
  requests at once filled the disk tier's queue: 309 of 539 writes were dropped, and those states were computed again
  after the restart.

## Measured results

*Experimental*: measured once, for 2.5, with basal-omni-1.0-max (`--mode fast --state-cache-gb 16`, one H100). The
model was not trained on these datasets or these prompts; the datasets were used for evaluation only. Confidence
intervals are paired bootstrap 95% intervals (10,000 resamples of whole dialogues on MultiDoc2Dial, of questions on
ConditionalQA). The dense baseline is Qwen3-Embedding-8B over the same passages, with a task instruction. The paper's
numbers come from another model, corpus build and sample and are given for context only.

**basal-navigate**, each query against the whole corpus:

| dataset | metric | basal-navigate (choice over 20, default) | yes / no only (`top` 0) | dense | basal-navigate - dense | paper |
|---|---|---|---|---|---|---|
| MultiDoc2Dial validation: 1,003 turns of 150 dialogues (seed 0); 4 help centres, 413 pages, 4,110 passages | R@1 | **44.27** | 41.18 | 34.70 | +9.57 [5.71, 13.36] | 47.4 |
| | R@10 | 79.96 | 79.26 | 80.86 | -0.90 [-4.20, +2.28] | 83.6 |
| ConditionalQA dev: 271 questions with evidence; 652 guides, 56,123 paragraphs | Hit@1 | **63.47** | 64.94 | 44.28 | +19.19 [11.81, 26.94] | 69.7 |
| | R@10 | 66.56 | 70.30 | 55.94 | +10.62 [6.23, 15.00] | 71.9 |

- **The final choice helped on MultiDoc2Dial and hurt on ConditionalQA.** Against yes / no only: MultiDoc2Dial R@1
  +3.09 [0.93, 5.19]; ConditionalQA Hit@1 -1.48 [-5.17, +2.21] and R@10 -3.74 [-6.08, -1.37]. It stays on by default
  (`top` 20). To switch it off: `"top": 0` on a `rank` question, `final={"top": 0}` in `Navigator`,
  `basal-navigate search --top 0`.
- Settings. MultiDoc2Dial: the conversation's last six turns; keep 2 help centres (only the top one when its
  probability is at least 0.8), then 10 pages, plus the help centre of the most recently retrieved page and the two
  most recent pages (`levels=[{"keep": 2, "sure": 0.8}, {"keep": 10}]`, `pin`); every passage of those pages (121 on
  average) in one shared context. ConditionalQA: the question and the user's situation; the 652 guide titles and top
  headings in 14 requests of 50, keep 3 guides, then all their paragraphs (279 on average, 98-760) in one shared
  context.
- Speed at 8 concurrent clients: MultiDoc2Dial 1,003 turns in 3,147 s (median 24.1 s, 95th percentile 35.1 s per
  turn); ConditionalQA 271 questions in 2,233 s (median 64.0 s, 95th percentile 98.8 s per question).

**Choice context.** A second measurement, on fresh queries, compared what the final choice reads: `choice_context`
`shortlist` (your state plus only the shortlisted passages) at `top` 20 and at `top` 5, and the default `auto` at `top`
20 (here always the screening state, because every final stage fit one request). Each was compared with yes / no only,
all over the same screening of each query. Model and settings as above; MultiDoc2Dial validation: the next 150 dialogues
in the same seeded order (1,002 turns scored); ConditionalQA: 300 train questions with evidence.

| dataset | metric | yes / no only | shortlist, top 20 | shortlist, top 5 | auto, top 20 (default) |
|---|---|---|---|---|---|
| MultiDoc2Dial | R@1 | 39.52 | 42.02 (+2.50 [0.40, 4.53]) | 42.22 (+2.69 [0.30, 5.07]) | 41.22 (+1.70 [-0.31, 3.74]) |
| | R@10 | 72.65 | 75.45 | 72.65 | 74.65 |
| ConditionalQA | Hit@1 | 63.67 | 65.67 (+2.00 [-2.00, 6.00]) | 67.67 (+4.00 [-0.67, 8.33]) | 62.67 (-1.00 [-4.67, 3.00]) |
| | R@10 | 71.37 | 70.24 | 71.37 | 68.68 |

The default would change only for a gain with a confidence interval above zero on both datasets and an R@10 loss of at
most 1.0 point. Both shortlist settings gained on MultiDoc2Dial; on ConditionalQA their intervals include zero, so the
default stays `auto` with `top` 20. Dense (same queries): R@1 31.44, Hit@1 48.00. Median time of the final choice
request at 8 concurrent clients: MultiDoc2Dial 4.4 s (shortlist, top 20), 3.2 s (top 5), 7.3 s (auto); ConditionalQA
6.0 s, 3.7 s, 15.4 s. To choose over the shortlist: `"choice_context": "shortlist"` on a `rank` question,
`final={"choice_context": "shortlist"}` in `Navigator`, or `basal-navigate search --choice-context shortlist` (add
`--top 5` for the shorter list).

**`rank` over 1,000 candidates** (ConditionalQA, one pool per question: its evidence paragraphs plus paragraphs taken
alternately from the dense and the BM25 ranking, 1,000 in all, shuffled; one `rank` request each, 20 requests of 50
plus the final choice):

| order | Hit@1 | R@10 |
|---|---|---|
| BM25 | 24.72 | 32.92 |
| dense | 44.28 | 55.94 |
| `rank`, yes / no only (`top` 0) | 57.93 | 65.99 |
| `rank`, choice over the top 20 (default) | **65.31** | 69.19 |
| `rank`, choice over the top 255 | 62.36 | 57.81 |

Yes / no only against dense: Hit@1 +13.65 [6.64, 21.03]. The choice over 20 against yes / no only: Hit@1 +7.38 [1.48,
13.28], R@10 +3.20 [1.32, 5.22]. A `rank` request over 1,000 candidates took a median of 27.7 s at 4 concurrent
clients.

