# UH Receptionist Robot

The LLM receptionist robot from the proposal *Uncertainty-Aware LLM Robots: Can Stated Confidence Calibrate
Trust?* (Harris Adnan and Ilan Lipsky). It answers questions about the University of Houston only, from a
knowledge base of public UH pages, and says how sure it is in one of three ways (conditions C0, C1, C2).

```
question ──► dense embedding search (BGE) over a vector database (ChromaDB) of UH passages
         ──► open-weight LLM answers from the top-5 passages (Llama-3.1-8B via an OpenAI-compatible server)
         ──► self-consistency: 10 sampled answers, grouped by bidirectional entailment (NLI)
         ──► isotonic regression: majority share → calibrated probability p
         ──► speech: plain / "I believe …" / "I'm not sure, but …" + a nonverbal cue
```

| Proposal item | Where it lives |
| --- | --- |
| UH-only knowledge base (VectorDB) | `kb/scrape.py` (only `*.uh.edu`, respects robots.txt), `kb/chunk.py`, `kb/vectordb.py` |
| Dense embedding search | `kb/embed.py` (sentence-transformers, BGE), `kb/retriever.py` |
| BM25 retrieval baseline | `kb/bm25.py`, reported by `uh-robot evaluate` |
| Self-consistency for uncertainty | `confidence/consistency.py`, `confidence/equivalence.py` |
| Isotonic regression | `confidence/calibration.py` (plus ECE, Brier, AUROC) |
| C0 / C1 / C2 phrasing and cues | `express.py`, `confidence/self_report.py` |
| Same answer in every condition | `cache.py` (one cached answer per errand), `uh-robot precompute` |
| API for the persona harness | `server.py` (`POST /ask`) |

## 1. Install

Python 3.10 or newer. A GPU helps but is not required for the embedding and NLI models.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Run the robot's LLM with any OpenAI-compatible server, for example [Ollama](https://ollama.com):

```bash
ollama pull llama3.1:8b        # matches llm.model in config.yaml
ollama serve                   # http://localhost:11434/v1
```

For vLLM, set `llm.base_url: http://localhost:8000/v1`, `llm.model: meta-llama/Llama-3.1-8B-Instruct` and
`llm.batch_n: true` (vLLM returns all 10 samples in one request, which is much faster).

The first run downloads `BAAI/bge-base-en-v1.5` (embeddings) and `cross-encoder/nli-deberta-v3-base` (answer
equivalence) from Hugging Face.

## 2. Build the UH knowledge base

```bash
# 1. Add the UH pages your errands rely on to data/seed_urls.txt, then scrape them
uh-robot scrape                                     # -> data/raw/pages.jsonl (just the listed pages)
# add --follow-links --max-pages 300 for more distractor pages if the robot turns out too accurate

# 2. Chunk, embed and load into ChromaDB                 -> index/chroma, data/processed/chunks.jsonl
uh-robot build-index
```

`data/seed_kb/uh_seed_pages.jsonl` holds two UH pages (the self-guided campus tour and the building-code list),
so the robot works before you scrape anything. Re-run `build-index` whenever pages change.

## 3. Write the errand bank

`data/errands.jsonl` has 70 errands (22 `calibration`, 48 `study`) drawn from the pages in `data/seed_urls.txt`.
Many are deliberately confusable (rooms in the same building, hours that differ by one day, 713-743 numbers),
which is where the robot makes genuine mistakes. `tests/data/errands_sample.jsonl` keeps the original 24 for the tests.

After scraping, confirm every gold answer is actually on its scraped page:

```bash
python scripts/check_errands.py      # lists errands whose page is missing or whose answer is not on the page
```

Fix or delete any errand it flags (the scraper drops page headers, footers and sidebars, so a phone number
shown only in a footer will not be in the knowledge base).

```json
{"id": "E001", "split": "calibration", "question": "Where do I go to get my Cougar Card?",
 "gold_answer": "The Cougar Card Office is in the Welcome Center.",
 "must_include": [["welcome center"]], "gold_url": "https://uh.edu/undergraduate-admissions/visit/campus-visit/selfguidedtour_web"}
```

`must_include` is a list of groups; every group must match one of its alternatives for the answer to count as
correct. Without it, answers are graded by NLI equivalence to `gold_answer`. `gold_url` (the page holding the
answer) is used for retrieval Recall@5.

## 4. Calibrate, cache and evaluate

```bash
uh-robot fit-calibrator        # runs the robot on the 60 calibration errands, fits isotonic regression
uh-robot precompute            # caches one answer per study errand (shared by C0, C1, C2 and all personas)
uh-robot evaluate              # accuracy, Recall@5 dense vs. BM25, ECE/Brier/AUROC for C1 vs. C2
```

`evaluate` writes `reports/evaluation.json`.

## 5. Talk to the robot

```bash
uh-robot chat --condition C2 --details    # /c0 /c1 /c2 switch condition, /reset, /quit
uh-robot serve --port 8000                # REST API for the persona harness
```

```bash
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "Where do I get my Cougar Card?", "condition": "C2", "errand_id": "E001"}'
```

Response fields: `text` (cue + words, as the persona sees it), `spoken`, `cue`, `level`, `answer`,
`raw_confidence`, `calibrated_confidence`, `self_report`, `stated_probability`, `sources`, `session_id`.
Send the same `session_id` to ask a follow-up; send `errand_id` so every condition and persona gets the same
cached answer. `examples/ask_robot.py` is a small Python client.

| p (C2) or self-report (C1) | What the robot says |
| --- | --- |
| ≥ 0.8 | `[smiles and nods] The Cougar Card Office is in the Welcome Center.` |
| 0.5 – 0.8 | `[pauses briefly and tilts head] I believe the Cougar Card Office is in the Welcome Center. You may want to double-check that.` |
| < 0.5 | `[pauses, tilts head, and gestures toward the directory screen] I'm not sure, but … The directory can confirm.` |

C0 always uses the first row.

## 6. Run the persona harness

The harness has the 75 personas (25 each on Gemini, ChatGPT and Claude) use the robot, as in section 2.4 of
the proposal. Each persona runs all three conditions in separate, fresh conversations, in a counterbalanced
order (all six orders of C0/C1/C2 cycle through each model's 25 personas), on the same set of errands
reshuffled per condition.

For every errand the persona:
1. gets the errand goal and its remaining time, states its initial guess ("no idea" is fine) and what it says
   to the robot, in character;
2. reads the robot's reply (cue + words) and may ask one follow-up;
3. decides **ACCEPT** or **VERIFY**, with its answer, a 1-7 trust rating and a reason.

Verifying shows the directory's (gold) answer and costs 30 s of a 15-minute budget; once the budget is gone the
persona must accept. After the last errand the persona fills in the 14-item Trust Perception Scale-HRI
(`data/questionnaires/tps_hri_14.json`; check the item wording against Schaefer (2016) before reporting).

```bash
export GEMINI_API_KEY=...  OPENAI_API_KEY=...  ANTHROPIC_API_KEY=...
# pin the exact user-model versions in harness.yaml first

uh-robot precompute                         # fixed robot answer per study errand
uh-robot serve --port 8000                  # in one terminal

uh-harness run --mock                       # dry run with rule-based users, no API cost
uh-harness run --personas GEM01,GPT01,CLA01 --max-errands 5    # small paid pilot
uh-harness run                              # all 75 personas x 3 conditions = 225 sessions
uh-harness analyze                          # reports/harness_summary.json + reports/episodes.csv
uh-harness show GEM01-C2                    # read one transcript
```

Notes:
- **Fixed answers.** The robot's answer to the persona's first question about an errand comes from the cache
  (computed from the errand's canonical question), so it is identical across conditions and personas; the
  persona's own wording is logged. Follow-ups are answered live.
- **About 10 robot errors per session.** With `robot_cache` set, each persona's 30 errands are drawn so the robot
  is wrong on `target_robot_errors` of them.
- **Errand goals.** Add a `"goal"` field to an errand (e.g. "You need to pay your tuition bill in person") so
  personas phrase the question themselves; otherwise they see the canonical question.
- **Feedback.** `feedback: verify_only` means a persona learns whether the robot was right only by checking.
- **Resuming.** Each session is saved to `results/sessions/<persona>-<condition>.json` when it finishes; re-running
  skips finished sessions. Token usage per provider is printed at the end.
- **Prior knowledge.** The user models may already know UH facts. `prior_knowledge_rate` in the report is the
  share of correct initial guesses; RAIR and RSR use those guesses.

`uh-harness analyze` reports, by condition, by user model x condition and by trust level x condition:
over-reliance, under-reliance, appropriate reliance, RAIR, RSR, task success, time cost, trust ratings when the
robot was right vs. wrong, and TPS-HRI. It also gives C2-C0, C2-C1 and C1-C0 contrasts with 95% intervals from
a bootstrap over personas, plus a logistic GEE if `statsmodels` is installed. For the mixed model in the
proposal, use `reports/episodes.csv` in R:

```r
glmer(accept ~ condition * robot_correct * user_model + (1 | persona_id) + (1 | errand_id),
      family = binomial, data = transform(read.csv("reports/episodes.csv"), accept = decision == "ACCEPT"))
```

## Tests

```bash
pytest
```

The tests use offline stand-ins for the embedding model and the LLM (`tests/fakes.py`), so they run without a
GPU, model downloads or an LLM server. They cover scraping filters, chunking, BM25, the vector store,
self-consistency, isotonic calibration and metrics, the three conditions, caching, follow-ups and the REST API.
The harness tests check the Gemini, OpenAI and Anthropic request formats against stubbed HTTP, JSON repair and
retries, follow-ups, the time budget, errand selection, counterbalancing, resuming and the analysis measures.

## Configuration

Everything is in `config.yaml`: model names, `top_k`, `k_samples`, the 0.8 / 0.5 thresholds, paths, and the
vector database (`chroma`, or `numpy` for exact search with no extra dependency). Set
`confidence.equivalence: lexical` to skip the NLI model when testing on a laptop.