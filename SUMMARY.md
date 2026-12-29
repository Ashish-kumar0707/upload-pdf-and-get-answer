# Project X: Document Q&A with Cited Answers (RAG) and a Retrieval Experiment

Interview-prep summary. It covers what was built, how each part works, the datasets, the experiment design, the results, the limits, and likely interview questions. **Section 1b is a glossary of every technical term used.** Read it first if any word is unfamiliar.

---

## 1. The one-paragraph pitch

A user uploads PDFs, DOCX or TXT files and asks questions. The system answers **only from those documents** and shows **where each claim came from** (file name, page, snippet). The second half of the project is an **experiment**. I built an evaluation harness that measures retrieval quality (hit rate and MRR) and used it to compare **fixed chunking, semantic chunking, and a cross-encoder reranker**, with and without each. The main finding is that **reranking gave the biggest gain**. **Semantic chunking's apparent advantage mostly disappeared once I controlled for chunk size**, and the best config was **250-token fixed chunks plus a reranker**.

---

## 1b. Glossary: every term used in this document

### Core RAG ideas
| Term | Plain-language meaning |
|---|---|
| **LLM** (large language model) | The AI model (here, a Claude model) that writes the final answer. It generates text but only knows what it was trained on, so it can't see your private documents unless you give them to it. |
| **RAG** (retrieval-augmented generation) | A pattern for making an LLM answer from your documents: first **retrieve** the relevant pieces of text, then paste them into the prompt and ask the LLM to **generate** an answer from them. It reduces made-up answers (hallucination) and lets you cite sources. |
| **Hallucination** | When an LLM states something confidently that isn't true or isn't in the source. RAG plus "answer only from the context" is meant to reduce this. |
| **Context / context window** | The text you put into the prompt. The window is the maximum amount of text a model can read at once. You can't paste a whole library, so you retrieve only the best pieces. |
| **Prompt** | The instructions plus context sent to the LLM. Here: "answer only from this context, cite as [N], otherwise say you don't know." |
| **Citation** | A pointer from a claim in the answer back to its source (file, page, snippet). |
| **Temperature** | A randomness setting. 0 means the model picks its most likely words, so answers are as repeatable as possible. |
| **Gateway (MLflow AI Gateway)** | A proxy that sits between the app and the LLM provider and exposes one OpenAI-style URL. The app talks to the gateway, and the gateway routes to the real model and handles credentials. |

### Text processing
| Term | Plain-language meaning |
|---|---|
| **Parsing** | Extracting plain text (and page numbers) from a PDF, DOCX or TXT file. |
| **Token** | The unit a model reads, roughly a word or a piece of a word (about 0.75 English words). "Chunk size 500 tokens" is roughly 375 words. I count tokens with `tiktoken` (`cl100k_base`). |
| **Chunk** | A piece of a document, small enough to retrieve and read precisely. The system searches over chunks, not whole documents. |
| **Chunking** | The process of cutting documents into chunks. |
| **Fixed chunking** | Cut every N tokens, regardless of content. |
| **Overlap** | Consecutive fixed chunks share some tokens (here 10%), so a sentence cut at a boundary still appears whole in one of them. |
| **Semantic chunking** | Cut where the meaning changes, detected by comparing how similar neighbouring sentences are. |
| **Percentile threshold** | "The 30th percentile of similarities" means the lowest 30% of adjacent-sentence similarity scores on that page. A boundary is placed at those weakest links between sentences. |
| **Character offset (`char_start`, `char_end`)** | The position of a chunk in the document text, counted in characters. I use these to check whether a retrieved chunk contains the evidence. |
| **Metadata / payload** | Extra data stored with each chunk (file name, page, offsets), used for citations. |
| **Ligature** | Two letters fused into one glyph in a PDF (for example "fi" in "specified"). It can make text matching fail because the character differs from the two letters you'd type. |

### Embeddings and search
| Term | Plain-language meaning |
|---|---|
| **Embedding** | A list of numbers (here 384) that represents the meaning of a piece of text. Texts with similar meaning get similar numbers. |
| **Embedding model** | The model that produces embeddings. I use `all-MiniLM-L6-v2`, a small model that runs locally on a laptop. |
| **Vector** | The list of numbers itself. |
| **Vector database** | A database built to find the stored vectors closest to a query vector quickly. I use **Qdrant**, in "local mode", which stores data in a folder with no separate server. |
| **Cosine similarity / cosine distance** | A score for how closely two vectors point in the same direction (1 = same meaning, near 0 = unrelated). It's the standard way to compare embeddings. |
| **Semantic search / dense retrieval** | Searching by meaning (embedding similarity) rather than exact words. It can match "vacation days" to "annual leave". |
| **Top-k** | Keep only the k best-scoring results (for example the top 10). |
| **Truncation** | The embedding model reads only its first ~256 word-pieces, so anything longer in a chunk is silently ignored. |
| **Collection** | Qdrant's name for a table of vectors. I made one per chunking strategy for the experiment. |

### Reranking
| Term | Plain-language meaning |
|---|---|
| **Bi-encoder** | The embedding approach: encode the question and each chunk **separately**, then compare. Fast, because chunk vectors are computed once in advance. |
| **Cross-encoder** | A model that reads the question and a chunk **together** and outputs a relevance score. More accurate, but must run per pair, so it's too slow to apply to everything. |
| **Reranker** | A second-stage model that reorders an initial result list (here a cross-encoder). |
| **Two-stage retrieval** | Stage 1: cheap and broad (vector search, 30 candidates). Stage 2: expensive and precise (rerank, keep the best). |
| **Candidates** | The 30 chunks that stage 1 passes to the reranker. |
| **Hybrid search (BM25 + vector)** | Combining meaning-based search with keyword search. *Not built yet.* |
| **BM25** | A classic keyword-ranking formula that scores documents by how often and how rarely the query's words appear in them. Good for exact terms such as error codes or section numbers. |
| **Reciprocal rank fusion (RRF)** | A simple way to merge two ranked lists by summing 1/(rank + constant) for each item. |

### Evaluation
| Term | Plain-language meaning |
|---|---|
| **Eval set / evaluation harness** | A fixed list of test questions with known correct sources, plus a program that runs the system on them and computes scores, so changes can be compared with numbers instead of impressions. |
| **Ground truth** | The known-correct answer location. Here, the evidence passage for each question. |
| **Evidence span** | The exact stretch of the document (as character positions) that answers the question. |
| **Hit / Hit rate @k (recall@k)** | A question is a "hit" if a correct chunk appears in the top k results. Hit@5 = share of questions that are hits within the top 5. |
| **MRR** (mean reciprocal rank) | For each question take 1 / (rank of the first correct chunk): rank 1 gives 1.0, rank 2 gives 0.5, rank 5 gives 0.2, not found gives 0. Average over all questions. Higher is better and ranking first counts most. |
| **Baseline** | The simplest version (fixed 500-token chunks, no reranker) that every improvement is compared against. |
| **Distractors** | Documents unrelated to a question that are also in the index, making retrieval harder and more realistic. |
| **Ablation / control experiment** | Changing one factor while holding the others fixed to find out what actually caused an effect. My size-matched fixed chunks were the control that showed chunk size, not semantic splitting, drove the gain. |
| **Confound / confounding variable** | A second factor that changes along with the one you're testing, so you can't tell which caused the result (chunk size changed together with chunking method). |
| **Saturation** | When a metric hits its maximum (such as 1.0) for most configs, so it can no longer tell them apart. Happened with the small synthetic corpus. |
| **Overfitting to the eval set** | Picking settings because they score well on the same questions you report on, so the score is optimistic. A held-out set avoids this. |
| **Held-out set** | Questions set aside and never used for tuning, used only for the final check. |
| **Synthetic data** | Data I made up (fictional PDFs) as opposed to real documents. |
| **Faithfulness** | Whether the generated answer is actually supported by the retrieved text. Not measured here. |

### Tools and infrastructure
| Term | Plain-language meaning |
|---|---|
| **PyMuPDF (`fitz`)** | Python library that reads PDFs page by page. |
| **sentence-transformers** | Python library that provides the embedding model and the cross-encoder. |
| **tiktoken** | OpenAI's tokenizer library, used here to count tokens. |
| **Streamlit** | Python framework for building a simple web UI. |
| **uuid5 (deterministic ID)** | An ID computed from fixed inputs, so the same input always gives the same ID. That makes re-ingesting a file overwrite its chunks rather than duplicate them. |
| **JSONL** | A text file with one JSON object per line. Used for the eval question files. |
| **CLI / SDK** | CLI = command-line interface (typing commands in a terminal). SDK = a software kit for calling a service from code. |

---

## 2. Architecture: how it works end to end

```
 Upload ──► Parse ──► Chunk ──► Embed ──► Vector DB (Qdrant)
                                              │
 Question ──► Embed ──► Vector search (top-N) ┘
                              │
                     [optional] Rerank (cross-encoder)
                              │
                       top-k chunks ──► LLM prompt ──► Answer with [1] [2] citations
                                                              │
                                              map [N] back to file / page / snippet
```

### Module by module (`pipeline/`)

| Module | What it does | Key details |
|---|---|---|
| `parser.py` | Turns a file into pages of text | PDF via PyMuPDF (one entry per real page), DOCX via python-docx (no page info, so whole doc = page 1), TXT. `doc_id` = md5 of the filename (first 12 chars), so the same filename gives the same ID. Every page records `char_start/char_end` offsets in the concatenated document text. |
| `chunker.py` | Splits pages into chunks | `FixedChunker` and `SemanticChunker` (see section 3). Every chunk carries `doc_id, filename, page, text, char_start, char_end, token_count`. Chunks never cross page boundaries, so page citations stay exact. |
| `embedder.py` | Text to vectors | Local `all-MiniLM-L6-v2` from sentence-transformers. 384 dimensions. Runs offline, with no API cost. |
| `store.py` | Vector database | Qdrant in **local embedded mode** (a folder on disk, no server). Cosine distance. The payload stores the chunk text and metadata so a search result is a full `Chunk`. |
| `retriever.py` | Query to chunks | Embeds the question and does a vector search for top-k (default 10). With `rerank=True` it fetches 30 candidates and reranks them. |
| `reranker.py` | Second-stage scoring | Cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, lazily loaded. Scores each (question, chunk) pair jointly and keeps the best top-k. |
| `generator.py` | Answer with citations | Sends numbered context blocks to an LLM through an OpenAI-compatible endpoint (an MLflow AI gateway routing to a Claude model; `LLM_MODEL = "project-x"`). `temperature=0`. The prompt says to answer **only** from the context, cite as `[N]`, and reply "I don't have enough information to answer this." when the answer isn't there. It then parses `[N]` from the answer and maps each back to the chunk's filename, page and a 200-character snippet. |

### Interfaces
- `app.py`: a Streamlit UI with sidebar upload and ingest, chat history, and an expandable "Sources" panel per answer.
- `main.py`: a CLI, `python main.py ingest <file>` and `python main.py query "<question>"`.

### Why these choices
- **Chunks are per page**, because citations need a page number and PDFs have real pages.
- **Deterministic chunk IDs** (uuid5 of doc, page and position): re-ingesting the same file overwrites instead of duplicating.
- **Local embeddings and local Qdrant**: no external dependencies for retrieval, so the experiment is cheap and reproducible. Only answer generation needs the LLM.
- **Citations by number**: the model cites `[N]`, and I resolve N to real metadata myself. The model never invents a filename or page. The weak point is that the model could cite the wrong number, so this checks that sources exist, not that they're relevant.

---

## 3. The chunking strategies

### Fixed chunking
Slide a window of `chunk_size` tokens (tiktoken `cl100k_base`) over each page with `overlap` tokens of overlap. Simple and predictable. It can cut through sentences and topics. Defaults are 500 tokens and 50 overlap.

### Semantic chunking (my implementation)
1. Split the page into sentences (regex on `. ! ?`), keeping character offsets.
2. Embed every sentence with the same MiniLM model.
3. Compute cosine similarity between **adjacent** sentences.
4. Start a new chunk where similarity falls below the page's **30th percentile**, but never split a chunk smaller than 100 tokens, and always split before exceeding the 500-token cap. A single sentence longer than the cap becomes its own chunk.
5. The chunk text is a raw slice of the page, so character offsets stay exact.

Trade-offs: it's more expensive (every sentence gets embedded; indexing was about 27s against about 4s for fixed on this corpus), and it depends on sentence splitting working well. PDFs have hard line breaks, tables and clause lists, which can break that assumption.

### Reranker (two-stage retrieval)
- A **bi-encoder** (the embedding model) embeds the query and documents separately. That's fast and scales to millions of chunks, but it's less precise.
- A **cross-encoder** reads the (query, chunk) pair together. That's far more accurate but too slow to run on everything.
- So: use the bi-encoder to get 30 candidates, then let the cross-encoder pick the best 10 (or fewer).
- Limit: reranking can't recover a chunk that the first stage missed. It only reorders the 30 candidates.

---

## 4. Evaluation design

### What's measured
- **Hit@k**: the fraction of questions where a correct chunk appears in the top k results (k = 1, 3, 5, 10).
- **MRR** (mean reciprocal rank): the average of 1/rank of the first correct chunk, so ranking first counts more than ranking fifth. A miss counts as 0.

### How "correct" is defined (the key design decision)
Each eval item is `{question, file, evidence}`, where `evidence` is a **verbatim passage** that answers the question. I locate that passage in the parsed document as a **character span**. A retrieved chunk is a hit if it comes from the same document and its `[char_start, char_end)` **overlaps** that span.

Why this matters: labelling by chunk ID breaks as soon as you change the chunker, because every strategy produces different chunks. Span-based labels are **independent of chunking**, so every config is judged against the same ground truth. That's what makes the comparison valid.

### Other design points
- The corpus is **all documents in `docs/`**, not just the one the question is about. Other documents act as distractors, so retrieval has to find the right document too.
- Each config gets its own Qdrant collection in a **separate `qdrant_eval/` folder**, so eval never touches the app's index.
- Indexes are built once per chunker and shared between the plain and rerank variants, so the only difference between those two configs is the reranker.
- Evidence strings are validated at load time. If one isn't found verbatim in the parsed PDF, the harness stops.
- I deliberately started with a **thin end-to-end slice, then the baseline eval, then variants one at a time**. Otherwise you can't tell what helped.

---

## 5. Datasets

### A. Synthetic set: 3 PDFs, 6 pages each (18 pages), 35 questions
Generated with PyMuPDF. Topics: a fictional **company employee handbook** (Nimbus Labs), a fictional **drone operator manual** (Aurora X200), and a fictional **coral reef restoration report**. Facts are invented, so the LLM can't answer from prior knowledge. One topic per page. Questions were written by me and reworded to avoid copying the source wording.

### B. Real-document set: 4 PDFs, 29 questions
| Document | Type | Pages |
|---|---|---|
| *Retrieval-Augmented Generation for LLMs: A Survey* (arXiv 2312.10997) | Research paper | 21 |
| NIST AI Risk Management Framework 1.0 (NIST AI 100-1) | Technical standard | 48 |
| India's Digital Personal Data Protection Act, 2023 | Legal text | 21 |
| AWS SQS Developer Guide | Product manual | 804 |

Questions were written from passages sampled at random from these documents. The text was read first and the verbatim evidence copied exactly. I chose sentences without ligature characters or odd hyphenation where possible. All 29 passed span validation.

### Corpus used at eval time
All 7 PDFs together (about 900 pages in total, dominated by the SQS guide). That gives 1,023 chunks at 500-token fixed chunking.

### Not obtained
GDPR (EUR-Lex blocks scripted downloads) and a company 10-K (not attempted). The Economic Survey PDF downloaded, but it was 740 pages with partly unextractable text, so I left it out.

---

## 6. Results

All numbers are from actual runs. Retrieval is deterministic, so there is no run-to-run variance. The uncertainty comes from the small number of questions.

### Round 1: four configs (500-token fixed vs semantic, with/without reranker)

**Real documents (29 questions)**

| config | chunks | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|---|
| fixed | 1023 | 0.207 | 0.448 | 0.552 | 0.690 | 0.340 |
| semantic | 2534 | 0.345 | 0.483 | 0.586 | 0.759 | 0.447 |
| fixed+rerank | 1023 | 0.483 | 0.724 | 0.759 | 0.862 | 0.605 |
| semantic+rerank | 2534 | 0.517 | 0.759 | 0.828 | 0.828 | 0.638 |

**Synthetic documents (35 questions)**

| config | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|
| fixed | 0.771 | 0.829 | 0.914 | 0.914 | 0.820 |
| semantic | 0.686 | 0.829 | 0.886 | 0.943 | 0.769 |
| fixed+rerank | 0.914 | 0.943 | 0.971 | 0.971 | 0.934 |
| semantic+rerank | 0.886 | 1.000 | 1.000 | 1.000 | 0.943 |

Round 1 looked like "semantic helps, reranker helps more." But semantic chunks averaged **139 tokens** and fixed chunks **338**, so chunking method and chunk size were changing together.

### Round 2: controlling for chunk size (sweep)

| chunker | avg tokens | real MRR (no rerank) | real MRR (+rerank) | synth MRR (+rerank) |
|---|---|---|---|---|
| fixed-500 (original default) | 338 | 0.340 | 0.605 | 0.934 |
| fixed-250 | 193 | 0.530 | **0.776** | 0.936 |
| fixed-150 | 129 | 0.514 | 0.711 | 0.938 |
| semantic p30 | 139 | 0.447 | 0.638 | 0.943 |
| semantic p50 (best semantic on real) | 125 | 0.509 | 0.649 | 0.957 |
| semantic p15 | 162 | 0.414 | 0.603 | 0.971 |
| semantic p30, min 200 | 195 | 0.467 | 0.630 | 0.891 |

Best overall on real documents: **fixed-250 + reranker**: hit@1 0.655, hit@3 0.897, hit@5 0.931, hit@10 0.966, MRR 0.776.

### Conclusions
1. **The reranker helps everywhere.** On real documents with 500-token fixed chunks, MRR rises from 0.34 to 0.61, and hit@1 goes from 0.21 to 0.48.
2. **Smaller chunks beat 500-token chunks.** Going from 500 to 250 tokens roughly doubled hit@1 on the real set (0.21 to 0.45) before reranking.
3. **Semantic chunking's gain was mostly chunk size.** Size-matched fixed chunks (150 and 250 tokens) beat every semantic variant I tried on the real documents. My hypothesis is that PDF structure (hard line breaks, tables, clause lists) makes sentence boundaries noisy. I didn't test that.
4. **Synthetic results are saturated.** Pages there are about 300 tokens and the questions are easier, so differences between configs are small. The real set is the more informative one.

---

## 7. Honest limitations (say these first in an interview)

- **Small eval:** 29 real questions means one question is 3.4 points. Gaps between small variants (for example fixed-150 vs fixed-250 vs semantic p50) are within a question or two and shouldn't be trusted. The reranker and chunk-size effects are large enough to trust.
- **I wrote the eval questions, and I wrote them with the passage in view**, so they may share vocabulary with the source more than real user questions do. The real set was written from the text, not by independent annotators.
- **I chose fixed-250 by looking at the same 64 questions I report on.** That's tuning on the test set. A held-out set would be needed to confirm.
- **Retrieval-only metric.** I measured whether the right chunk was retrieved, **not** whether the final answer is correct or faithful. Answer quality needs a separate eval (faithfulness, answer correctness, citation precision).
- **Embedding truncation:** MiniLM truncates at about 256 word pieces, so a 500-token chunk is partly cut off before embedding. That's one likely reason large chunks did badly.
- **Reranker candidate pool:** 30 chunks. Hit@10 with the reranker can't exceed what the vector search finds in its top 30.
- **Citations show what was retrieved, not proof the answer is supported.** The model could cite a chunk that doesn't back the claim.
- **App defaults not updated:** the Streamlit app and CLI still use 500-token fixed chunking and no reranker. The best config is only in the harness.
- **Hybrid search (BM25 + vector) is not built.**
- **Answer generation was untested at the end:** the LLM gateway's upstream Claude authentication was failing (`auth_unavailable`), so I couldn't run the generation step or the LLM-based eval generator. Retrieval and the eval don't use the LLM.

---

## 8. Things that went wrong and what they taught me (good interview stories)

- **Qdrant local mode allows only one process.** Two Streamlit instances held the folder lock, so the eval crashed. Fix: give the eval its own `qdrant_eval/` folder. This also keeps eval data out of the app's index.
- **Chunk-ID labels would have made the comparison unfair**, which is why ground truth is a character span.
- **Confounded comparison:** my first result said semantic chunking helped. A control (fixed chunks of the same size) showed it was mostly chunk size. This is the most important lesson: change one variable at a time.
- **PDF text quirks:** ligatures (the "fi" in "specified" becomes one character) and hyphenated line breaks mean verbatim evidence can fail to match. I compared on whitespace-normalised, lowercased text and chose evidence sentences that avoided ligatures.
- **Synthetic data saturates:** with 18 chunks in total, hit@5 and above were all 1.0, which told me nothing, so I added real documents and distractors.

---

## 9. How to run

```bash
cd project-x && source venv/bin/activate
streamlit run app.py                     # web UI
python main.py ingest docs/some.pdf      # CLI ingest
python main.py query "your question"     # CLI query
python -m eval.run_eval eval/eval_set.jsonl eval/eval_real.jsonl   # compare configs
python -m eval.run_eval eval/eval_real.jsonl --configs fixed-250,fixed-250+rerank
```

Needs: an OpenAI-compatible LLM endpoint (`OPENAI_BASE_URL`, `OPENAI_API_KEY` in `.env`) for answer generation only. Embeddings and reranking are local.

### File map
```
app.py, main.py            UI and CLI
config.py                  all tunables (chunk size, top-k, models, semantic and rerank settings)
pipeline/                  parser, chunker, embedder, store, retriever, reranker, generator
eval/run_eval.py           harness (configs, indexes, hit@k and MRR)
eval/spans.py              locate evidence as a character span
eval/generate_eval_set.py  LLM-based question generator (written, not run: gateway auth failed)
eval/eval_set.jsonl        35 synthetic questions
eval/eval_real.jsonl       29 real-document questions
docs/                      the 7 PDFs
```

---

## 10. Likely interview questions and answers

**Q: Why chunk documents at all?**
Embedding models have input limits, and one vector per whole document blurs many topics. Smaller units retrieve precisely and fit in the LLM's context. The trade-off is that too-small chunks lose context and too-large ones dilute meaning (and here also get truncated by the embedding model).

**Q: Fixed vs semantic chunking?**
Fixed is simple, fast and predictable but ignores structure. Semantic splits where meaning shifts, using embedding similarity between neighbouring sentences, but it costs more and depends on clean sentence boundaries. In my tests semantic looked better until I matched chunk size. Size-matched fixed chunks beat it on PDFs, so for this data the extra complexity didn't pay.

**Q: What does a reranker do and why not use it for everything?**
A cross-encoder scores query and passage together, so it's more accurate than comparing two independent vectors. It's too slow to run over the whole corpus, so I use vector search for 30 candidates and rerank only those. It improved every metric, with the largest gain at hit@1.

**Q: Why did you evaluate retrieval separately from generation?**
If retrieval misses the passage, the generator can't answer correctly however good the model is, so retrieval is a cheap, deterministic ceiling. It also needs no LLM calls. Answer-level evaluation (faithfulness, correctness) is a separate step I haven't done.

**Q: How did you make the evaluation fair across chunkers?**
By labelling ground truth as a character span in the source document and counting a chunk as a hit if it overlaps that span. That doesn't depend on chunk boundaries or IDs. I also built each index once per chunker, so plain-vs-rerank differs only by the reranker, and used the whole folder as the corpus so distractor documents are present.

**Q: What are hit rate and MRR, and when do they disagree?**
Hit@k asks "is a correct chunk anywhere in the top k?" MRR also rewards ranking it higher. They can disagree when a config gets more hits at k=10 but ranks them lower, which matters if only the top few chunks go into the prompt. In round 1, fixed+rerank beat semantic+rerank at hit@10 (0.862 vs 0.828) but lost on MRR (0.605 vs 0.638).

**Q: How do you know your results are reliable?**
Partly I don't, and I say so. Retrieval is deterministic, but there are only 29 real questions, so small gaps are noise. The big effects (reranker, 250 vs 500 tokens) are large relative to that. I tuned on the same questions I report on, so the next step is a held-out set.

**Q: What would you do next?**
(1) Hybrid search: BM25 plus vector, fused with reciprocal rank fusion, because lexical matching helps with exact terms such as section numbers and error codes. (2) A larger, independently written question set with a held-out split. (3) End-to-end answer evaluation: faithfulness, answer correctness and citation precision. (4) Apply the winning config (250 tokens + reranker) to the app. (5) Try a larger embedding model with a longer context, which would also remove the 256-token truncation.

**Q: How do citations work and what can go wrong?**
Context chunks are numbered in the prompt, the model cites `[N]`, and I parse those numbers and map them to the chunk's filename, page and snippet. That guarantees a citation points to a real retrieved chunk. It doesn't guarantee the chunk supports the claim, so a citation-precision check would be a next step.

**Q: How would this scale to millions of documents?**
Swap embedded Qdrant for a Qdrant server or a managed vector DB, batch and parallelise embedding and ingestion, keep reranking limited to a small candidate set, add metadata filters (per user or per document), and cache query embeddings. Page-level metadata would carry over unchanged.

**Q: What would change with scanned PDFs or tables?**
Scanned PDFs have no extractable text, so you need OCR in the parser. Tables are split badly by both chunkers (the RAG survey I used notes the same problem), so table-aware parsing or converting tables to structured text is needed.
