# 04 · Embeddings, Vector Search, RAG — Internals and Trade-offs

Conduit's core (Phases 1–3, 8). RAG is the most common AI-engineering job and the most commonly done badly. This doc goes inside each component: how embedding models are trained and why that shapes their failure modes, how ANN indexes actually walk memory, why BM25 still matters, and how to debug a RAG system stage by stage.

> Specific library defaults, limits and versions are marked **[verify]**. The algorithms are stable; the knobs move.

---

## 1. Why RAG exists (and what it can't fix)

The model's weights are a lossy, frozen compression of public data [AI-02 §4]. You need private, current, permissioned knowledge with provenance. Options:

| Option | Mechanism | Wins | Loses |
| --- | --- | --- | --- |
| Long context ("stuff it all") | Put the corpus in the prompt | No retrieval errors; simple | Cost ∝ corpus size *per call*; context rot; no ACLs; corpus must fit |
| Fine-tune on docs | Bake facts into weights | No retrieval latency | Unreliable recall of facts, no citations, stale on update, can't delete a doc (GDPR!), per-tenant impossible |
| **RAG** | Search → put top-k in context → generate | Fresh, permissioned, citable, deletable | Quality capped by retrieval; more moving parts |
| Agentic RAG | Search as a tool, iterative | Multi-hop, self-correcting queries | Latency, cost, harder evals |

The ceiling principle: **the generator can't use what the retriever didn't return, and can be distracted by what it did return.** Every RAG bug is either a retrieval bug (wrong/missing chunks) or a generation bug (bad use of right chunks). The whole debugging method (§13) is about telling them apart.

Long context did not kill RAG: at enterprise scale (GBs of docs) you still need selection, and selection with ACLs and citations is RAG. For small, stable corpora (< ~100k tokens, single tenant), "stuff + prompt caching" is a legitimate competitor — benchmark it before building a pipeline.

---

## 2. Embedding models: how they're trained, and why that matters to you

### 2.1 The architecture

A text embedding model is usually a transformer **encoder** (BERT-family) or a decoder LLM adapted for embeddings. Text → tokens → contextual token vectors → **pooling** into one vector:

- **CLS pooling:** take the special first token's vector.
- **Mean pooling:** average all token vectors (masking padding).
- **Last-token pooling:** for decoder-based embedders (the last token has attended to everything).

Then often L2-normalize. Pooling squeezes a whole passage into one point — the root cause of most bi-encoder failures (§2.4).

### 2.2 Contrastive training (InfoNCE)

Training data: pairs (query, relevant passage) — from search logs, Q&A sites, title/body pairs, NLI data, synthetic LLM-generated queries.

For a batch of B pairs, each query q_i has one positive p_i; the other B−1 passages in the batch serve as **in-batch negatives**. Loss per query:

```
L_i = −log [ exp(sim(q_i, p_i)/τ) / Σ_j exp(sim(q_i, p_j)/τ) ]
```

`sim` is cosine similarity; τ (temperature, typically ~0.01–0.05) sharpens the softmax. Read it as **a B-way classification: "which passage is mine?"** Consequences:

- **Bigger batches = more negatives = better models.** That's why embedding training uses huge batches and tricks to fake them (gradient caching, memory banks). It's also why you can't easily train a good one yourself; you *fine-tune* one (§2.6).
- **Hard negatives:** random in-batch negatives are too easy ("printer drivers" vs "parental leave"). Good models add **mined hard negatives** — passages that BM25 or an earlier model ranked high but are not relevant. Hard negatives teach fine distinctions ("VPN on macOS" vs "VPN on Windows").
- **False negatives:** a "negative" that's actually relevant (duplicate FAQ) gets pushed away — a known source of noise; good pipelines filter them with a cross-encoder.
- **The geometry is trained for ranking, not for absolute scores.** The loss only cares that the positive beats the negatives. So a cosine of 0.78 has no universal meaning — it depends on model, domain and query length.

**Practical consequence:** never hardcode "relevant if cosine > 0.8". Use ranks, or calibrate a threshold per model on your eval set, and recalibrate when you switch models.

### 2.3 Geometry pathologies

- **Anisotropy:** embeddings occupy a narrow cone of the space, so *all* pairs have fairly high cosine (e.g. everything between 0.6 and 0.9). Spread between relevant and irrelevant is small → thresholds fragile. Contrastive training reduces but doesn't remove this.
- **Hubness:** in high dimensions some points become nearest neighbors of disproportionately many queries (often generic/boilerplate chunks: "For more information, contact IT"). Symptom: the same 3 chunks show up for unrelated queries. Fix: clean boilerplate at ingestion (§7.2), dedupe, and inspect "most retrieved chunks" in your debugger.
- **Length mismatch:** short queries vs long passages land in different regions — why asymmetric models use query/document prefixes or task types (`RETRIEVAL_QUERY` vs `RETRIEVAL_DOCUMENT` in Gemini). **Using the wrong one silently lowers recall** [verify per model].

### 2.4 What a single vector can't represent (bi-encoder limits)

- **Exact identifiers:** `ERR-4512` vs `ERR-4521` tokenize into similar sub-pieces and embed nearly identically. Lexical search handles this; embeddings don't.
- **Negation and quantifiers:** "devices that are *not* encrypted" ≈ "encrypted devices".
- **Numbers, dates, ranges:** "orders over $500 in March" — a vector can't do arithmetic or filtering. Use SQL / metadata filters.
- **Multiple topics in one chunk:** the pooled vector is an average; a chunk covering VPN *and* printers sits between both and wins neither query strongly.
- **Domain jargon unseen in training:** internal product codenames mean nothing to the model.

These are not bugs to tune away — they're why hybrid search (§5), metadata filters, and text-to-SQL (§7.5) exist.

### 2.5 Matryoshka Representation Learning (MRL)

Normal training only optimizes the full d-dim vector. MRL (Kusupati et al., 2022) sums the contrastive loss over **nested prefixes**: `L = Σ_{m ∈ {64,128,…,d}} L_InfoNCE(first m dims)`. The model learns to pack the most important information in the first dimensions, coarse-to-fine.

Use: store 768 dims instead of 3072 (4× smaller index, faster distance math), small recall loss. **Re-normalize after truncating** (a prefix of a unit vector isn't unit length). Also enables **funnel search**: ANN on short prefixes, re-score candidates with full vectors. pgvector's HNSW dimension limit makes MRL directly relevant to Conduit (§4.4).

### 2.6 The retriever family tree

| Type | Representation | Scoring | Strength | Cost |
| --- | --- | --- | --- | --- |
| BM25 | Sparse term counts | Lexical overlap with IDF | Exact terms, IDs, zero training | Vocabulary mismatch ("laptop" vs "notebook") |
| **Bi-encoder** (dense) | 1 vector per text | Dot/cosine | Semantics, paraphrase | Misses exact terms; 1-vector bottleneck |
| Learned sparse (SPLADE) | Vocab-sized sparse weights from an MLM head, with **term expansion** (doc about "laptop" also gets weight on "notebook") | Sparse dot product over inverted index | Lexical precision + some semantics; inverted-index infra | Model inference at index + query time; bigger index than BM25 |
| **Late interaction** (ColBERT) | 1 vector **per token** | **MaxSim**: for each query token, max similarity over doc tokens; sum | Fine-grained matching; much closer to cross-encoder quality | Storage ×(tokens per chunk) — 100s of vectors per chunk; needs compression (ColBERTv2 residuals, PLAID engine) |
| **Cross-encoder** (reranker) | No stored representation; reads (q, d) jointly | Full attention between q and d tokens → one score | Best accuracy | O(candidates) forward passes per query; can't index |

The design pattern that falls out: **cheap, recall-oriented first stage (BM25 + dense) → expensive, precision-oriented second stage (cross-encoder)**. Same shape as every search engine since the 2000s.

**Fine-tuning an embedder** (when your domain has jargon and you have ~1k+ (query, positive) pairs, possibly synthetic): sentence-transformers with `MultipleNegativesRankingLoss` (= InfoNCE with in-batch negatives) + mined hard negatives. Evaluate on held-out *queries* — overfitting to your synthetic query style is the classic failure. Usually do this only after hybrid + rerank plateau.

### 2.7 Choosing a model

MTEB is a filter, not an answer: benchmark tasks differ from your corpus, and leaderboard models may have trained on benchmark-adjacent data. Decide on your labeled set (§10) with: recall@k, latency per batch, $ per 1M tokens, max input length (chunks longer than it are **silently truncated** — a classic bug), dims/MRL support, multilingual ability, and data residency (self-host option).

---

## 3. Approximate nearest neighbor search — inside the indexes

Exact kNN: compute distance to all N vectors, O(N·d). At N = 1M, d = 768 that's ~768M multiply-adds per query — fine on a GPU, borderline at high QPS on CPU. ANN trades a bit of recall for sublinear search. **Recall@k of the ANN index vs exact search** is its own metric, distinct from retrieval quality — measure both.

### 3.1 HNSW (Hierarchical Navigable Small World) — Malkov & Yashunin, 2016/2018

**Intuition:** a skip list made of proximity graphs. Top layers: few nodes, long-range links (highways). Bottom layer (0): all nodes, short-range links (local streets). Search drives the highway to the right neighborhood, then walks local streets.

**Layer assignment.** Each inserted node gets a max level `l = floor(−ln(U) · mL)` with U ~ Uniform(0,1) and `mL = 1/ln(M)`. This gives an exponentially decaying number of nodes per level — like skip-list coin flips — so expected levels ≈ log_M(N).

**Search (query q, want k results):**
1. Start at the global **entry point** (the node on the top level).
2. On each upper layer: **greedy search with beam width 1** — repeatedly move to whichever neighbor is closer to q, until no neighbor improves. That node becomes the entry point for the next layer down.
3. On layer 0: **beam search with width `ef_search`** — maintain a candidate min-heap and a result max-heap of size ef; expand the closest unexpanded candidate, push its unvisited neighbors; stop when the closest candidate is farther than the worst result.
4. Return the best k of the ef results. (ef ≥ k always; ef is the recall/latency knob.)

**Insert (node x at level l):**
1. Greedy-descend from the top to level l+1 (beam 1).
2. For each level from min(l, top) down to 0: beam search with width **`ef_construction`** to find candidate neighbors.
3. **Select M neighbors with the heuristic**: iterate candidates closest-first; keep candidate c only if c is closer to x than to any already-selected neighbor. This prefers *diverse directions* over clustering all links in one dense blob — critical for clustered data and for keeping the graph navigable between clusters.
4. Add **bidirectional** edges; if a neighbor now exceeds its max degree (`M`, or `2M` on layer 0), prune its list with the same heuristic.

**Parameters and trade-offs**

| Param | Higher means | Cost |
| --- | --- | --- |
| `M` | More edges → better recall, esp. high-dim / clustered data | Memory ∝ M; slower build and slightly slower search |
| `ef_construction` | Better graph quality (better neighbors found at insert) | Build time roughly linear in it |
| `ef_search` | Higher recall per query | Query latency roughly linear in it |

**Memory:** vectors `N·d·bytes` + layer-0 links ≈ `N·2M·4 bytes` (+ small upper-layer overhead). For 1M × 768-dim float32 with M=16: ~3.1 GB vectors + ~128 MB links. Vectors dominate → quantization (§3.3) and MRL (§2.5) matter more than M.

**Weaknesses (know these cold):**
- **RAM-hungry:** random access pattern over the graph → wants everything in memory; disk-resident HNSW is slow.
- **Deletes:** you can't cleanly remove a node without hurting connectivity. Implementations mark tombstones and skip them; heavy delete/update churn degrades recall until a rebuild.
- **Build is slow** (each insert is a search) and single-node-heavy.
- **Filtered search** (§4.3): the graph knows nothing about your WHERE clause.

### 3.2 IVF (inverted file) and Product Quantization

**IVF:** k-means the corpus into `nlist` centroids; each vector goes into its nearest centroid's list. Query: find the `nprobe` closest centroids, scan only those lists exhaustively. Recall depends on `nprobe/nlist`. Failure: query near a cluster boundary whose true neighbors sit in an unprobed list. Needs representative data *before* building (centroids are trained); drifting data → retrain. Cheaper to build and smaller than HNSW; typically worse recall/latency curve at high recall.

**Product Quantization (PQ, Jégou et al. 2011)** compresses vectors so billions fit in RAM:
1. Split each d-dim vector into m sub-vectors (e.g. 768 → 96 sub-vectors of 8 dims).
2. For each sub-space, k-means into 256 centroids (a codebook). Store each sub-vector as its 1-byte centroid id → a vector becomes **m bytes** (96 bytes vs 3072 bytes float32: 32× smaller).
3. **Asymmetric distance computation (ADC):** at query time, precompute a table of distances from each query sub-vector to all 256 centroids of that sub-space (m × 256 entries). Distance to any stored vector = sum of m table lookups. No decompression.

IVF-PQ (quantizing residuals to the centroid) is the classic billion-scale recipe (FAISS). Cost: quantization error lowers recall → always **re-rank the top candidates with full-precision vectors** (kept on disk or in a slower tier).

**Scalar / binary quantization** (simpler): float32 → int8 (4× smaller, tiny loss) or 1 bit per dim (32× smaller, Hamming distance, big loss → only as a first-pass filter followed by full-precision re-ranking).

### 3.3 ScaNN and DiskANN (what Google and big systems use)

- **ScaNN** (Google, Guo et al. 2020): IVF-style partitioning + **anisotropic vector quantization**. Insight: for maximum inner product search, quantization error *parallel* to a datapoint changes its score with high-scoring queries much more than error orthogonal to it — so the quantizer penalizes the parallel component more. Better recall at the same compression. Powers Vertex AI Vector Search and AlloyDB's ScaNN index.
- **DiskANN / Vamana** (Microsoft): a flat graph built with a pruning rule that keeps long-range edges, laid out for **SSD**: compressed (PQ) vectors in RAM to navigate, full vectors read from SSD only for final re-ranking. Billion-scale on one machine with modest RAM.

### 3.4 Picking an index (decision table)

| Corpus | Update pattern | Choose |
| --- | --- | --- |
| < ~100k vectors | any | Exact (brute force) — simplest, 100% recall |
| 100k – ~10–50M | frequent inserts | HNSW (pgvector, Qdrant, etc.) |
| Large, mostly static, memory-constrained | batch | IVF-PQ / ScaNN |
| Billions, SSD | batch + some updates | DiskANN-class, managed services |
| Heavy metadata filtering | any | Engines with filter-aware search (Qdrant, Weaviate, Vespa) or partitioning |

---

## 4. pgvector internals (Conduit's store)

### 4.1 Types and operators
- `vector(n)` float32, `halfvec(n)` float16, `bit(n)` binary, `sparsevec` sparse **[verify current limits]**.
- Operators: `<->` L2, `<#>` **negative** inner product (so ascending order works), `<=>` cosine distance, `<+>` L1 (newer versions).
- Index operator classes must match the query operator (`vector_cosine_ops` ↔ `<=>`), or the planner won't use the index — the #1 "why is it slow" bug. Confirm with `EXPLAIN (ANALYZE, BUFFERS)`.

### 4.2 Index build and maintenance
- HNSW build is CPU-heavy; it's much faster when the graph fits in `maintenance_work_mem` (Postgres emits a notice when it doesn't, and build slows dramatically). Parallel builds via `max_parallel_maintenance_workers` **[verify version]**. Bulk-load first, build after.
- IVFFlat needs data before building (k-means on existing rows); rebuild after large distribution shifts.
- **Dimension limits for indexing:** `vector` ≤ 2,000, `halfvec` ≤ 4,000 **[verify]** → a 3072-dim Gemini embedding needs `halfvec` or MRL truncation.
- **Deletes and updates:** Postgres MVCC + HNSW → dead tuples stay in the graph until `VACUUM`, which for HNSW must repair the graph and can be slow on large indexes. Under heavy re-ingestion churn, plan `REINDEX INDEX CONCURRENTLY` windows, or a blue-green table swap (§9).

### 4.3 The filtered-search problem (most important pgvector gotcha)

```sql
select … from chunks
where tenant_id = $t and acl && $labels
order by embedding <=> $q limit 10;
```

With an HNSW index scan, Postgres asks the index for the nearest candidates (up to `ef_search`, default 40 **[verify]**), *then* applies the WHERE filter. If only 1% of chunks belong to this tenant, ~40 candidates × 1% ≈ 0.4 matching rows → you get **fewer than LIMIT rows, or zero**, silently. Options:

| Fix | How | Trade-off |
| --- | --- | --- |
| **Iterative index scans** (pgvector ≥ 0.8) | `set hnsw.iterative_scan = relaxed_order` (or `strict_order`); the scan keeps fetching more candidates until enough pass the filter, bounded by `hnsw.max_scan_tuples` | Latency rises for very selective filters; `relaxed_order` may return slightly out-of-order results (re-sort in an outer query) **[verify]** |
| Raise `ef_search` | More candidates | Latency for all queries |
| **Partial index / partition per big tenant** | `create index … where tenant_id = 'acme'`, or list-partition by tenant | Index count grows with tenants; great for few large tenants |
| Pre-filter with exact search | If the filter is very selective, a B-tree on `tenant_id` + exact distance over the small subset is *faster* than the ANN index | Planner may need help; measure |
| Engine with filter-aware HNSW | Qdrant/Weaviate integrate filters into graph traversal | Another system to run |

Conduit's choice (P2-01 spike): iterative scans + a test asserting that every query returns `k` rows when ≥ k authorized chunks exist. That test catches this bug forever.

### 4.4 Quantization in pgvector
- Store `halfvec` (2× smaller, negligible loss) — usually the default win.
- Binary quantization: expression index on `binary_quantize(embedding)::bit(n)` with Hamming distance for the first pass, then re-rank the top ~100–200 by full `<=>` in an outer query. Large memory savings, needs re-ranking to recover quality **[verify syntax]**.

### 4.5 When to leave Postgres
Leave when: vectors no longer fit comfortably in RAM on your largest affordable instance; build/vacuum windows interfere with ingestion freshness; QPS needs horizontal read scaling beyond replicas; or filter-heavy multi-tenant search keeps fighting the planner. Next stops on GCP: AlloyDB (ScaNN index, still Postgres), Vertex AI Vector Search (managed ScaNN). Interview phrasing: "pgvector until a measured limit, because one transactional store for vectors + metadata + ACLs + audit removes a whole class of consistency bugs."

---

## 5. Lexical search and fusion

### 5.1 BM25, term by term

```
score(q, d) = Σ_{t ∈ q} IDF(t) · tf(t,d)·(k1 + 1) / ( tf(t,d) + k1·(1 − b + b·|d|/avgdl) )
IDF(t)      = ln( (N − n_t + 0.5) / (n_t + 0.5) + 1 )
```

- **IDF:** rare terms matter more. `ERR-4512` appears in 2 of 50k chunks → huge weight; "the" → ~0. This is exactly what embeddings lack.
- **tf saturation (k1, typically 1.2–2.0):** the 10th occurrence of a term adds far less than the 1st; prevents keyword-stuffed chunks winning.
- **Length normalization (b, typically 0.75):** long chunks naturally contain more terms; b discounts them relative to the average length. b = 0 disables it.
- No semantics: "laptop won't boot" vs "notebook fails to start" share nothing.

### 5.2 Postgres full-text search vs real BM25

`to_tsvector('english', text)` tokenizes, lowercases, removes stop words and **stems** ("connecting" → "connect"). `@@` matches a `tsquery`; a GIN index makes matching fast. But `ts_rank` / `ts_rank_cd` score by term frequency and proximity **within the document only — no corpus-level IDF and no BM25 saturation/length normalization**. So rare terms aren't up-weighted the way BM25 does. Implications:
- Fine as a *recall* channel feeding RRF (rank order matters less than "is it in the top 50").
- Weak as a standalone ranker. Real BM25 inside Postgres: ParadeDB `pg_search` (Tantivy-based) or similar extensions **[verify]**.
- Stemming/tokenization can mangle identifiers (`ERR-4512` may split on the hyphen). Consider a `simple` config column for code-like fields, or a trigram index (`pg_trgm`) for fuzzy ID matching.

### 5.3 Fusion: why RRF

You have two ranked lists with incomparable scores (cosine ∈ [−1,1], BM25 unbounded and query-dependent). Options:

- **Score normalization + weighted sum** (`α·norm(vec) + (1−α)·norm(bm25)`): min-max normalization per query is unstable (one outlier squashes everything); z-score assumes distributions you don't have. With labeled data and tuning, a weighted combination *can* beat RRF.
- **Reciprocal Rank Fusion** (Cormack, Clarke & Büttcher, 2009): `score(d) = Σ_lists 1/(k + rank_list(d))`, k = 60. Uses ranks only — no calibration, robust across queries, documents appearing in both lists get boosted. k dampens the dominance of top-1 positions. Hard to beat without tuning data; the right default.

Implementation detail: retrieve top-N (e.g. 50) from each channel, fuse, keep top-M (e.g. 50) for reranking. If a relevant doc is at rank 80 in both lists, fusion can't save it — channel depth bounds recall.

---

## 6. Reranking

**Mechanics:** a cross-encoder receives `[CLS] query [SEP] passage [SEP]`, runs full self-attention across both, and a head outputs a relevance score. Every query token can attend to every passage token — it can notice "not", match exact phrases, weigh which part of the passage answers the question. That's why it's much more accurate than bi-encoders, and why it can't be precomputed.

**Cost model:** latency ≈ (number of candidates) × (cost per pair), batched on GPU or via API. Typical sweet spot: rerank 25–100 → keep 5–10. Many rerankers have a max input (e.g. 512 tokens) → long chunks are truncated → the answer at the end of a long chunk is invisible to the reranker [verify per model].

**Variants:**
- Hosted: Vertex AI ranking API, Cohere Rerank, Voyage [verify].
- Open: bge-reranker family, mixedbread, jina rerankers.
- **LLM rerankers:** pointwise (score each), pairwise, or **listwise** (RankGPT-style: give the LLM 20 passages, ask for a permutation). Strong, but slow/expensive and sensitive to input order (position bias). Use for low-QPS, high-value queries.

**Failure analysis:** if recall@50 of the first stage is low, reranking can't help (it only reorders). If recall@50 is high but recall@5 is low, reranking is your biggest lever. This split — measure recall at the first-stage depth and at the final k — tells you where to invest.

---

## 7. Ingestion — where real RAG lives or dies

```
source → extract → clean → chunk → enrich → embed → upsert (idempotent, by content hash)
```

### 7.1 Extraction (the PDF problem)

A PDF is a list of drawing instructions (glyphs at coordinates), not text. A "text layer" exists only for digital PDFs, and even then:
- Reading order is not guaranteed: two-column layouts interleave lines across columns.
- Tables are just positioned glyphs; cell boundaries must be inferred.
- Ligatures, hyphenation at line ends, headers/footers on every page, footnotes in the middle of text.
- Scanned PDFs have no text at all → OCR (Tesseract, Document AI) or a vision LLM.

Strategy routing (Conduit P1-01 spike): text-layer extractor (PyMuPDF/pdfplumber) → quality check (chars per page, ratio of non-dictionary tokens, presence of table-like structures) → fall back to layout-aware models (docling, Document AI) or Gemini multimodal per page for failures. Log which path each document took — your quality report depends on it.

### 7.2 Cleaning
- **Boilerplate:** lines repeated on >50% of pages (headers, footers, confidentiality notices) — remove; otherwise they create hub chunks (§2.3).
- **Exact duplicates:** content hash. **Near duplicates** (policy v1 vs v2): MinHash/LSH over shingles, or embedding cosine. Decision: keep latest version by metadata; otherwise both get retrieved and the model mixes old and new rules — one of the most common real-world RAG errors.
- Unicode normalization (NFKC), whitespace, broken hyphenation joins.

### 7.3 Chunking — the trade-off space

Chunk size determines three things at once: **retrieval precision** (small chunks = focused embedding, specific match), **context sufficiency** (large chunks = enough surrounding info to actually answer), and **token cost** (k × chunk size goes into every prompt).

| Strategy | Mechanism | Fails when |
| --- | --- | --- |
| Fixed tokens + overlap | Window of N tokens, stride N−overlap | Splits mid-sentence/table; overlap duplicates content in context |
| Recursive | Split on `\n\n`, then `\n`, then sentence, until ≤ N | Ignores semantic structure (sections) |
| **Structure-aware** | Split on headings/sections; prepend heading path ("HR Policy > Leave > Parental"); keep tables whole | Docs without structure; very long sections need a secondary split |
| Semantic | Embed sentences; split where adjacent similarity drops | Costly at ingest; noisy boundaries on lists |
| **Parent–child** (small-to-big) | Index small chunks (precise match), return the parent section to the LLM | Parent too large → token cost; needs a parent pointer |
| Late chunking | Embed the whole long document with a long-context embedder, then pool token embeddings per chunk → each chunk vector "knows" its context **[verify model support]** | Needs a long-context embedding model with token outputs |
| **Contextual retrieval** | LLM writes 1–2 sentences situating each chunk in its document ("This section is from Acme's 2025 travel policy, describing per-diem limits for India"); prepend to the chunk before embedding *and* BM25 indexing | Ingestion cost (1 LLM call per chunk — use prompt caching on the doc prefix) |

Anthropic's contextual-retrieval write-up (2024) reported large reductions in top-20 retrieval failures from contextual embeddings + contextual BM25, and further gains with reranking **[verify exact figures before quoting]**. The mechanism is the important part: it fixes the "chunk lost its antecedent" problem ("It must be approved by the manager" — *what* must?).

The decision is empirical: run the chunking variants through your labeled set (§10) and pick from the table. A common good default for docs: structure-aware, ~300–600 tokens, heading path prepended, tables whole, optional contextual prefix.

### 7.4 Metadata and identity
Every chunk carries: tenant, doc id, source URI, page range, heading path, version/updated_at, ACL labels, content hash, embedding model + version, extractor used. Without these you can't filter, cite, refresh, re-embed, or debug.

### 7.5 Structured data is a different problem
Vectors can't aggregate or filter numerically. For tables:
- Small descriptive tables (product catalog): row → text record ("Product X200, category laptop, warranty 3 years"), embedded like docs.
- Analytical questions ("total refunds last quarter by region"): **text-to-SQL as a tool** against read-only views, with schema descriptions in the prompt, parsed and allow-listed before execution (Conduit P6) [AI-07]. Failure modes: wrong joins, ambiguous column names, silent wrong answers that look plausible → evaluate with execution-match on a labeled question set.

---

## 8. Query-side techniques

```
question → rewrite/transform → permission filter + hybrid retrieve → rerank → assemble → generate with citations → verify
```

### 8.1 Query transformations

| Technique | Mechanism | Helps | Costs / risks |
| --- | --- | --- | --- |
| Conversational rewrite | LLM turns "what about the second one?" + history into a standalone query | Follow-ups in chat | Extra LLM call; rewrite can drop constraints |
| Multi-query (RAG-Fusion) | Generate 3–5 paraphrases, retrieve each, RRF-fuse | Vocabulary mismatch, vague queries | N× retrieval cost; drift into off-topic paraphrases |
| **HyDE** (Gao et al., 2022) | LLM writes a hypothetical answer; embed *that* instead of the question — answers look like passages, so they land closer in embedding space | Short/abstract questions | Hallucinated specifics can pull wrong docs; adds latency |
| Decomposition | Split multi-hop questions ("which team owns the service that failed in ticket 812?") into sub-queries, retrieve sequentially | Multi-hop | Planner errors compound; agentic RAG territory |
| Step-back | Ask a more general question first ("what is the leave policy structure?") | Questions needing background | Extra round trip |
| Metadata extraction | LLM/regex pulls filters ("in 2025", "for India") into structured WHERE clauses | Precision | Wrong filter = zero results; always log and show filters |

Rule: add a transformation only when the eval set shows a failure category it fixes (§13), and measure the latency it adds.

### 8.2 Context assembly
- Order by relevance, but beware **"lost in the middle"** (Liu et al., 2023): models use information at the start and end of long contexts better than the middle. Keep k small after reranking; put the strongest chunks first (and optionally restate the question at the end).
- Deduplicate overlapping chunks (overlap from chunking, near-dup versions).
- Respect a token budget; truncate by whole chunks, never mid-chunk.
- Label each chunk with an id, title, date and source — dates let the model prefer the newer policy when two conflict, and ids enable citations.

### 8.3 Generation with citations
- Contract: "Answer only from the sources. Cite [id] after each claim. If the sources don't contain the answer, reply INSUFFICIENT_CONTEXT."
- Structured output variant: `{"sentences": [{"text": ..., "citations": [ids]}]}` → easy to validate that every cited id was in the context, and to render links.
- Post-checks: strip citations to non-provided ids; optional per-claim support check (§10.3) for high-stakes answers.

### 8.4 Agentic RAG
Expose `search_documents` (and `get_passage`) as tools; the agent decides when/what to search, can reformulate after a bad result, and can combine document search with SQL tools. Gains: multi-hop, self-correction. Costs: 2–5× latency and tokens, nondeterministic search paths, and evaluation must look at the trajectory (did it search? with what queries?) [AI-06 §8]. Conduit exposes retrieval as MCP tools precisely so Tracebase agents can do this.

### 8.5 GraphRAG — when it's worth it
Microsoft's GraphRAG (Edge et al., 2024): LLM extracts entities and relationships from every chunk → builds a knowledge graph → community detection (Leiden) → LLM writes summaries per community at several levels → "global" questions are answered by map-reducing over community summaries.
- **Wins:** corpus-wide sensemaking questions ("what are the main themes in these 2,000 incident reports?") where no single chunk holds the answer; relationship questions across documents.
- **Costs:** indexing is many LLM calls per chunk (expensive, slow), graph quality depends on extraction quality, incremental updates are hard.
- **Verdict for most enterprise Q&A:** hybrid + rerank + good chunking first; consider graph methods only when your error analysis shows a large category of global/relational questions. Cheaper variants (LightRAG-style, or just an entity table + SQL) often capture most of the value.

---

## 9. Freshness, deletion and migrations (the ops side nobody demos)

- **Incremental sync:** per source, track `last_synced_at` + per-doc content hash. Changed doc → new chunks inserted and old ones deleted **in one transaction** (otherwise queries in between see both versions or neither).
- **Deletion must be real:** a deleted HR document must disappear from results immediately (and from caches, and from any answer cache). Test it.
- **Embedding model migration** (new model = new vector space; old and new vectors are not comparable):
  1. Add `embedding_v2` column (or a new table) + index.
  2. Backfill in batches (rate limits!) while ingestion dual-writes both.
  3. Run the eval set against v2 (shadow read); compare recall/latency.
  4. Flip reads via config; keep v1 for rollback; drop later.
  This is a blue-green deployment for indexes — the same pattern you know from app deploys.
- **Index rebuilds** (after mass deletes/updates): build the new index concurrently or on a shadow table, then swap.
- **Cost of re-embedding** = total tokens × embedding price — compute before migrating; it's often trivial for text, non-trivial for multimodal.

---

## 10. Measuring RAG properly

### 10.1 Retrieval metrics (with what each actually tells you)

| Metric | Definition | Tells you |
| --- | --- | --- |
| Recall@k | relevant ∩ top-k / relevant | Whether the answer was *available* to the generator. Main metric |
| Precision@k | relevant ∩ top-k / k | How much noise you pay for in tokens and distraction |
| MRR | mean 1/rank of first relevant | How high the first good hit is — matters with small k |
| nDCG@k | graded relevance with log-discounted rank | When relevance is graded (perfect / partial / related) |
| Hit rate@k | ≥1 relevant in top k | Simple, robust; good for single-answer questions |
| ANN recall | overlap with exact kNN result | Index quality, separate from model quality |

Measure recall at **two depths**: first-stage depth (e.g. @50, before rerank) and final k (e.g. @5). The gap localizes the problem: low @50 → retrieval channels/chunking/embedding; good @50 but low @5 → ranking/reranking.

### 10.2 Building the labeled set
- 40–60 questions minimum for Conduit; stratified by type: exact identifier, paraphrase/semantic, multi-hop, table/numeric, unanswerable, ACL-sensitive, cross-tenant canary.
- Labels at the **document or passage level, not chunk id**, if you'll compare chunking strategies (chunk ids change when chunking changes!). Store the relevant passage text/span and map to chunks per config by overlap.
- Synthetic questions generated from a chunk are biased: they reuse the chunk's wording (inflating lexical and dense similarity) — always hand-review and add real-user-style phrasing.

### 10.3 Generation metrics
- **Faithfulness / groundedness:** decompose the answer into atomic claims (LLM), check each claim against the provided context (LLM judge or NLI model), score = supported / total. This is how RAGAS-style faithfulness works [AI-06 §9].
- **Citation precision/recall:** do cited chunks support their sentences; are supported sentences cited.
- **Answer relevance:** does it address the question (judge).
- **Abstention accuracy:** on unanswerable questions, rate of INSUFFICIENT_CONTEXT; on answerable ones, false-refusal rate. Track both — optimizing one alone is trivial.

### 10.4 The experiment table (Conduit P2 deliverable)
One row per config (chunking × search × rerank × enrichment), columns: R@5, R@50, MRR, faithfulness, p50/p95 latency, $/query, index size. Change one variable per row. Keep it in git; every chunk-size claim in an interview points to a row.

---

## 11. Security at the retrieval layer

- **ACLs are enforced in the query** (WHERE + RLS), before ranking. Never "retrieve everything and tell the LLM to only use what the user may see" — the LLM sees it, and can leak it.
- **Post-filtering leaks through scores and counts:** even if you filter after retrieval, a "10 results hidden" message or timing differences can reveal existence of documents. Filter in the index scan.
- **Cache keys must include the principal's tenant and labels** (answer caches, retrieval caches).
- **Embeddings are not anonymization:** embedding inversion research shows text can be substantially reconstructed from embeddings — treat vectors as sensitive as the source text **[verify current research]**.
- **Indexed content is an attack surface:** a document can contain instructions (indirect prompt injection) or be crafted to rank highly for many queries (retrieval poisoning, exploiting hubness). Provenance metadata + source trust levels + the gateway containment in [AI-07].

---

## 12. Production reality: latency and cost budget

A typical request path and where time goes (order-of-magnitude, measure yours):

| Stage | Typical driver |
| --- | --- |
| Query embedding | One API call (tens of ms) or local model |
| Vector + keyword search | ms to tens of ms in Postgres if index is in memory; spikes under filtered iterative scans |
| Rerank | Often the largest retrieval cost: 50 pairs × chunk length |
| Generation | Dominant: TTFT grows with context size; output length × TPOT |

Levers: smaller k after reranking (fewer context tokens → lower TTFT and cost), cache query embeddings for repeated queries, prompt caching for the static system prompt, rerank only when first-stage confidence is low (a cascade), parallelize the two retrieval channels.

---

## 13. Failure taxonomy and the debugging workflow

Barnett et al. (2024), "Seven Failure Points When Engineering a Retrieval Augmented Generation System" **[verify]**, grouped real-world failures roughly as: missing content (answer not in corpus) · missed top-ranked documents (retrieved but ranked below k) · not in context (dropped by consolidation/truncation) · not extracted (in context but the model didn't use it) · wrong format · incorrect specificity · incomplete answers. Map them onto your pipeline:

| Symptom | Stage | Check | Typical fix |
| --- | --- | --- | --- |
| Answer not in corpus but model answers anyway | Corpus + generation | Is the question in your unanswerable set? | Abstention prompt + eval category |
| Relevant doc never in top 50 | First-stage retrieval | Debugger: vector & keyword lists | Hybrid; fix chunking/extraction; query rewrite |
| Doc in top 50, not in top 5 | Ranking | R@50 vs R@5 gap | Reranker; better chunk context |
| In top 5, but truncated or dropped | Assembly | Final context token log | Budget, dedupe, order |
| In context but ignored/misused | Generation | Faithfulness + "not extracted" cases | Fewer, better chunks; ordering; stronger model; explicit instructions |
| Wrong version of a policy | Ingestion | Near-dup report; version metadata | Dedupe/version selection; date labels in context |
| Empty results for some users only | Filtering | Rows returned vs LIMIT; ANN + filter | Iterative scans/partitioning (§4.3) |
| Same chunks for unrelated queries | Embedding geometry | "Most retrieved chunks" report | Remove boilerplate (hubness) |
| Exact codes/IDs not found | Lexical | Keyword channel results; tokenizer on IDs | BM25/trgm on identifier fields |
| Quality dropped after re-ingest | Pipeline change | Diff eval results by config/commit | Pin extractor/chunker versions; eval in CI |

**Workflow for any bad answer:** open the retrieval log → was the right passage in the first-stage lists? → where did it fall out (fusion, rerank, assembly)? → if it reached the context, it's a generation problem. Never tune prompts for a retrieval bug, or rerankers for a generation bug.

---

## You must be able to explain

1. How InfoNCE with in-batch and hard negatives trains an embedder, and why that makes absolute cosine thresholds meaningless.
2. Why single-vector embeddings fail on identifiers, negation and numbers — and the specific system component that covers each.
3. HNSW insert and search step by step; what M, ef_construction, ef_search trade; why deletes degrade it.
4. PQ with ADC: how a 3 KB vector becomes ~100 bytes and how distance is computed without decompression.
5. The pgvector filtered-search problem and three fixes with their trade-offs.
6. Each term of BM25, why Postgres `ts_rank` isn't BM25, and why RRF uses ranks instead of scores.
7. Bi-encoder vs ColBERT vs cross-encoder: what's precomputed, what's compared, what it costs.
8. How you chose chunking (show the table), and what contextual retrieval fixes mechanically.
9. How to migrate to a new embedding model with zero downtime and a rollback path.
10. Given a bad answer, the exact steps to decide retrieval vs generation failure.

## Build task = Conduit Phases 1–3 seed (1–2 days)

1. Ingest 20 PDFs (incl. 2 scanned, 1 two-column, 1 with tables) with structure-aware chunking + heading paths; produce a quality report.
2. Implement vector, keyword and RRF hybrid; log every stage per query (the debugger's data).
3. Hand-label 40 questions across the strata in §10.2; compute R@5, R@50, MRR for vector-only vs hybrid vs hybrid+rerank.
4. Reproduce the filtered-search problem with a tiny tenant, then fix it with iterative scans; add the "returns k rows" test.
5. Commit `docs/retrieval-results.md` with the table and three bad answers diagnosed using §13.
