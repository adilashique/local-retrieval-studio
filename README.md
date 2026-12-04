# Local Retrieval Studio

A FastAPI application for a persistent, searchable document and image library.

## Experimental results

Slide-ready [experiment charts](results/charts/) can be regenerated with
`python scripts/render_charts.py`.

CPU runs on AMD Ryzen 7 7730U under WSL2 using in-process FastAPI requests. Worker and batch-size trials used two OpenMP and MKL threads. The library-size runs used SQLite write-ahead logging and two ingestion workers. The tables report observed results for this hardware and workload.

### SQuAD document baseline

Arctic Embed XS indexed **50 TXT files and 1,249 passages** in 130.4 s (0.383 docs/s). Top-five retrieval found an annotated answer-bearing passage for **17/20** questions. The first query, including FAISS construction, took 45.8 ms. With the index built, median and p95 query latency were 30.2 and 35.7 ms. [Raw results](results/squad-baseline.json)

### Worker scaling

Three trials per configuration on the same 50 documents. Entries are median (min–max) across trials.

| Workers | Docs/s | Loaded search p95 (ms) | Idle search p95 (ms) | Peak RSS (MiB) |
|---:|---:|---:|---:|---:|
| 1 | 0.372 (0.369–0.373) | 43.3 (42.5–43.9) | 27.9 (26.8–29.1) | 1222 (1217–1229) |
| 2 | 0.569 (0.566–0.569) | 54.5 (51.8–54.6) | 27.4 (25.9–30.0) | 1396 (1377–1412) |
| 4 | 0.835 (0.765–0.844) | 86.8 (82.0–87.2) | 29.6 (27.6–31.0) | 1621 (1608–1648) |

Four workers delivered **2.25×** the median throughput of one worker. Loaded search p95 roughly doubled. All nine runs returned 17/20 top-five hits. [Summary](results/squad-workers-summary.json) · [Original 1/2-worker runs](results/squad-workers.json) · [Original 4-worker run](results/squad-workers-4.json) · [Six repeat trials](results/squad-workers-repeats.json)

### Document embedding batch size

One trial per setting on the same 50 documents with two workers.

| Batch size | Docs/s | Loaded search p95 (ms) | Peak RSS (MiB) | Top-five hits |
|---:|---:|---:|---:|---:|
| 1 | 0.653 | 55.1 | 1044 | 17/20 |
| 8 | 0.640 | 56.0 | 1177 | 17/20 |
| 16 | 0.571 | 56.6 | 1354 | 17/20 |

Batch size 1 achieved **14.5% higher throughput** and **23% lower peak RSS** than batch size 16 on this corpus. [Raw results](results/squad-batch-sizes.json)

### COCO image retrieval and mixed workload

MobileCLIP2-S0 ranked the paired image first for **5/5** captions in the smoke test. On 50 COCO images, throughput was 5.32 images/s, paired-image hit rates were **46/50 at top one** and **50/50 at top five**, and image search median and p95 were 150.1 and 173.9 ms. [Smoke test](results/coco-smoke.json) · [50-image results](results/coco-50.json)

| Document search condition | Median (ms) | p95 (ms) | Samples |
|---|---:|---:|---:|
| Idle | 39.1 | 50.0 | 17 |
| During image ingestion | 59.5 | 104.3 | 17 |

This was one trial with 17 matched searches per condition. The nearest-rank p95 is the largest sample in each condition. [Mixed workload](results/coco-mixed.json)

### Crash recovery

After SIGKILL with one job running and one queued, SQLite held **0** partially published passages. Both jobs completed after restart, yielding **117** expected searchable passages. Re-uploading both files reused their job IDs. [Recovery results](results/squad-recovery.json)

### Library size, caching, and duplicate reuse

One trial per size. Every corpus used 40% SQuAD TXT excerpts and 60% COCO JPEGs. First-query latency includes rebuilding the modality’s FAISS index from SQLite.

| Files | Text passages | Ingest time (s) | Files/s | Peak RSS (MiB) | First document query (ms) | First image query (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 160 | 29.1 | 3.44 | 1582 | 50.0 | 164.5 |
| 500 | 799 | 151.5 | 3.30 | 1603 | 160.7 | 333.5 |
| 1,000 | 1,598 | 313.1 | 3.19 | 1604 | 160.8 | 435.5 |

Cache latency was measured with the FAISS indexes already built. Each cell shows median / p95 in milliseconds over 20 queries.

| Files | Document miss | Document hit | Image miss | Image hit | Re-import time (s) |
|---:|---:|---:|---:|---:|---:|
| 100 | 39.0 / 46.5 | 7.5 / 8.7 | 147.9 / 158.7 | 7.1 / 7.7 | 1.18 |
| 500 | 46.5 / 78.9 | 8.6 / 10.2 | 175.7 / 207.5 | 8.6 / 10.8 | 6.27 |
| 1,000 | 44.6 / 53.4 | 8.5 / 9.2 | 171.2 / 185.5 | 8.2 / 9.6 | 12.24 |

Every duplicate re-import reused its completed job and recorded **zero encoder calls**. At 1,000 files that skipped encoding **1,598 text passages and 600 images**. [Raw scaling and cache results](results/library-scale.json)

## Initial setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/` for Retrieval Studio or
`http://127.0.0.1:8000/docs` for the API.

## Demo walkthrough

The [recorded benchmark reports](results/) are included with the source code.

Search can be narrowed to PDF or TXT. The **Category** action starts with a
file-type suggestion, which can be edited and selected as an optional filter
for either search mode. PDF passage embeddings are staged one batch at a time to a temporary
file before committing. The uploaded PDF and a page's extracted text still
need to fit in memory. Text embedding reuse includes the passage chunking
version.

1. Upload a text-based PDF and a JPEG or PNG. Watch the import activity until
   both jobs complete.
2. Search for a concept from the PDF, then open a result at its source page.
   Switch to Images, describe the image, and open its preview.
3. Open **Benchmark findings** to explain the measured tradeoffs. The page
   includes recorded worker scaling, batch size, retrieval quality, the mixed
   workload, and the SIGKILL recovery check. The summary ships with the app
   and can be shown without the benchmark datasets. The commands below
   reproduce the experiments.
4. Restart the server from the same directory and repeat a search to show
   that persisted embeddings are still available.

The first successful ingestion downloads `Snowflake/snowflake-arctic-embed-xs`
from Hugging Face. Model weights are cached outside this project. The model
runs on CPU. Passage vectors are stored in SQLite; the FAISS inner-product
index is rebuilt from those vectors when needed, including after a restart.

## Semantic document search

1. Use `POST /ingest` to upload a PDF or TXT file. Ingestion embeds its
   passages with Arctic Embed XS.
2. Use `POST /search` with a JSON body such as:

   ```json
   {
     "query": "What does the document say about system performance?",
     "top_k": 5
   }
   ```

3. Each result includes the source file path, PDF page number (when applicable),
   passage text, and cosine-similarity score.

When re-uploading a file whose content has already been indexed by this model,
the existing embeddings are reused.

## Background ingestion

```bash
INGEST_WORKERS=2 INGEST_QUEUE_CAPACITY=64 uvicorn app.main:app
```

Run one Uvicorn process. `INGEST_WORKERS` controls the number of ingestion
threads and defaults to 1. `INGEST_QUEUE_CAPACITY` limits the combined number of
queued and running jobs and defaults to 64.

Upload a PDF or TXT as multipart field `upload` to `POST /ingest/jobs`. A
successful submission returns HTTP 202 and a job ID. Poll
`GET /ingest/jobs/{job_id}` for status and file ID. A full queue returns HTTP
429 for new jobs. Identical uploads reuse the same job, and resubmitting a
failed upload retries it. Startup requeues interrupted jobs. Passages become
searchable after their embeddings commit to SQLite. The synchronous
`POST /ingest` remains available for the baseline.

## Search images by caption

Upload a JPEG or PNG through the same ingestion endpoints. The image encoder
loads MobileCLIP2-S0 with OpenCLIP's `dfndr2b` checkpoint on CPU. Its first use
downloads the weights. Image vectors are stored in SQLite and indexed in a
separate FAISS index. Send a description to `POST /search/images` using the
same JSON fields as document search. Each result includes the stored path,
file ID, and cosine-similarity score.

Search results are cached separately for documents and images. Set
`SEARCH_CACHE_CAPACITY` to change the per-modality limit (128 by default),
or set it to 0 to measure uncached query latency. Imports, replacements
and deletions clear the affected cache and invalidate its in-memory index.

Use **Replace** or **Delete** in a search result to modify the library.
`PUT /files/{file_id}` accepts a multipart upload and preserves the file ID.
The replacement becomes searchable after its embeddings are ready.
`DELETE /files/{file_id}` removes the source and its searchable vectors.
SQLite uses write-ahead logging so job-status reads can continue during
ingestion writes.

## Run COCO and mixed-workload benchmarks

Download the [COCO 2017 train/validation annotations archive](https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip).
The fixture builder selects 50 validation images with a fixed seed and uses
the official caption with the lowest annotation ID for each image.

```bash
python -m scripts.prepare_coco annotations_trainval2017.zip data/benchmarks/coco
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 INGEST_WORKERS=2 INGEST_QUEUE_CAPACITY=64
python -m scripts.benchmark_coco data/benchmarks/coco \
  --images 5 --output data/benchmarks/coco-smoke.json
python -m scripts.benchmark_coco data/benchmarks/coco \
  --output data/benchmarks/coco-50.json
python -m scripts.benchmark_coco data/benchmarks/coco \
  --squad data/benchmarks/squad --output data/benchmarks/coco-mixed.json
```

Each run uses a fresh temporary library. Image metrics include queue
throughput, caption latency, and how often the paired image appears in the
top one and top five. The mixed run pre-indexes SQuAD documents and compares
the same document query sequence during background image ingestion and after
it finishes. The during-ingestion phase includes polling the image jobs.

## Prepare the SQuAD 1.1 evaluation corpus

Download the [official SQuAD 1.1 training split](https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json),
then run the following command with the path to the downloaded JSON file:

```bash
python scripts/prepare_squad.py train-v1.1.json data/benchmarks/squad
```

The script creates 50 TXT documents and a manifest with 20 questions, each
from a different selected article. The source passage and annotated answers
are included for checking top-five results. When ingesting the documents,
record each filename's returned file ID so it can be matched to search results.
The output directory must be new. Run with the same input and seed to
reproduce the fixture.

## Run the SQuAD baseline

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m scripts.benchmark_squad \
  data/benchmarks/squad --output data/benchmarks/squad-baseline.json
```

The runner uses the real CPU model and calls the FastAPI endpoints in process
with a temporary library. It measures sequential ingestion throughput after
model warm-up, first-query latency including the FAISS index build, and
median and nearest-rank p95 query latency with a built index and no concurrent
ingestion. These timings exclude network transport. A top-five hit requires
a result from the source file that contains an annotated answer at its
labeled location. The JSON report includes per-query hits and timings.

## Compare ingestion worker counts

```bash
python -m scripts.benchmark_workers data/benchmarks/squad \
  --output data/benchmarks/squad-workers.json
```

The Linux runner defaults to one trial each with one and two background workers.
Pass `--workers 1 2 4` to include four workers, or `--workers 4` to run only
that configuration.
Each trial uses a fresh process and temporary library, two OpenMP and MKL
threads, and a queue capacity of 64. Timing starts before the uploads and ends
when polling observes that every job completed. While jobs are pending and
at least one file has completed, one client cycles through the queries,
starting at most five searches per second. The idle phase makes 100 search
requests over the fully indexed corpus. The report includes nearest-rank p95,
process peak resident memory through ingestion, and top-five retrieval
correctness after ingestion. Requests run in process and exclude network
transport.

## Compare embedding batch sizes

```bash
python -m scripts.benchmark_workers data/benchmarks/squad \
  --workers 2 --batch-sizes 1 8 16 --output data/benchmarks/squad-batch-sizes.json
```

The sweep holds the worker count and search workload fixed. Each trial sets
`EMBED_BATCH_SIZE` for Arctic Embed XS when encoding a document's passages.
The default is 16, and the encoder batches passages within each document.
Search still encodes each query individually and uses its embedding to rank
passages in FAISS.

## Check recovery after a process kill

```bash
python -m scripts.check_ingestion_recovery data/benchmarks/squad \
  --output data/benchmarks/squad-recovery.json
```

The runner submits two TXT documents to a temporary library with one worker,
sends SIGKILL after observing a running job, and verifies the persisted job
states. A fresh process starts against the same SQLite library. The check
verifies that the jobs complete, indexed passages match the expected chunks,
and re-uploading the documents reuses both job IDs.

## Measure corpus scaling, query caching, and re-import

```bash
python -m scripts.prepare_squad train-v1.1.json data/benchmarks/scale-squad --documents 400
python -m scripts.prepare_coco annotations_trainval2017.zip data/benchmarks/scale-coco --images 600
python -m scripts.benchmark_library data/benchmarks/scale-squad data/benchmarks/scale-coco \
  --output data/benchmarks/library-scale.json
```

The Linux runner uses a fresh temporary database for each of 100, 500, and
1,000 files. Every corpus uses 40% SQuAD TXT excerpts (up to 750 words each)
and 60% COCO JPEGs, with two workers and a document embedding batch size of 1.
The first query per modality includes FAISS index construction after model
warm-up. Subsequent queries measure cold and warm result-cache latency on
the same built index. Re-import repeats identical uploads and counts encoder
inputs directly. Latencies cover in-process HTTP requests.

## AI assistance

OpenAI Codex assisted with proposal drafting, application and benchmark
implementation, tests, and preparation of the demo materials. The reported
measurements come from local benchmark runs with the pretrained models.
Dataset annotations supplied the recorded relevance references. Team review
of the separate manual-label worksheet is a remaining submission step.

## Exact-search correctness

An independent NumPy dot-product search matched FAISS top-five rankings for
five queries per modality on 117 SQuAD passage vectors and five COCO image
vectors. Maximum score error was below `6e-8`.
[Exact-search results](results/exact-search.json)

```bash
python -m scripts.check_exact_search data/benchmarks/squad data/benchmarks/coco \
  --output results/exact-search.json
```
