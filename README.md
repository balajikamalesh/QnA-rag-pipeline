# QnA RAG Pipeline

A question-answering chatbot for **Insurellm**, a fictional insurance technology company. It uses Retrieval-Augmented Generation (RAG): for each question, it finds the most relevant parts of the company's documents and gives them to an LLM to write the answer.

The project was built in two stages, and both are described here:

1. **Basic RAG with LangChain**: fixed-size chunks and a single vector search, tuned over 10 benchmark scenarios.
2. **Advanced RAG without LangChain** (current): LLM-based chunking, query rewriting, dual search and LLM reranking.

| Metric | Best basic RAG (S9) | Advanced RAG (S11) |
|---|---|---|
| MRR | 0.8823 | **0.9560** |
| nDCG | 0.8721 | **0.9479** |
| Keyword coverage | 98.3% | **98.8%** |
| Accuracy | 4.50/5 | **4.56/5** |
| Completeness | 4.49/5 | **4.55/5** |
| Relevance | 4.68/5 | **4.70/5** |

## Contents

- [Getting started](#getting-started)
- [Project structure](#project-structure)
- [Knowledge base](#knowledge-base)
- [Stage 1: Basic RAG with LangChain](#stage-1-basic-rag-with-langchain)
- [Stage 2: Advanced RAG without LangChain](#stage-2-advanced-rag-without-langchain)
- [Important files](#important-files)
- [Evaluation](#evaluation)
- [Benchmarks](#benchmarks)
- [Known limitations](#known-limitations)

## Getting started

You need [uv](https://docs.astral.sh/uv/) and an OpenAI API key. uv installs Python 3.12 if you don't have it. Run every command from the project root.

**1. Install the dependencies**

```bash
uv sync
```

**2. Create a `.env` file** in the project root. It is ignored by Git.

```
OPENAI_API_KEY=your-key-here
```

**3. Build the database.** This makes one LLM call per document (76 in total), plus a few embedding calls.

```bash
uv run python -m qna_rag_pipeline.ingest_llm
```

Wait for `Vectorstore created with ... chunks` before starting the app. A few `Not an exact copy` warnings are normal.

**4. Start the chatbot**

```bash
uv run python -m qna_rag_pipeline.app
```

Rebuild the database only when the documents or the ingestion code change.

## Project structure

```
QnA-rag-pipeline/
|-- knowledge-base/            Source documents (Markdown)
|   |-- company/
|   |-- contracts/
|   |-- employees/
|   `-- products/
|-- src/qna_rag_pipeline/
|   |-- ingest.py              Stage 1 ingestion (LangChain)
|   |-- ingest_llm.py          Stage 2 ingestion (LLM chunking)
|   |-- answer.py              Stage 2 retrieval and answering
|   |-- app.py                 Chat UI
|   |-- evaluator.py           Evaluation dashboard
|   `-- evaluation/
|       |-- eval.py            Metrics and LLM judge
|       |-- test.py            Test question model and loader
|       `-- tests.jsonl        150 test questions
|-- vector_db/                 Stage 1 database (generated, not in Git)
|-- preprocessed_db/           Stage 2 database (generated, not in Git)
|-- pyproject.toml             Project settings and dependencies
`-- uv.lock                    Exact dependency versions
```

## Knowledge base

The knowledge base has 76 Markdown files. Each folder name is stored with its chunks as the document type.

| Folder | Files | Content |
|---|---|---|
| `company` | 4 | Information about Insurellm itself |
| `contracts` | 32 | Client contracts |
| `employees` | 32 | Employee records |
| `products` | 8 | Product descriptions |

## Stage 1: Basic RAG with LangChain

```
Ingestion:  documents -> fixed-size chunks -> embeddings -> vector_db
Answering:  question + earlier user messages -> vector search (top 10) -> LLM -> answer
```

### Ingestion

[`ingest.py`](src/qna_rag_pipeline/ingest.py) has three steps:

1. **Load:** `DirectoryLoader` and `TextLoader` read every Markdown file.
2. **Split:** `RecursiveCharacterTextSplitter` cuts the text into chunks of up to 2,000 characters with an overlap of up to 300. It prefers to split at paragraph and line breaks, but doesn't understand the content.
3. **Store:** the chunks are embedded with `text-embedding-3-large` and saved in Chroma.

### Answering

The Stage 1 version of `answer.py`:

1. Joined the user's earlier messages and the new question into one search query.
2. Retrieved the 10 closest chunks with a LangChain retriever.
3. Put them in the system prompt and asked `gpt-6-luna` to answer.

### What held it back

- **Chunks could cut across topics,** because splitting was based on size.
- **Search order was final.** Vector similarity is only an approximate measure of relevance, and nothing corrected it.
- **Follow-up questions were searched with old messages attached,** which could pull in unrelated chunks.

### Running Stage 1 again

`answer.py` now contains the Stage 2 code, but the Stage 1 version is still in the Git history. To view it:

```bash
git show c5fd9de:src/qna_rag_pipeline/answer.py
```

To run it, restore that version of `answer.py` and rebuild `vector_db` with `uv run python -m qna_rag_pipeline.ingest`. `ingest.py` is set to the S9 values.

## Stage 2: Advanced RAG without LangChain

This version calls OpenAI, LiteLLM and Chroma directly. The gains come from the new techniques below, not from removing LangChain itself.

### Ingestion

```
documents -> LLM splits and enriches -> embeddings -> preprocessed_db
```

[`ingest_llm.py`](src/qna_rag_pipeline/ingest_llm.py) has three steps:

1. **`fetch_documents`** loads each file with its type and its path relative to the project.
2. **`create_chunks`** asks the LLM to split each document where it makes sense. Five documents are processed at a time. Each chunk has:
   - a **headline**, worded to match likely questions
   - a **summary** that answers common questions
   - the **original text**, which should be copied word for word
3. **`create_embeddings`** embeds all three parts together and stores them in Chroma. The old database is deleted only after the new embeddings are ready.

The prompt suggests a number of chunks based on a target of about 2,000 characters, and asks for an overlap of about 300 characters, to keep S9's values. The LLM can choose differently, so the number of chunks varies between runs. The code prints a warning when a chunk's text isn't an exact copy of the original, but still keeps the chunk.

### Answering

```
question ----------------> vector search (top 20) --+
   |                                                +-> merge -> LLM rerank -> top 10 -> LLM -> answer
   +--> LLM rewrite -----> vector search (top 20) --+
```

[`answer.py`](src/qna_rag_pipeline/answer.py) handles each question in five steps:

1. **Rewrite:** the LLM turns the question and chat history into a short, specific query. For example, "How much does it cost?" after a chat about Carllm can become "How much does Carllm cost?".
2. **Search twice:** the original and rewritten questions each retrieve 20 chunks, in case the rewrite loses a detail.
3. **Merge:** the two lists are combined without repeats, giving 20 to 40 chunks.
4. **Rerank:** the LLM sorts the chunks by relevance to the original question, and the best 10 are kept.
5. **Answer:** the LLM answers using those 10 chunks, each labelled with its source file.

### Comparison

| | Stage 1 | Stage 2 |
|---|---|---|
| Libraries | LangChain, Chroma | OpenAI, LiteLLM, Chroma |
| Chunking | By size | By meaning, using an LLM |
| Chunk content | Original text | Headline, summary and original text |
| Number of chunks | 206 (S9) | 161 |
| Embedding model | `text-embedding-3-large` | `text-embedding-3-large` |
| Search query | User messages joined together | Original and rewritten questions |
| Ranking | Vector similarity | LLM reranking |
| Chunks given to the LLM | 10 | 10 |
| Chat calls per question | 1 | 3 |
| Database | `vector_db` | `preprocessed_db` |

The trade-off is cost and speed: ingestion now needs LLM calls, and each question makes three chat calls instead of one.

## Important files

### `ingest_llm.py`

Builds `preprocessed_db`. Main settings:

| Setting | Value | Purpose |
|---|---|---|
| `MODEL` | `openai/gpt-6-luna` | Splits the documents |
| `embedding_model` | `text-embedding-3-large` | Must match `answer.py` |
| `AVERAGE_CHUNK_SIZE` | 2000 | Used to suggest a number of chunks |

### `answer.py`

The core of the chatbot, used by both the chat UI and the evaluation.

| Function | Purpose |
|---|---|
| `rewrite_query` | Rewrites the question using the chat history |
| `fetch_context_unranked` | Runs one vector search |
| `merge_chunks` | Combines two result lists without repeats |
| `rerank` | Sorts chunks by relevance with the LLM |
| `fetch_context` | Runs the full retrieval and returns the best chunks |
| `make_rag_messages` | Builds the prompt from the chunks, history and question |
| `answer_question` | Returns the answer and the chunks behind it |

Main settings are `RETRIEVAL_K = 20` (chunks per search) and `FINAL_K = 10` (chunks kept after reranking).

### `app.py`

The Gradio chat UI. The conversation is on the left, and the retrieved chunks with their source files are on the right, so you can check where an answer came from.

### `ingest.py`

The Stage 1 ingestion code, kept for comparison. The current app doesn't use it.

### `evaluation/tests.jsonl` and `evaluation/test.py`

`tests.jsonl` has 150 questions, each with expected keywords, a reference answer and a category. `test.py` defines the question format and loads the file.

| Category | Questions |
|---|---|
| `direct_fact` | 70 |
| `temporal` | 20 |
| `spanning` | 20 |
| `comparative` | 10 |
| `numerical` | 10 |
| `relationship` | 10 |
| `holistic` | 10 |

### `evaluation/eval.py`

Calculates the retrieval metrics and runs the LLM judge. It can also evaluate one question from the command line.

### `evaluator.py`

The Gradio evaluation dashboard. It runs all 150 tests and shows average scores, plus charts by category.

## Evaluation

Run the dashboard:

```bash
uv run python -m qna_rag_pipeline.evaluator
```

Or evaluate a single question by its number, from 0 to 149:

```bash
uv run python -m qna_rag_pipeline.evaluation.eval 0
```

A full run makes many API calls. For each question, the retrieval evaluation makes two chat calls, and the answer evaluation makes four, including the judge.

### Retrieval metrics

These are based on the top 10 chunks. A chunk counts as relevant to a keyword if it contains it.

| Metric | Meaning | Best |
|---|---|---|
| **MRR** | How high the first chunk containing each keyword appears. First place scores 1, second 0.5, third 0.33. | 1 |
| **nDCG** | How close the order is to ideal, with relevant chunks at the top. | 1 |
| **Keyword coverage** | Percentage of expected keywords found anywhere in the top 10. | 100% |

### Answer metrics

An LLM judge compares each answer with the reference answer and scores it from 1 to 5.

| Metric | Meaning |
|---|---|
| **Accuracy** | Is the answer factually correct? |
| **Completeness** | Does it include everything in the reference answer? |
| **Relevance** | Does it answer the question without extra information? |

## Benchmarks

### Parameters tested

| Parameter | Values |
|---|---|
| Text splitter | `RecursiveCharacterTextSplitter`, `MarkdownTextSplitter` |
| `chunk_size` | 500 to 2000 |
| `chunk_overlap` | 0 to 300 |
| Embedding model | `all-MiniLM-L6-v2`, `text-embedding-3-small`, `text-embedding-3-large` |
| `RETRIEVAL_K` | 3 to 20 |

### Stage 1 scenarios

| # | Splitter | Chunk size | Overlap | Embedding model | `RETRIEVAL_K` | What it tests |
|---|---|---|---|---|---|---|
| S1 | Recursive | 1000 | 200 | `all-MiniLM-L6-v2` | 10 | Baseline |
| S2 | Markdown | 1000 | 200 (see notes) | `all-MiniLM-L6-v2` | 10 | Splitter only |
| S3 | Recursive | 500 | 100 | `all-MiniLM-L6-v2` | 10 | Smaller chunks |
| S4 | Recursive | 1000 | 0 | `all-MiniLM-L6-v2` | 10 | No overlap |
| S5 | Recursive | 1000 | 200 | `text-embedding-3-small` | 10 | Small OpenAI embedding model |
| S6 | Recursive | 1000 | 200 | `text-embedding-3-large` | 10 | Large OpenAI embedding model |
| S7 | Recursive | 1000 | 200 | `text-embedding-3-large` | 3 | Few chunks (same database as S6) |
| S8 | Recursive | 1000 | 200 | `text-embedding-3-large` | 20 | Many chunks (same database as S6) |
| **S9** | Recursive | 2000 | 300 | `text-embedding-3-large` | 10 | Large chunks with a long-input model |
| S10 | Markdown | 500 | 100 | `text-embedding-3-large` | 10 | Small Markdown chunks with the best embedding model |

### Stage 1 results

| # | Chunks | MRR | nDCG | Coverage | Accuracy | Completeness | Relevance |
|---|---|---|---|---|---|---|---|
| S1 | 413 | 0.7264 | 0.7320 | 90.7% | 4.14 | 4.05 | 4.33 |
| S2 | 393 | 0.7035 | 0.7215 | 90.9% | 4.19 | 4.13 | 4.39 |
| S3 | 884 | 0.7414 | 0.7546 | 92.1% | 4.05 | 3.97 | 4.34 |
| S4 | 393 | 0.7035 | 0.7215 | 90.9% | 4.19 | 4.10 | 4.37 |
| S5 | 413 | 0.8378 | 0.8314 | 95.6% | 4.43 | 4.39 | 4.54 |
| S6 | 413 | 0.8686 | 0.8544 | 96.4% | 4.43 | 4.41 | 4.58 |
| S7 | 413 | 0.8563 | 0.8647 | 90.8% | 4.33 | 4.24 | 4.51 |
| S8 | 413 | 0.8673 | 0.8537 | 96.4% | **4.54** | 4.47 | 4.65 |
| **S9** | 206 | **0.8823** | **0.8721** | **98.3%** | 4.50 | **4.49** | **4.68** |
| S10 | 884 | 0.7616 | 0.7743 | 92.1% | 4.03 | 4.03 | 4.34 |

**Best overall: S9.** It led on every metric except accuracy, where S8 was slightly higher (4.54 against 4.50).

### What Stage 1 showed

- **The embedding model mattered most.** With the same chunks, moving from `all-MiniLM-L6-v2` (S1) to `text-embedding-3-large` (S6) raised MRR from 0.7264 to 0.8686.
- **Larger chunks worked better with the large embedding model.** S9 (2,000 characters) beat S6 (1,000) on every metric, and S10 (500) was far behind both.
- **Too few chunks hurt the answers.** Going from 10 chunks (S6) to 3 (S7) lowered coverage from 96.4% to 90.8%, and all three answer scores fell.

### Stage 2 result

| # | Chunks | MRR | nDCG | Coverage | Accuracy | Completeness | Relevance |
|---|---|---|---|---|---|---|---|
| S9 (best of Stage 1) | 206 | 0.8823 | 0.8721 | 98.3% | 4.50 | 4.49 | 4.68 |
| **S11 (advanced RAG)** | 161 | **0.9560** | **0.9479** | **98.8%** | **4.56** | **4.55** | **4.70** |
| Change | | +0.0737 | +0.0758 | +0.5 points | +0.06 | +0.06 | +0.02 |

- **Ranking improved most.** S11 closed about 60% of the gap between S9 and a perfect score on both MRR and nDCG.
- **Answers improved only slightly.** S9 already found nearly all the expected keywords, so better ordering had less to add.
