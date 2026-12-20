# Benchmark
- vary the following and perform the bench mark
 - text_splitter - "MarkdownTextSplitter" or "RecursiveCharacterTextSplitter"
 - chunk_size - 500 to 2000
 - chunk_overlap - 0 to 300
 - embedding_model - text-embedding-3-large, text-embedding-3-small and all-MiniLM-L6-v2
 - RETRIEVAL_K - 3 to 20

=======================================BEFORE ADVANCED RAG=====================================
##	Splitter	chunk_size	chunk_overlap	Embedding-model	        RETRIEVAL_K	    What it tests
S1	Recursive	1000	    200	            all-MiniLM-L6-v2	    10	            Baseline (MRR 0.726 from earlier)
S2	Markdown	1000	    200	            all-MiniLM-L6-v2	    10	            Splitter only
S3	Recursive	500	        100	            all-MiniLM-L6-v2	    10	            Smaller chunks
S4	Recursive	1000	    0	            all-MiniLM-L6-v2	    10	            No overlap
S5	Recursive	1000	    200	            text-embedding-3-small	10	            Embedding: small OpenAI model
S6	Recursive	1000	    200	            text-embedding-3-large	10	            Embedding: large OpenAI model
S7	Recursive	1000	    200	            text-embedding-3-large	3	            Few chunks (same database as S6)
S8	Recursive	1000	    200	            text-embedding-3-large	20	            Many chunks (same database as S6)
S9	Recursive	2000	    300	            text-embedding-3-large	10	            Large chunks with a long-input model
S10	Markdown	500	        100	            text-embedding-3-large	10	            Small Markdown chunks with the best embedding

## Results

### S1 — 413 Chunks
- **Retrieval Evaluation**
  - MRR: 0.7264
  - nDCG: 0.7320
  - Keyword Coverage: 90.7%
- **Answer Evaluation**
  - Accuracy: 4.14/5
  - Completeness: 4.05/5
  - Relevance: 4.33/5

### S2 — 393 Chunks
- **Retrieval Evaluation**
  - MRR: 0.7035
  - nDCG: 0.7215
  - Keyword Coverage: 90.9%
- **Answer Evaluation**
  - Accuracy: 4.19/5
  - Completeness: 4.13/5
  - Relevance: 4.39/5

### S3 - 884 chunks
- **Retrieval Evaluation**
  - MRR: 0.7414
  - nDCG: 0.7546
  - Keyword Coverage: 92.1%
- **Answer Evaluation**
  - Accuracy: 4.05/5
  - Completeness: 3.97/5
  - Relevance: 4.34/5

### S4 - 393 chunks 
- **Retrieval Evaluation**
  - MRR: 0.7035
  - nDCG: 0.7215
  - Keyword Coverage: 90.9%
- **Answer Evaluation**
  - Accuracy: 4.19/5
  - Completeness: 4.10/5
  - Relevance: 4.37/5

### S5 - 413 chunks
- **Retrieval Evaluation**
  - MRR: 0.8378
  - nDCG: 0.8314
  - Keyword Coverage: 95.6%
- **Answer Evaluation**
  - Accuracy: 4.43/5
  - Completeness: 4.39/5
  - Relevance: 4.54/5

### S6 - 413 chunks
- **Retrieval Evaluation**
  - MRR: 0.8686
  - nDCG: 0.8544
  - Keyword Coverage: 96.4%
- **Answer Evaluation**
  - Accuracy: 4.43/5
  - Completeness: 4.41/5
  - Relevance: 4.58/5

### S7 - 413 chunks
- **Retrieval Evaluation**
  - MRR: 0.8563
  - nDCG: 0.8647
  - Keyword Coverage: 90.8%
- **Answer Evaluation**
  - Accuracy: 4.33/5
  - Completeness: 4.24/5
  - Relevance: 4.51/5

### S8 - 413 chunks
- **Retrieval Evaluation**
  - MRR: 0.8673
  - nDCG: 0.8537
  - Keyword Coverage: 96.4%
- **Answer Evaluation**
  - Accuracy: 4.54/5
  - Completeness: 4.47/5
  - Relevance: 4.65/5

### S9 - 206 chunks
- **Retrieval Evaluation**
  - MRR: 0.8823
  - nDCG: 0.8721
  - Keyword Coverage: 98.3%
- **Answer Evaluation**
  - Accuracy: 4.50/5
  - Completeness: 4.49/5
  - Relevance: 4.68/5

### S10 - 884 chunks
- **Retrieval Evaluation**
  - MRR: 0.7616
  - nDCG: 0.7743
  - Keyword Coverage: 92.1%
- **Answer Evaluation**
  - Accuracy: 4.03/5
  - Completeness: 4.03/5
  - Relevance: 4.34/5

## Best overall pick
- S9

=======================================AFTER ADVANCED RAG=====================================

### S10 - 161 chunks
- **Retrieval Evaluation**
  - MRR: 0.9560
  - nDCG: 0.9479
  - Keyword Coverage: 98.8%
- **Answer Evaluation**
  - Accuracy: 4.56/5
  - Completeness: 4.55/5
  - Relevance: 4.70/5