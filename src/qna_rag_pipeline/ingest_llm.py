# Builds the Chroma database that answer.py searches, without LangChain.
#
# Steps:
#   1. fetch_documents: load the Markdown files from knowledge-base
#   2. create_chunks: ask an LLM to split each document into overlapping chunks,
#      adding a headline and a summary to each one
#   3. create_embeddings: embed the chunks and store them in Chroma
#
# Re-run this after changing the documents or the code in this file.
# Each run makes one LLM call per document and replaces the whole database.

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from chromadb import PersistentClient
from tqdm import tqdm
from litellm import completion


load_dotenv(override=True)

# Splits the documents into chunks. LiteLLM format: provider/model
MODEL = "openai/gpt-6-luna"

# Project root: this file is in src/qna_rag_pipeline, three levels down
ROOT = Path(__file__).parent.parent.parent
# answer.py must use the same folder, collection name and embedding model
DB_NAME = str(ROOT / "preprocessed_db")
collection_name = "docs"
embedding_model = "text-embedding-3-large"
KNOWLEDGE_BASE_PATH = ROOT / "knowledge-base"
# Target size in characters, only used to suggest a number of chunks to the LLM
AVERAGE_CHUNK_SIZE = 2000

openai = OpenAI()


# A chunk in the form that gets stored: the text to embed, plus its metadata
class Result(BaseModel):
    page_content: str
    metadata: dict


# Structured output: the LLM fills in these fields, guided by each description
class Chunk(BaseModel):
    headline: str = Field(description="A brief heading for this chunk, typically a few words, that is most likely to be surfaced in a query")
    summary: str = Field(description="A few sentences summarizing the content of this chunk to answer common questions. Use only facts stated in the original text")
    original_text: str = Field(description="The original text of this chunk from the provided document, exactly as is, not changed in any way")

    # Join all three parts, so the headline and summary are embedded and searchable too
    def as_result(self, document):
        metadata = {"source": document["source"], "type": document["type"]}
        return Result(page_content=self.headline + "\n\n" + self.summary + "\n\n" + self.original_text, metadata=metadata)


# Wrapper, so the LLM can return all the chunks of a document in one reply
class Chunks(BaseModel):
    chunks: list[Chunk]


def fetch_documents():
    """A homemade version of the LangChain DirectoryLoader"""

    documents = []

    for folder in sorted(KNOWLEDGE_BASE_PATH.iterdir()):
        # Each subfolder name (company, products, ...) is the document type
        doc_type = folder.name
        for file in sorted(folder.rglob("*.md")):
            # Store the path relative to the project, so it does not reveal local folder names
            with open(file, "r", encoding="utf-8") as f:
                documents.append({"type": doc_type, "source": file.relative_to(ROOT).as_posix(), "text": f.read()})

    print(f"Loaded {len(documents)} documents")
    return documents


# Ask for overlapping chunks, so text near a boundary keeps its surrounding context
def make_prompt(document):
    # Only a suggestion: the LLM can return more or fewer chunks
    how_many = (len(document["text"]) // AVERAGE_CHUNK_SIZE) + 1
    return f"""
You take a document and you split the document into overlapping chunks for a KnowledgeBase.

The document is from the shared drive of a company called Insurellm.
The document is of type: {document["type"]}
The document has been retrieved from: {document["source"]}

A chatbot will use these chunks to answer questions about the company.
You should divide up the document as you see fit, being sure that the entire document is returned in the chunks - don't leave anything out.
This document should probably be split into {how_many} chunks, but you can have more or less as appropriate.
Every chunk after the first must overlap with the one before it: start its original text by repeating roughly the last 50 words (about 300 characters) of the previous chunk's original text, word for word.

For each chunk, you should provide a headline, a summary, and the original text of the chunk.
Together your chunks should represent the entire document with overlap.

Here is the document:

{document["text"]}

Respond with the chunks.
"""


def make_messages(document):
    return [
        {"role": "user", "content": make_prompt(document)},
    ]


def normalize(text):
    """Collapse whitespace, so only real wording changes count as differences"""
    return " ".join(text.split())


# Split one document into chunks with a single LLM call
def process_document(document):
    messages = make_messages(document)
    # response_format makes the LLM reply with JSON that matches the Chunks model
    response = completion(model=MODEL, extra_body={"reasoning_effort": "none"}, messages=messages, response_format=Chunks, num_retries=3)
    reply = response.choices[0].message.content
    doc_as_chunks = Chunks.model_validate_json(reply).chunks
    # Warn if the LLM changed the original wording; the chunk is still kept
    for chunk in doc_as_chunks:
        if normalize(chunk.original_text) not in normalize(document["text"]):
            print(f"Not an exact copy: {document['source']} - {chunk.headline}")
    return [chunk.as_result(document) for chunk in doc_as_chunks]


# Process 5 documents at a time; executor.map keeps the results in document order
def create_chunks(documents):
    chunks = []
    with ThreadPoolExecutor(max_workers=5) as executor:
        for result in tqdm(executor.map(process_document, documents), total=len(documents)):
            chunks.extend(result)
    return chunks


def create_embeddings(chunks):
    texts = [chunk.page_content for chunk in chunks]
    vectors = []
    # Embed in batches of 100 to keep each request small
    for i in range(0, len(texts), 100):
        emb = openai.embeddings.create(model=embedding_model, input=texts[i:i + 100]).data
        vectors.extend(e.embedding for e in emb)

    # Delete the old database only once the new embeddings are ready
    if Path(DB_NAME).exists():
        shutil.rmtree(DB_NAME)

    chroma = PersistentClient(path=DB_NAME)
    collection = chroma.create_collection(collection_name)

    # Chroma needs a unique string id for every chunk
    ids = [str(i) for i in range(len(chunks))]
    metas = [chunk.metadata for chunk in chunks]

    collection.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metas)
    print(f"Vectorstore created with {collection.count()} chunks")


if __name__ == "__main__":
    documents = fetch_documents()
    chunks = create_chunks(documents)
    create_embeddings(chunks)
