# Answers questions about Insurellm using RAG, without LangChain.
#
# Flow for each question:
#   1. Rewrite the question using the chat history
#   2. Search Chroma with both the original and the rewritten question
#   3. Merge the two result lists, without repeats
#   4. Ask the LLM to rerank the chunks and keep the best ones
#   5. Answer the question using those chunks as context
#
# Run ingest_llm.py first: it creates the database this file reads.

from openai import OpenAI
from dotenv import load_dotenv
from chromadb import PersistentClient
from litellm import completion
from pydantic import BaseModel, Field
from pathlib import Path
from tenacity import retry, wait_exponential


load_dotenv(override=True)

# Used for rewriting, reranking and answering. LiteLLM format: provider/model
MODEL = "openai/gpt-6-luna"
# MODEL = "groq/openai/gpt-oss-120b"
# Must be the same folder and collection name that ingest_llm.py writes to
DB_NAME = str(Path(__file__).parent.parent.parent / "preprocessed_db")
KNOWLEDGE_BASE_PATH = Path(__file__).parent.parent / "knowledge-base"
SUMMARIES_PATH = Path(__file__).parent.parent / "summaries"

collection_name = "docs"
# Must be the same embedding model that ingest_llm.py uses
embedding_model = "text-embedding-3-large"
# Wait between retries: grows exponentially, from 10 up to 240 seconds
wait = wait_exponential(multiplier=1, min=10, max=240)

openai = OpenAI()

chroma = PersistentClient(path=DB_NAME)
# Creates an empty collection if ingestion has not been run, so searches would find nothing
collection = chroma.get_or_create_collection(collection_name)

# Chunks to fetch from Chroma per search
RETRIEVAL_K = 20
# Chunks to keep after reranking, passed to the LLM as context
FINAL_K = 10

# {context} is filled with the retrieved chunks in make_rag_messages
SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
Your answer will be evaluated for accuracy, relevance and completeness, so make sure it only answers the question and fully answers it.
If you don't know the answer, say so.
For context, here are specific extracts from the Knowledge Base that might be directly relevant to the user's question:
{context}

With this context, please answer the user's question. Be accurate, relevant and complete.
"""


# A retrieved chunk. app.py and eval.py read page_content and metadata from it
class Result(BaseModel):
    page_content: str
    metadata: dict


# Structured output for the reranker: the LLM must reply with a list of chunk ids
class RankOrder(BaseModel):
    order: list[int] = Field(
        description="The order of relevance of chunks, from most relevant to least relevant, by chunk id number"
    )


# Vector search order is only approximate, so ask the LLM to sort the chunks by relevance.
# Note: @retry has no stop condition, so it retries on any error until the call succeeds
@retry(wait=wait)
def rerank(question, chunks):
    system_prompt = """
You are a document re-ranker.
You are provided with a question and a list of relevant chunks of text from a query of a knowledge base.
The chunks are provided in the order they were retrieved; this should be approximately ordered by relevance, but you may be able to improve on that.
You must rank order the provided chunks by relevance to the question, with the most relevant chunk first.
Reply only with the list of ranked chunk ids, nothing else. Include all the chunk ids you are provided with, reranked.
"""
    user_prompt = f"The user has asked the following question:\n\n{question}\n\nOrder all the chunks of text by relevance to the question, from most relevant to least relevant. Include all the chunk ids you are provided with, reranked.\n\n"
    user_prompt += "Here are the chunks:\n\n"
    # Number the chunks from 1 so the LLM can refer to them by id
    for index, chunk in enumerate(chunks):
        user_prompt += f"# CHUNK ID: {index + 1}:\n\n{chunk.page_content}\n\n"
    user_prompt += "Reply only with the list of ranked chunk ids, nothing else."
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    response = completion(model=MODEL, messages=messages, response_format=RankOrder)
    reply = response.choices[0].message.content
    order = RankOrder.model_validate_json(reply).order
    # Ids start at 1 but list positions start at 0
    return [chunks[i - 1] for i in order]


# Build the message list: system prompt with context, then the chat history, then the question
def make_rag_messages(question, history, chunks):
    # Include each chunk's source file so the LLM knows where it came from
    context = "\n\n".join(
        f"Extract from {chunk.metadata['source']}:\n{chunk.page_content}" for chunk in chunks
    )
    system_prompt = SYSTEM_PROMPT.format(context=context)
    return (
        [{"role": "system", "content": system_prompt}]
        + history
        + [{"role": "user", "content": question}]
    )


# Makes follow-up questions searchable, e.g. "How much does it cost?" -> "How much does Carllm cost?"
@retry(wait=wait)
def rewrite_query(question, history=None):
    """Rewrite the user's question to be a more specific question that is more likely to surface relevant content in the Knowledge Base."""
    if history is None:
        history = []

    message = f"""
You are in a conversation with a user.
You are about to look up information in a Knowledge Base to answer the user's question.

This is the history of your conversation so far with the user:
{history}

And this is the user's current question:
{question}

Since the conversation is contextual, understand the meaning of the user question and add details based on the history.
Condense everything in a single contextually-rich VERY short and specific question, most likely to surface content.

EXAMPLE:
user: Who is the founder? -> Query: who is the founder?
assistant: The founder is FooBar
user: What role covers? -> Query: What role FooBar covers?
...

IMPORTANT: Respond ONLY with the precise knowledgebase query, nothing else.
"""
    response = completion(model=MODEL, messages=[{"role": "system", "content": message}])
    return response.choices[0].message.content


# Combine two result lists: keep all of the first, then add only new chunks from the second
def merge_chunks(chunks, reranked):
    merged = chunks[:]
    existing = [chunk.page_content for chunk in chunks]
    for chunk in reranked:
        if chunk.page_content not in existing:
            merged.append(chunk)
    return merged


# Vector search: return the RETRIEVAL_K chunks closest in meaning to the question
def fetch_context_unranked(question):
    query = openai.embeddings.create(model=embedding_model, input=[question]).data[0].embedding
    # Pass our own embedding; with query_texts Chroma would use its default embedding model
    results = collection.query(query_embeddings=[query], n_results=RETRIEVAL_K)
    chunks = []
    # Chroma returns one result list per query; we sent one query, so take [0]
    for result in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append(Result(page_content=result[0], metadata=result[1]))
    return chunks


# Full retrieval: rewrite, search twice, merge, rerank, then keep the best FINAL_K chunks
def fetch_context(original_question, history=None):
    rewritten_question = rewrite_query(original_question, history)
    print(rewritten_question)
    # Search with both versions, in case the rewrite loses a detail from the original
    chunks1 = fetch_context_unranked(original_question)
    chunks2 = fetch_context_unranked(rewritten_question)
    chunks = merge_chunks(chunks1, chunks2)
    reranked = rerank(original_question, chunks)
    return reranked[:FINAL_K]


# Main entry point, used by app.py and eval.py
@retry(wait=wait)
def answer_question(question: str, history: list[dict] = []) -> tuple[str, list]:
    """
    Answer a question using RAG and return the answer and the retrieved context
    """
    chunks = fetch_context(question, history)
    messages = make_rag_messages(question, history, chunks)
    response = completion(model=MODEL, messages=messages)
    return response.choices[0].message.content, chunks
