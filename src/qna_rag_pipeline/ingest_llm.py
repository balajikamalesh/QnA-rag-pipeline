from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from chromadb import PersistentClient
from tqdm import tqdm
from litellm import completion


load_dotenv(override=True)

MODEL = "openai/gpt-6-luna"

ROOT = Path(__file__).parent.parent.parent
DB_NAME = str(ROOT / "preprocessed_db")
collection_name = "docs"
embedding_model = "text-embedding-3-large"
KNOWLEDGE_BASE_PATH = ROOT / "knowledge-base"
AVERAGE_CHUNK_SIZE = 2000

openai = OpenAI()


class Result(BaseModel):
    page_content: str
    metadata: dict


class Chunk(BaseModel):
    headline: str = Field(description="A brief heading for this chunk, typically a few words, that is most likely to be surfaced in a query")
    summary: str = Field(description="A few sentences summarizing the content of this chunk to answer common questions. Use only facts stated in the original text")
    original_text: str = Field(description="The original text of this chunk from the provided document, exactly as is, not changed in any way")

    def as_result(self, document):
        metadata = {"source": document["source"], "type": document["type"]}
        return Result(page_content=self.headline + "\n\n" + self.summary + "\n\n" + self.original_text, metadata=metadata)


class Chunks(BaseModel):
    chunks: list[Chunk]


def fetch_documents():
    """A homemade version of the LangChain DirectoryLoader"""

    documents = []

    for folder in sorted(KNOWLEDGE_BASE_PATH.iterdir()):
        doc_type = folder.name
        for file in sorted(folder.rglob("*.md")):
            with open(file, "r", encoding="utf-8") as f:
                documents.append({"type": doc_type, "source": file.relative_to(ROOT).as_posix(), "text": f.read()})

    print(f"Loaded {len(documents)} documents")
    return documents
