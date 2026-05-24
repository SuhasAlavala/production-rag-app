from openai import OpenAI
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv

load_dotenv()

client = OpenAI()

EMBED_MODEL = "text-embedding-3-large"
EMDED_DIM = 3072

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)

def load_and_chunk_pdf(path: str):
    reader = PDFReader()
    documents = reader.load_data(file=path)
    texts = [doc.text for doc in documents if getattr(doc, "text", None)]
    chunks = []
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(input=texts, model=EMBED_MODEL)
    return [d.embedding for d in response.data]