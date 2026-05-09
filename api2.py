from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import os
import glob
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import pandas as pd
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
load_dotenv()
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.getenv("Your_api_key"),
)
class Question(BaseModel):
    message: str
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.Client(
    settings=chromadb.config.Settings(
        persist_directory="./db"
    )
)
collection = chroma_client.get_or_create_collection(name="visa_data")
Visa_Folder= "data"
def load_txt(file):
    with open(file, "r", encoding="utf-8") as f:
        return f.read()
def load_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text
def load_csv(file):
    df = pd.read_csv(file)
    return df.to_string()
def load_all_files():
    all_text = []
    for file in glob.glob(f"{Visa_Folder}/*"):
        if file.endswith(".txt"):
            all_text.append(load_txt(file))
        elif file.endswith(".pdf"):
            all_text.append(load_pdf(file))
        elif file.endswith(".csv"):
            all_text.append(load_csv(file))
    return all_text
def split_text(text, chunk_size=300):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
def index_data():
    documents = load_all_files()
    chunks = []
    for doc in documents:
        chunks.extend(split_text(doc))

    if len(chunks) == 0:
        return

    embeddings = embed_model.encode(chunks).tolist()

    collection.upsert(
        documents=chunks,
        embeddings=embeddings,
        ids=[str(i) for i in range(len(chunks))]
    )

    chroma_client.persist()


# Run once at startup
index_data()
def retrieve(query, k=3):
    query_embedding = embed_model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=k
    )
    return " ".join(results["documents"][0])
def llm_response(user_query: str):
    context = retrieve(user_query)
    completion = client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        messages=[
            {
                "role": "system",
                "content": "You are a visa assistant. Answer only from the given context."
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {user_query}"
            }
        ],
        temperature=0.5,
        max_tokens=300
    )
    return completion.choices[0].message.content
@app.get("/")
def home():
    return {"status": "RAG system running"}
@app.post("/chat")
async def chat(q: Question):
    return {"response": await llm_response(q.message)}
@app.post("/reload")
def reload_data():
    index_data()
    return {"status": "Data reloaded successfully"}
