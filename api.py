from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from openai import OpenAI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import os
import glob
import asyncio
import threading
from functools import lru_cache
from time import time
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
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key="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",
)
class Question(BaseModel):
    message: str
user_last_request = {}

def check_rate_limit(user_ip):
    now = time()
    if user_ip in user_last_request:
        if now - user_last_request[user_ip] < 1:
            return False

    user_last_request[user_ip] = now
    return True
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

chroma_client = chromadb.Client(
    settings=chromadb.config.Settings(
        persist_directory="./db"
    )
)

collection = chroma_client.get_or_create_collection(name="visa_data")

DATA_FOLDER = r"C:\Visa-data"
index_lock = threading.Lock()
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

    if not os.path.exists(DATA_FOLDER):
        os.makedirs(DATA_FOLDER)

    for file in glob.glob(f"{DATA_FOLDER}/*"):

        try:
            if file.endswith(".txt"):
                all_text.append(load_txt(file))

            elif file.endswith(".pdf"):
                all_text.append(load_pdf(file))

            elif file.endswith(".csv"):
                all_text.append(load_csv(file))

        except Exception as e:
            print(f"Error loading file {file}: {e}")

    return all_text

def split_text(text, chunk_size=300):
    return [
        text[i:i + chunk_size]
        for i in range(0, len(text), chunk_size)
    ]

def index_data():

    with index_lock:

        documents = load_all_files()

        chunks = []

        for doc in documents:
            chunks.extend(split_text(doc))

        if len(chunks) == 0:
            print("No documents found")
            return

        embeddings = embed_model.encode(chunks).tolist()

        # Clear old data
        try:
            existing = collection.get()

            if existing["ids"]:
                collection.delete(ids=existing["ids"])

        except:
            pass

        collection.upsert(
            documents=chunks,
            embeddings=embeddings,
            ids=[str(i) for i in range(len(chunks))]
        )

        chroma_client.persist()

        print("Index updated successfully")

@app.on_event("startup")
async def startup_event():

    loop = asyncio.get_event_loop()

    await loop.run_in_executor(None, index_data)

@lru_cache(maxsize=100)
def cached_retrieve(query):

    query_embedding = embed_model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )

    documents = results.get("documents", [[]])

    if not documents or not documents[0]:
        return "No relevant context found."

    return " ".join(documents[0])

def llm_response(user_query: str):

    try:

        context = cached_retrieve(user_query)

        completion = client.chat.completions.create(
            model="Qwen/Qwen2.5-7B-Instruct",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a professional visa assistant. "
                        "Answer clearly using only the provided context."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"Context:\n{context}\n\n"
                        f"Question:\n{user_query}"
                    )
                }
            ],
            temperature=0.4,
            max_tokens=300,
            timeout=20
        )

        return completion.choices[0].message.content

    except Exception as e:

        print(f"LLM Error: {e}")

        return (
            "The AI service is currently unavailable. "
            "Please try again later."
        )

async def run_llm(query):

    loop = asyncio.get_event_loop()

    return await loop.run_in_executor(
        None,
        llm_response,
        query
    )

@app.get("/")
async def home():
    return {
        "status": "Production RAG system running"
    }

@app.post("/chat")
async def chat(q: Question, request: Request):

    # Rate limiting
    user_ip = request.client.host

    if not check_rate_limit(user_ip):
        raise HTTPException(
            status_code=429,
            detail="Too many requests"
        )

    # Validation
    if len(q.message.strip()) == 0:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    if len(q.message) > 1000:
        raise HTTPException(
            status_code=400,
            detail="Message too long"
        )

    answer = await run_llm(q.message, user_ip)

    return {
        "response": answer
    }

@app.post("/reload")
async def reload_data():

    loop = asyncio.get_event_loop()

    await loop.run_in_executor(
        None,
        index_data
    )

    return {
        "status": "Knowledge base updated successfully"
    }