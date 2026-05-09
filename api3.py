from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from openai import OpenAI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from contextlib import asynccontextmanager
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
import json
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler


load_dotenv()

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key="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"
)


DATA_FOLDER = r"C:\Visa-data"

user_last_request = {}

conversation_memory={}
CHAT_HISTORY_FILE="chat_history.json"

index_lock = threading.Lock()

class FileChangeHandler(FileSystemEventHandler):

    def on_modified(self, event):

        if not event.is_directory:

            print(f"File changed: {event.src_path}")

            threading.Thread(
                target=index_data
            ).start()

    def on_created(self, event):

        if not event.is_directory:

            print(f"New file added: {event.src_path}")

            threading.Thread(
                target=index_data
            ).start()

    def on_deleted(self, event):

        if not event.is_directory:

            print(f"File deleted: {event.src_path}")

            threading.Thread(
                target=index_data
            ).start()
embed_model = None
collection = None
chroma_client = None

@asynccontextmanager
async def lifespan(app: FastAPI):

    global embed_model
    global collection
    global chroma_client

    print("Starting Production RAG System...")


    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    chroma_client = chromadb.PersistentClient(
        path="./db"
    )

    collection = chroma_client.get_or_create_collection(
        name="visa_data"
    )

    # Index documents in background
    loop = asyncio.get_event_loop()

    await loop.run_in_executor(
        None,
        index_data
    )

    event_handler = FileChangeHandler()

    observer = Observer()

    observer.schedule(
        event_handler,
        path=DATA_FOLDER,
        recursive=False
    )

    observer.start()

    print("File monitoring started...")

    print("RAG System Ready")

    yield
    observer.stop()
    observer.join()

    print("Shutting down server...")

app = FastAPI(
    title="Visa RAG API",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Question(BaseModel):
    message: str

def check_rate_limit(user_ip):

    now = time()

    if user_ip in user_last_request:

        if now - user_last_request[user_ip] < 1:
            return False

    user_last_request[user_ip] = now

    return True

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

    global collection
    global embed_model

    with index_lock:

        print("Indexing documents...")

        documents = load_all_files()

        chunks = []

        for doc in documents:
            chunks.extend(split_text(doc))

        if len(chunks) == 0:

            print("No documents found")

            return

        embeddings = embed_model.encode(
            chunks,
            show_progress_bar=True
        ).tolist()

        # Remove old data
        try:

            existing = collection.get()

            if existing["ids"]:
                collection.delete(ids=existing["ids"])

        except Exception as e:

            print(f"Delete warning: {e}")

        collection.upsert(
            documents=chunks,
            embeddings=embeddings,
            ids=[str(i) for i in range(len(chunks))]
        )

        print("Index updated successfully")

@lru_cache(maxsize=100)

def cached_retrieve(query):

    global collection
    global embed_model

    query_embedding = embed_model.encode(
        [query]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )

    documents = results.get(
        "documents",
        [[]]
    )

    if not documents or not documents[0]:

        return "No relevant context found."

    return " ".join(documents[0])


def llm_response(user_query: str, user_ip: str):

    try:

        context = cached_retrieve(user_query)

        previous_conversation=get_conversation_history(user_ip)

        completion = client.chat.completions.create(

            model="Qwen/Qwen2.5-7B-Instruct",

            messages=[

                {
                    "role": "system",
                    "content": (
                        "You are a professional visa assistant. "
                        "Use previous conversation if relevent"
                        "Answer ONLY using the provided context. "
                    )
                },

                {
                    "role": "user",
                    "content": (
                        f"Previous Conversation :\n{previous_conversation}\n\n"
                        f"Knowledge Base Context :\n{context}\n\n"
                        f"Current Question:\n{user_query}"
                    )
                }
            ],

            temperature=0.3,
            max_tokens=300,
            timeout=20
        )
        answer = completion.choices[0].message.content

        if user_ip not in conversation_memory:
            conversation_memory[user_ip] = []

        conversation_memory[user_ip].append({
            "user": user_query,
            "assistant": answer
        })

        save_chat(user_ip, user_query, answer)

        return answer

    except Exception as e:

        print(f"LLM Error: {e}")

        return (
            "The AI service is currently unavailable."
            "Please try again later."
        )

async def run_llm(query, user_ip):

    loop = asyncio.get_event_loop()

    return await loop.run_in_executor(
        None,
        llm_response,
        query,
        user_ip
    )

def save_chat(user_ip, user_message, bot_response):

    chat_entry = {
        "user_ip": user_ip,
        "user_message": user_message,
        "bot_response": bot_response
    }

    existing_data = []

    if os.path.exists(CHAT_HISTORY_FILE):

        try:
            with open(CHAT_HISTORY_FILE, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
        except:
            existing_data = []

    existing_data.append(chat_entry)

    with open(CHAT_HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(existing_data, f, indent=4, ensure_ascii=False)

def get_conversation_history(user_ip):

    if user_ip not in conversation_memory:
        conversation_memory[user_ip] = []

    history = conversation_memory[user_ip]

    formatted_history = ""

    for chat in history[-5:]:

        formatted_history += (
            f"User: {chat['user']}\n"
            f"Assistant: {chat['assistant']}\n"
        )

    return formatted_history
@app.get("/")

async def home():

    return {
        "status": "Production RAG system running"
    }

@app.post("/chat")

async def chat(q: Question, request: Request):

    user_ip = request.client.host

    if not check_rate_limit(user_ip):

        raise HTTPException(
            status_code=429,
            detail="Too many requests"
        )

    # Empty validation
    if len(q.message.strip()) == 0:

        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    # Length validation
    if len(q.message) > 1000:

        raise HTTPException(
            status_code=400,
            detail="Message too long"
        )

    answer = await run_llm(q.message, user_ip)

    return {
        "response": answer
    }