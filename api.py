from pydantic import BaseModel
from openai import OpenAI
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import os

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
    api_key=os.getenv("HF_API_KEY"),#Create a token from Hugging Face
)

class Question(BaseModel):
    message: str
File_Path = "visa_data.txt"
if not os.path.exists(File_Path):
    with open(File_Path, "w", encoding="utf-8") as f:
        f.write("Visa Processing Chat History\n")

def llm_response(user_query: str):
    try:
        with open(File_Path, "a", encoding="utf-8") as f:
            f.write(f"\nUser: {user_query}\n")
        with open(File_Path, "r", encoding="utf-8") as f:
            knowledge = f.read()[-2000:]
        completion = client.chat.completions.create(
            model="Qwen/Qwen2.5-7B-Instruct",
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful visa processing assistant. Answer only visa-related queries clearly using the provided context."
                },
                {
                    "role": "user",
                    "content": f"Context history:\n{knowledge}\n\nNew Question: {user_query}"
                }
            ],
            temperature=0.7,
            max_tokens=400
        )
        response = completion.choices[0].message.content
        with open(File_Path,"a", encoding="utf-8") as f:
            f.write(f"AI: {response}\n")
        return response
    except Exception as e:
        print(f"Error calling AI Provider: {e}")
        return "System Error: I am having trouble connecting to the AI provider. Please check your API key permissions."

@app.get("/")
def read_root():
    return {"status": "online", "message": "Visa Assistant Server is running!"}

@app.post("/chat")
def chat_api(question: Question):
    answer = llm_response(question.message)
    return {"response": answer}
