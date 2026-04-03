import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY") or "")

print("Listing supported models:")
for model in client.models.list().data:
    print(f"Name: {model.id}")
