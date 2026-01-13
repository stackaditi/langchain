from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash",temperature=1.5,max_completion_tokens=10)

result = model.invoke("Write a five line poem on cricket")
print(result.content)

