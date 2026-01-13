from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()
llm = GoogleGenerativeAI(model='gpt4.1')
result=llm.invoke("What is the capital of india")
print(result)