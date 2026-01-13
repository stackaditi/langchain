from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001",embedding_dimension=32)

documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

query = 'Tell me about a bowler popularly known as boom boom'

doc_vector = embeddings.embed_documents(documents)
query_vector = embeddings.embed_query(query)

scores = cosine_similarity([query_vector],doc_vector)[0]

index,score = (sorted(list(enumerate(scores)),key = lambda x:x[1])[-1])

print(documents[index])

print("Similarity score is:",score)