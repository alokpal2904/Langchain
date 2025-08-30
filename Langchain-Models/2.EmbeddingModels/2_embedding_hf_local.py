from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
load_dotenv()


embedding = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')

# text = "Delhi is the capital of India"

documents = [
    "Virat Kohli is The fastest batsman to score 8,000, 9,000, 10,000, 11,000 and 12,000 runs in ODI cricket.",
    "MS Dhoni is The only captain to win all three major ICC trophies (T20 WC 2007, ODI WC 2011, Champions Trophy 2013).",
    "Sachin Tendulkar is The first cricketer ever to score 100 international centuries.",
    "Rohit Sharma is The only player with three ODI double centuries, including the highest (264).",
    "Jasprit Bumrah is Indian first bowler to take a Test hat-trick overseas (vs West Indies, 2019)."
]

query = "Tell me about Jasprit BOOm"
doc_embeddings = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)
scores = cosine_similarity([query_embedding],doc_embeddings)[0]

index, score = sorted(list(enumerate(scores)),key= lambda x: x[1])[-1]

print(scores)
print(query)
print(documents[index])
print("Similarity score is : ", score)