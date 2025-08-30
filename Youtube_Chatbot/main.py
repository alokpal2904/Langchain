from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser


import yt_dlp
import re
import os
import requests
import json

load_dotenv()

model= ChatOpenAI(
    model="openai/gpt-3.5-turbo",       # Example GPT model on OpenRouter
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",   # OpenRouter endpoint
)

video_id = "Gfr50f6ZBvo" # only the ID, not full URL


def get_formatted_transcript(video_id):
    ydl_opts = {
        'skip_download': True,
        'writesubtitles': True,
        'writeautomaticsub': True,
        'subtitlesformat': 'json3',
        'subtitleslangs': ['en'],
        'quiet': True,
    }
    
    url = f"https://www.youtube.com/watch?v={video_id}"
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            
            if 'subtitles' in info or 'automatic_captions' in info:
                subtitles = info.get('subtitles', {})
                automatic = info.get('automatic_captions', {})
                all_subs = {**subtitles, **automatic}
                
                if 'en' in all_subs:
                    subtitle_url = all_subs['en'][0]['url']
                    response = requests.get(subtitle_url)
                    
                    if response.status_code == 200:
                        caption_data = response.json()
                        return format_transcript(caption_data)
        return None
        
    except Exception as e:
        print(f"Error: {e}")
        return None

def format_transcript(caption_data):
    """Format transcript in the desired output style"""
    formatted_lines = []
    
    for event in caption_data.get('events', []):
        if 'segs' in event and 'tStartMs' in event and 'dDurationMs' in event:
            # Combine all text segments
            full_text = ''.join(seg.get('utf8', '') for seg in event['segs']).strip()
            
            if full_text and full_text != '\n':
                # Convert milliseconds to seconds
                start = event['tStartMs'] / 1000
                duration = event['dDurationMs'] / 1000
                
                formatted_lines.append({
                    'text': full_text,
                    'start': round(start, 3),
                    'duration': round(duration, 3)
                })
    
    return formatted_lines

# Usage

transcript = get_formatted_transcript(video_id)
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = []

if transcript:
    # Flatten to plain text
    plain_text = " ".join([entry['text'] for entry in transcript])
    
    # Save plain text to file
    with open('transcript.txt', 'w', encoding='utf-8') as f:
        f.write(plain_text)
    
    # print("Plain text transcript saved to 'transcript.txt'")
    # print(f"\nPreview (first 500 characters):")
    # print(plain_text[:500] + "..." if len(plain_text) > 500 else plain_text)
    
    # Split the text
    chunks = splitter.split_text(plain_text)
    # print(f"\nNumber of chunks created: {len(chunks)}")
    
    # Print first few chunks to verify
    # for i, chunk in enumerate(chunks[:3]):
    #     print(f"\n--- Chunk {i+1} ---")
    #     print(chunk[:200] + "..." if len(chunk) > 200 else chunk)
    
else:
    print("Could not retrieve transcript.")

# print(f"\nFinal chunks variable length: {len(chunks)}")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = FAISS.from_texts(chunks, embeddings)

# print(vector_store.index_to_docstore_id)

retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

print(retriever)

# retriever.invoke('What is deepmind?')
prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)

question      = "is the topic of nuclear fusion discussed in this video? if yes then what was discussed"
retrieved_docs    = retriever.invoke(question)

# print(retrieved_docs)

context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
# print(context_text)

final_prompt = prompt.invoke({"context": context_text, "question": question})

# print(final_prompt)

# answer = model.invoke(final_prompt)
# print(answer.content)


def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text

parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

# print(parallel_chain.invoke('who is Demis'))

parser = StrOutputParser()

main_chain = parallel_chain | prompt | model | parser

print(main_chain.invoke('Can you summarize the video?'))
