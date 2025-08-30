# from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
# from dotenv import load_dotenv

# load_dotenv()

# llm = HuggingFaceEndpoint(
#     repo_id= "meta-llama/Llama-3.1-8B-Instruct",
#     task= "text-generation"
# )

# model = ChatHuggingFace(llm=llm)

# while True:
#     user_input = input("You: ")
#     if(user_input == 'exit'):
#         break
#     result = model.invoke(user_input)
#     print("AI :", result.content)


from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv
import os

load_dotenv()

# Make sure you set your OpenRouter API key in .env:
# OPENROUTER_API_KEY=your_key_here

llm = ChatOpenAI(
    model="openai/gpt-3.5-turbo",       # Example GPT model on OpenRouter
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",   # OpenRouter endpoint
)
chat_history = [SystemMessage(content= "You are a helpful Assistant")]

while True:
    user_input = input("You: ")
    chat_history.append(HumanMessage(content= user_input))
    if user_input == "exit":
        break
    result = llm.invoke(chat_history)
    chat_history.append(AIMessage(content= result.content))
    print("AI:", result.content)
print(chat_history)