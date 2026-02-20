from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model='gpt-3.5-turbo-instruct')
res = llm.invoke('What is capital of Pakistan')

print(res.content)