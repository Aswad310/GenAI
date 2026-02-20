from langchain.messages import SystemMessage, HumanMessage, AIMessage
from langchain_ollama import ChatOllama

model = ChatOllama(model='deepseek-r1:8b')

messages = [
  SystemMessage(content="You are a helpful assistant."),
  HumanMessage(content="Who won the world series in 2020?"),
]

response = model.invoke(messages)

messages.append(AIMessage(content=response.content))

print(messages)
