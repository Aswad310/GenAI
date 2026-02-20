from langchain_ollama import ChatOllama

model = ChatOllama(model='deepseek-r1:8b')
res = model.invoke('Reproduction guide for human')

print(res.content)