from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama

# create a chat template
chat_template = ChatPromptTemplate([
    ('system', 'You are a helpful customer support agent'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human', '{query}'),
])

# load chat history
chat_history = []

with open('4.Prompts\chat_history.txt') as f:
    chat_history.extend(f.readlines())

print(chat_history)

# crete prompt
chat_prompt = chat_template.invoke({
    'chat_history': chat_history,
    'query': 'I want to request a refund for my order #12345.'
})

# create model
model = ChatOllama(model='deepseek-r1:8b')
response = model.invoke(chat_prompt)

print(response.content)
