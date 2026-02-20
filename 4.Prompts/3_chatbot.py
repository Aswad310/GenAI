from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

model = ChatOllama(model='deepseek-r1:8b')

chat_history = [
    SystemMessage(content="You are a helpful AI assistant"),
]

while True:
    user_input = input("User: ")
    chat_history.append(HumanMessage(content=user_input))

    if user_input.lower() == "exit":
        break

    response = model.invoke(chat_history)
    chat_history.append(AIMessage(content=response.content))

    print("AI:", response.content)

print(chat_history)
