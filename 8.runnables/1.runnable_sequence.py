from langchain_core.runnables import RunnableSequence
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=['topic']
)

model = ChatOllama(model="deepseek-r1:8b")

parser = StrOutputParser()

prompt2 = PromptTemplate(
    template="Explain the following joke {text}",
    input_variables=['text']
)

chain = RunnableSequence(prompt, model, parser, prompt2, model, parser)

response = chain.invoke({'topic': 'Friend'})

print(response)
