from langchain_core.runnables import RunnableSequence, RunnableParallel
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt1 = PromptTemplate(
    template="Generate a tweet about {topic}",
    input_variables=['topic'],
)

prompt2 = PromptTemplate(
    template="Generate a Linkedin about {topic}",
    input_variables=['topic'],
)

model = ChatOllama(model="deepseek-r1:8b")

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'tweet': RunnableSequence(prompt1, model, parser),
    'linkedin': RunnableSequence(prompt2, model, parser),
})

response = parallel_chain.invoke({'topic': 'AI'})

print('******************************************************')
print(response['tweet'])
print('******************************************************')
print(response['linkedin'])
print('******************************************************')
