from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template="Explain the following joke {text}",
    input_variables=['text']
)

model = ChatOllama(model="deepseek-r1:8b")

parser = StrOutputParser()

joke_gen_chain = RunnableSequence(prompt, model, parser)

parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'explanation': RunnableSequence(prompt2, model, parser)
})

final_chain = RunnableSequence(joke_gen_chain, parallel_chain)

response = final_chain.invoke({'topic': 'Friend'})

print('******************************************************')
print(response['joke'])
print('******************************************************')
print(response['explanation'])
print('******************************************************')

final_chain.get_graph().print_ascii()
