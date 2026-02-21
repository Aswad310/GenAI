from langchain_core.runnables import RunnableSequence, RunnablePassthrough, RunnableBranch
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt1 = PromptTemplate(
    template='Write a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Summarize the following text \n {text}',
    input_variables=['text']
)

model = ChatOllama(model="deepseek-r1:8b")

parser = StrOutputParser()

detailed_prompt = RunnableSequence(prompt1, model, parser)

summarize_prompt = RunnableBranch(
    (lambda x: len(x.split()) > 500, RunnableSequence(prompt2, model, parser)),
    RunnablePassthrough()
)

final_chain = RunnableSequence(detailed_prompt, summarize_prompt)

response = final_chain.invoke({ 'topic': 'Russia vs Ukraine'})

print(response)

final_chain.get_graph().print_ascii()
