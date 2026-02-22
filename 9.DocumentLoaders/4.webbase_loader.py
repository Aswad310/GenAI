from langchain_community.document_loaders import WebBaseLoader
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser

prompt = PromptTemplate(
    template='Answer the following question \n {question} from the following text - \n {text}',
    input_variables=['question', 'text']
)

model = ChatOllama(model="deepseek-r1:8b")

parser = StrOutputParser()

url = "https://www.amazon.com/Organic-Beet-Root-Capsules-Supplements/dp/B0CMT9JMC4/ref=sr_1_7"

loader = WebBaseLoader(url)

docs = loader.load()

chain = prompt | model | parser

response = chain.invoke({
    "question": 'What is the product that we are talking about?',
    "text": docs[0].page_content,
})

print(response)
