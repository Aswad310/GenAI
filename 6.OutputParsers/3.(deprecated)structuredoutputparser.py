from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate

# structuredoutputparser is deprecated from newer version of langchain
from langchain.output_parsers import StructuredOutputParser, ResponseSchema 

model = ChatOllama(model="deepseek-r1:8b")

schema = [
    ResponseSchema(name='fact_1', description='Fact 1 about the topic'),
    ResponseSchema(name='fact_2', description='Fact 2 about the topic'),
    ResponseSchema(name='fact_3', description='Fact 3 about the topic'),
]

parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template='Give me 5 facts about {topic} \n {format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

chain = template | model | parser

response = chain.invoke({'topic': 'Neural Networks'})

print(response)
