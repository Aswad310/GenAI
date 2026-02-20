from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal

model = ChatOllama(model="deepseek-r1:8b")


class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="Return sentiment of the review either negative, positive")


string_parser = StrOutputParser()

pydantic_parser = PydanticOutputParser(pydantic_object=Feedback)

sentiment_prompt = PromptTemplate(
    template="Classify the sentiment of the following feedback text into postive or negative \n {feedback} \n {format_instruction}",
    input_variables=["feedback"],
    partial_variables={
        "format_instruction": pydantic_parser.get_format_instructions()}
)

sentiment_sequential_chain = sentiment_prompt | model | pydantic_parser

postive_prompt = PromptTemplate(
    template='Write an appropriate response to this positive feedback \n {feedback}',
    input_variables=['feedback']
)

negative_prompt = PromptTemplate(
    template='Write an appropriate response to this negative feedback \n {feedback}',
    input_variables=['feedback']
)

conditional_chain = RunnableBranch(
    (lambda x: x.sentiment == "positive", postive_prompt | model | string_parser),
    (lambda x: x.sentiment == "negative", negative_prompt | model | string_parser),
    RunnableLambda(lambda x: "Invalid sentiment, please try again")
)

chain = sentiment_sequential_chain | conditional_chain

response = chain.invoke({"feedback": "I dont like apple iphone 16 pro max"})

print(response)

chain.get_graph().print_ascii()
