from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate

#################### Step 1a - Indexing (Document Ingestion) ####################
video_id = "WyYFEfnMxTA"
transcript = ""

try:
    ytt_api = YouTubeTranscriptApi()
    transcript_chunks = ytt_api.fetch(video_id, languages=["en"])
    transcript = " ".join(snippets.text for snippets in transcript_chunks.snippets)
    # print(transcript)

except TranscriptsDisabled:
    print("Transcripts disabled")

#################### Step 1b - Indexing (Text Splitting) ####################
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript])
# print(chunks)

#################### Step 1c & 1d - Indexing (Embedding Generation and Storing in Vector Store) ####################
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=OllamaEmbeddings(model="nomic-embed-text:latest")
)

print(f"Added {len(chunks)} chunks to vector store")

#################### Step 2 - Retrieval ####################
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

#################### Step 3 - Augmentation (Basically a prompt generation) ####################
prompt = PromptTemplate(
    template="""
         You are a helpful assistant.
         Answer ONLY from the provided transcript context.
         If the context is insufficient, just say you don't know.

         Context: {context}

         Question: {question}
         """,
    input_variables=['context', 'question']
)


#################### Building a Chain ####################

def format_docs(retrieved_docs):
    """Format retrieved documents into a single string"""
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text


# Create the parallel chain for context and question
parallel_chain = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
})

parser = StrOutputParser()
llm = ChatOllama(model="deepseek-r1:8b")

# Build the main chain
main_chain = parallel_chain | prompt | llm | parser

#################### Test the chain ####################
print("\n" + "=" * 50)
print("Testing with question: 'Summarize the video'")
print("=" * 50)

response = main_chain.invoke("Summarize the video")
print("\nResponse:")
print(response)

# Test with another question
print("\n" + "=" * 50)
print("Testing with question: 'Which is the better mobile phone? and differentiate display screen wise as well'")
print("=" * 50)

response2 = main_chain.invoke("Which is the better mobile phone? and differentiate display screen wise as well")
print("\nResponse:")
print(response2)
