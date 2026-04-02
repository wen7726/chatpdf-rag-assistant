import os
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma

load_dotenv()

embedding_model = OpenAIEmbeddings()

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

question = input("Ask a question about the PDF: ")

docs = vectorstore.similarity_search(question, k=3)

print("\nTop retrieved chunks:\n")
for i, doc in enumerate(docs, 1):
    print(f"--- Chunk {i} ---")
    print(doc.page_content[:500])
    print()

context = "\n\n".join([doc.page_content for doc in docs])

llm = ChatOpenAI(model="gpt-4o-mini")

prompt = f"""
You are a helpful assistant answering questions based only on the provided context.

Context:
{context}

Question:
{question}

Answer clearly and concisely based on the context above.
"""

response = llm.invoke(prompt)

print("\nFinal Answer:\n")
print(response.content)
