from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain import hub

if __name__ == "__main__":
  print("Starting...")
  pdf_link = "2210.03629v3.pdf"

  loader = PyPDFLoader(pdf_link)
  documents = loader.load()
  text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=30, separator="\n")
  docs = text_splitter.split_documents(documents)

  embeddings = OpenAIEmbeddings()

  vectorstore = ""
  index_path = "faiss_index_react"

  # If index exists, load it
  if Path(index_path).exists():
    print("Index found. Loading...")
    vectorstore = FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True
    )
  else:
    print("Index not found. Creating new one...")
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(index_path)

  llm = ChatOpenAI(temperature=0)
  retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
  combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)

  retrieval_chain = create_retrieval_chain(vectorstore.as_retriever(), combine_docs_chain)

  result = retrieval_chain.invoke({"input": "Give me the gist of ReAct in 3 sentences."})
  print(result)

