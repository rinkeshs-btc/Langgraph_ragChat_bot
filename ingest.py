from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag import vector_store
from rag import pool

def ingest_pdf(file_path: str):
    loader = PyPDFLoader(file_path)
    data = loader.load()


    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(data)


    vector_store.add_documents(chunks)
    print(f"Successfully ingested {len(chunks)} chunks from {file_path}")


ingest_pdf("sample_loan.pdf")
pool.close()