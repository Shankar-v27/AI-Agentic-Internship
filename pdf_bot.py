!pip install pypdf langchain-community langchain langchain-text-splitters langchain-huggingface faiss-cpu -q

from google.colab import files
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

uploaded = files.upload()

pdf_path = list(uploaded.keys())[0]

loader = PyPDFLoader(pdf_path)

documents = loader.load()

text = ""

for doc in documents:
    text += doc.page_content

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_text(text)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.from_texts(chunks, embeddings)

query = input("Enter your question: ")

results = db.similarity_search(query, k=2)

print("\nTop Relevant Chunks:\n")

for i, result in enumerate(results):
    print(f"Chunk {i+1}:\n")
    print(result.page_content)
    print("\n" + "="*80 + "\n")