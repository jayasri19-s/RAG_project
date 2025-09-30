import os
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA

# 🔑 Step 1: Set your Groq API key
os.environ["GROQ_API_KEY"] = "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"

# 📄 Step 2: Load PDF
pdf_path = "sample.pdf"  # put your PDF file here
loader = PyPDFLoader(pdf_path)
documents = loader.load()

# ✂️ Step 3: Split text into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
texts = text_splitter.split_documents(documents)

# 🧠 Step 4: Create vector embeddings
embeddings = HuggingFaceEmbeddings()
vectorstore = FAISS.from_documents(texts, embeddings)

# 🔍 Step 5: Setup Retriever + LLM (Groq model)
# 🔍 Step 5: Setup Retriever + LLM (Groq model)
retriever = vectorstore.as_retriever()
llm = ChatGroq(model="llama-3.1-8b-instant")  # ✅ working free model
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

  # you can also try "llama3-8b"
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# ❓ Step 6: Ask questions
while True:
    query = input("Ask a question (or type 'exit' to quit): ")
    if query.lower() == "exit":
        break
    result = qa_chain.run(query)
    print("\n📘 Answer:", result, "\n")
