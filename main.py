import os
from pathlib import Path
from urllib import response
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader  # noqa: F401, just to show how to import from community module
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: F401, just to show how to import from another langchain module
#from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS # noqa: F401, just to show how to import from another langchain module
#from langchain_community.vectorstores import Chroma
#from langchain_community.chains import RetrievalQA  # noqa: F401, just to show how to import from another langchain module
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from groq import Groq
import streamlit as st

#from langchain_core import SystemMessage, UserMessage, AIMessage

st.title("PDF Question answering with Groq API")


PERSIST_DIRECTORY = "./chroma_db"
embeddings = HuggingFaceEmbeddings(model_name='BAAI/bge-m3')

#vectordb = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)
test = ""

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": "You are a helpful assistant.Be specific and concise in answers and provide response within 100 words.Avoid answering questions that are not safe to answer and are highly controversial."}]
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
def load_dotenv(dotenv_path: str = ".env") -> None:
    """Simple .env loader that sets variables into os.environ if not already set.

    This avoids an external dependency like python-dotenv.
    """
    p = Path(dotenv_path)
    if not p.exists():
        return
    try:
        text = p.read_text(encoding="utf-8")
    except Exception:
        return
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        # remove optional surrounding quotes
        if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
            val = val[1:-1]
        # only set if not already present in environment
        if key and key not in os.environ:
            os.environ[key] = val


def get_env_variable(name: str, default=None, cast=str):
    """Retrieve environment variable with optional casting and default.

    Supported casts: str, int, float, bool
    """
    val = os.environ.get(name, None)
    if val is None:
        return default
    if cast is bool:
        return str(val).lower() in ("1", "true", "yes", "on")
    try:
        return cast(val)
    except Exception:
        return default

def load_split_docs(file_path: str, chunk_size: int = 1000, chunk_overlap: int = 200):
    """Example function to load a PDF, split it into chunks, and return the chunks."""
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = text_splitter.split_documents(documents)
    return chunks

# def embedding_Retriever(docs):
#     text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000,
#                                                     chunk_overlap=200,
#                                                     length_function=len,
#                                                     add_start_index=True)
    
    
#     split_docs = []
#     for doc in docs:
#         split_docs.extend(load_split_docs(doc))#text_splitter.split_documents([doc]))


        
#     # vectorstore = FAISS.from_documents(
#     #     documents=split_docs,
#     #     embedding=embeddings,
#     #     persist_directory=PERSIST_DIRECTORY
#     # )
#     collection_name = "PDF_Collection"
#     #collection = chroma_client.get_or_create_collection(name=collection_name)

#     vectordb.add_documents(split_docs, 
#                            ids=[f"doc_{i}" for i in range(len(split_docs))])

#     # db = FAISS.from_documents(split_docs, HuggingFaceEmbeddings(model_name='BAAI/bge-base-en-v1.5'))
#     retriever = vectordb.as_retriever(
#                 "vector database",
#                 k = 2)
#     return retriever#(search_type="similarity", search_kwargs={"k": 3})


def main():
    # Load .env from project root
    load_dotenv()

    # Placeholder variables (read from env or defaults)
    GROQ_API_KEY = get_env_variable("GROQ_API_KEY", default="YOUR_GROQ_API_KEY_HERE", cast=str)
    #API_URL = get_env_variable("API_URL", default="https://api.example.com", cast=str)
    TIMEOUT = get_env_variable("TIMEOUT", default=30, cast=int)
    DEBUG = get_env_variable("DEBUG", default=False, cast=bool)
    prompt_template = """
    Use the following pieces of context to answer the question. Don't make up any new information:

    {context}

    Question: {question}
    """

    #retrieved_knowledge = retriever_db.similarity_search_with_score(question, k=3)
    # for chunk, similarity in retrieved_knowledge:
    #     print(f' - (similarity: {similarity:.2f}) {chunk}')
    # retrieved_embedding_texts = "\n".join([f" - {chunk}" for chunk, similarity in retrieved_knowledge])
    # instruction_prompt = f'''You are a helpful chatbot.
    # Use only the following pieces of context to answer the question. Don't make up any new information:
    # {retrieved_embedding_texts}'''
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_template,
    )

    #llm_chain
    
    # For safety, mask API key when printing
    masked_key = None
    if GROQ_API_KEY:
        if len(GROQ_API_KEY) > 8:
            masked_key = GROQ_API_KEY[:4] + "..." + GROQ_API_KEY[-4:]
        else:
            masked_key = GROQ_API_KEY

    print("GROQ_API_KEY:", masked_key)
    #print("API_URL:", API_URL)
    print("TIMEOUT:", TIMEOUT)
    print("DEBUG:", DEBUG)
    print("Hello from langextract-test!")

    client = Groq(api_key=GROQ_API_KEY, timeout=TIMEOUT)
    # llm = ChatGroq(
    #     model="qwen/qwen3-32b",
    #     temperature=0,
    #     max_tokens=None,
    #     reasoning_format="parsed",
    #     timeout=None,
    #     max_retries=2,
    # )
    # retriever_db = embedding_Retriever(["./book.pdf"])
   
    # model = ChatGroq(model="qwen/qwen3-32b", temperature=0,messages =  [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages],
    #                  max_tokens=None, reasoning_format="parsed", timeout=TIMEOUT, max_retries=2, groq_api_key = GROQ_API_KEY)
    # llm_chain = prompt|model | StrOutputParser()

    # rag_chain = (
    #     {"context": retriever_db, "question": RunnablePassthrough()}
    #     | llm_chain
    # )
    if prompt := st.chat_input("Type your question here..."):
    
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            completion = client.chat.completions.create(
                model="qwen/qwen3-32b",
                messages=[
                    #{"role": "system", "content": "You are a helpful assistant."},
                    {"role": m["role"], "content": m["content"]} for m in st.session_state.messages
                ],
                temperature=0,
                max_tokens=None,
                reasoning_format="parsed",
            )
            #rag_response = rag_chain.invoke(prompt)
        
            #response = rag_response #completion.choices[0].message.content
            response = completion.choices[0].message.content
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
    
    #print("Response from Qwen3-32b model:", completion.choices[0].message.content)

if __name__ == "__main__":

    prompt_template = """
    Use the following pieces of context to answer the question. Don't make up any new information:

    {context}

    Question: {question}
    """

    #retrieved_knowledge = retriever_db.similarity_search_with_score(question, k=3)
    # for chunk, similarity in retrieved_knowledge:
    #     print(f' - (similarity: {similarity:.2f}) {chunk}')
    # retrieved_embedding_texts = "\n".join([f" - {chunk}" for chunk, similarity in retrieved_knowledge])
    # instruction_prompt = f'''You are a helpful chatbot.
    # Use only the following pieces of context to answer the question. Don't make up any new information:
    # {retrieved_embedding_texts}'''
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_template,
    )

    
    main()
