import streamlit as st
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


st.set_page_config(page_title="IPC Legal Assistant", page_icon="⚖️")
st.title("⚖️ IPC Legal Assistant")
st.write("Ask questions related to Indian Penal Code")


llm = ChatOllama(
    model="gemma3:1b",
    temperature=0
)


@st.cache_resource
def load_data():
    loader = TextLoader("IPC.txt", encoding="utf-8")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    docs = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    vector_db = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory="chroma_db"
    )
    vector_db.persist()
    return vector_db


vector_db = load_data()
retriever = vector_db.as_retriever(search_kwargs={"k": 3})


prompt_template = """
You are an Indian Penal Code (IPC) legal assistant.

Answer ONLY from the provided context.

Provide output in this format line by line:

Section:
Crime:
Description:
Punishment:
Fine:

If the answer is not in context, say:
"Not available in IPC data"

Context:
{context}

Question:
{question}
"""


prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)


qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={"prompt": prompt}
)


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


user_query = st.text_input("Ask your question:")

if st.button("Submit") and user_query:
    with st.spinner("Thinking..."):
        try:
            response = qa_chain.run(user_query)

            st.session_state.chat_history.append(("You", user_query))
            st.session_state.chat_history.append(("Bot", response))

        except Exception as e:
            st.error(f"Error: {e}")


for role, text in st.session_state.chat_history:
    if role == "You":
        st.markdown(f"**You:** {text}")
    else:
        st.markdown("**Bot:**")
        
        lines = text.split("\n")
        for line in lines:
            if line.strip() != "":
                st.write(line)