# Adapted from https://docs.streamlit.io/knowledge-base/tutorials/build-conversational-apps#build-a-simple-chatbot-gui-with-streaming

import os
import gc
import uuid
import tempfile
import base64
from dotenv import load_dotenv
from rag_code import Transcribe, EmbedData, QdrantVDB_QB, Retriever, RAG
import streamlit as st

if "id" not in st.session_state:
    st.session_state.id = uuid.uuid4()
    st.session_state.file_cache = {}

session_id = st.session_state.id
collection_name = "chat with audios"
batch_size = 32

load_dotenv()

def reset_chat():
    st.session_state.messages = []
    st.session_state.context = None
    gc.collect()

with st.sidebar:
    st.header("Add your audio file!")
    
    # LLM backend selection
    st.subheader("LLM Backend")
    llm_backend = st.selectbox("Choose LLM backend", ["sambanova", "ollama"], index=0)
    if llm_backend == "ollama":
        llm_name = st.text_input("Ollama Model Name", value="llama3")
        ollama_host = st.text_input("Ollama Host", value="http://localhost:11434")
    else:
        llm_name = st.text_input("SambaNova Model Name", value="Meta-Llama-3.1-405B-Instruct")
        ollama_host = None

    # Whisper model selection
    st.subheader("Transcription Model (Whisper)")
    whisper_model = st.selectbox(
        "Choose Whisper model size",
        ["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"],
        index=1
    )
    
    uploaded_file = st.file_uploader("Choose your audio file", type=["mp3", "wav", "m4a"])

    if uploaded_file:
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                file_path = os.path.join(temp_dir, uploaded_file.name)
                
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getvalue())
                
                file_key = f"{session_id}-{uploaded_file.name}-{llm_backend}-{llm_name}-{whisper_model}"
                st.write(f"Transcribing with Whisper ({whisper_model}) and storing in vector database...")

                if file_key not in st.session_state.get('file_cache', {}):
                    # Initialize transcriber (Whisper)
                    transcriber = Transcribe(model_name=whisper_model)
                    
                    # Get transcript
                    transcripts = transcriber.transcribe_audio(file_path)
                    st.session_state.transcripts = transcripts
                    
                    # Each transcript becomes a separate document for embedding
                    documents = [f"Speaker {t['speaker']}: {t['text']}" for t in transcripts]

                    # embed data    
                    embeddata = EmbedData(embed_model_name="BAAI/bge-large-en-v1.5", batch_size=batch_size)
                    embeddata.embed(documents)

                    # set up vector database
                    qdrant_vdb = QdrantVDB_QB(collection_name=collection_name,
                                          batch_size=batch_size,
                                          vector_dim=1024)
                    qdrant_vdb.define_client()
                    qdrant_vdb.create_collection()
                    qdrant_vdb.ingest_data(embeddata=embeddata)

                    # set up retriever
                    retriever = Retriever(vector_db=qdrant_vdb, embeddata=embeddata)

                    # set up rag
                    rag_kwargs = dict(retriever=retriever, llm_name=llm_name, llm_backend=llm_backend)
                    if llm_backend == "ollama":
                        rag_kwargs["ollama_host"] = ollama_host
                    query_engine = RAG(**rag_kwargs)
                    st.session_state.file_cache[file_key] = query_engine
                else:
                    query_engine = st.session_state.file_cache[file_key]

                # Inform the user that the file is processed
                st.success("Ready to Chat!")
                
                # Display audio player
                st.audio(uploaded_file)
                
                # Display transcript
                st.subheader("Transcript")
                with st.expander("Show full transcript", expanded=True):
                    for t in st.session_state.transcripts:
                        st.text(f"**{t['speaker']}**: {t['text']}")
                
        except Exception as e:
            st.error(f"An error occurred: {e}")
            st.stop()     

col1, col2 = st.columns([6, 1])

with col1:
    # Robustly resolve asset paths
    assets_dir = os.path.join(os.path.dirname(__file__), "assets")
    assemblyai_path = os.path.join(assets_dir, "Assemblyai.png")
    deepseek_path = os.path.join(assets_dir, "deep-seek.png")
    
    def get_image_base64(path):
        try:
            with open(path, "rb") as f:
                return base64.b64encode(f.read()).decode()
        except Exception:
            return None
    
    assemblyai_b64 = get_image_base64(assemblyai_path)
    deepseek_b64 = get_image_base64(deepseek_path)
    
    st.markdown("""
    # RAG over Audio powered by {assemblyai_img} and {deepseek_img}
    """.format(
        assemblyai_img=(f'<img src="data:image/png;base64,{assemblyai_b64}" width="200" style="vertical-align: -15px; padding-right: 10px;">' if assemblyai_b64 else "<b>AssemblyAI</b>"),
        deepseek_img=(f'<img src="data:image/png;base64,{deepseek_b64}" width="200" style="vertical-align: -5px; padding-left: 10px;">' if deepseek_b64 else "<b>DeepSeek</b>")
    ), unsafe_allow_html=True)

with col2:
    st.button("Clear ↺", on_click=reset_chat)

# Initialize chat history
if "messages" not in st.session_state:
    reset_chat()

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Accept user input
if prompt := st.chat_input("Ask about the audio conversation..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        # Get streaming response
        streaming_response = query_engine.query(prompt)
        
        for chunk in streaming_response:
            try:
                new_text = chunk.raw["choices"][0]["delta"]["content"]
                full_response += new_text
                message_placeholder.markdown(full_response + "▌")
            except:
                pass

        message_placeholder.markdown(full_response)

    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": full_response})