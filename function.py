# ==============================================================================
# 0. REQUIRED LIBRARIES & DEPENDENCIES
# ==============================================================================
# Standard library utilities for filesystem operations and temporary file handling
import os
import tempfile

# Core web framework and LangChain document loaders
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, TextLoader


# ==============================================================================
# 1. SESSION STATE INITIALIZATION
# ==============================================================================
# Initialize required Streamlit session state keys if not already present
def init_state():
    if "vectorstore" not in st.session_state:
        st.session_state["vectorstore"] = None
    if "processed_files" not in st.session_state:
        st.session_state["processed_files"] = []
    if "message" not in st.session_state:
        st.session_state["message"] = []


# ==============================================================================
# 2. STATE RESET & CALLBACK HANDLERS
# ==============================================================================
# Perform a hard system reset when the API key is modified
def change_on_api_key():
    st.session_state.pop("agent_executor", None)
    st.session_state.pop("vectorstore", None)
    st.session_state.pop("processed_files", None)
    st.session_state["message"] = []
    st.toast("API Key changed! System reset.", icon="🔄")


# Clear active agent, vectorstore, processed files, and chat history
def reset_state():
    """Clear chat history to start a fresh conversation session."""
    st.session_state.pop("agent_executor", None)
    st.session_state.pop("vectorstore", None)
    st.session_state.pop("processed_files", None)
    st.session_state["message"] = []
    init_state()
    st.toast("Conversation & Memory Cleared!", icon="🧹")


# Invalidate the active agent executor to force re-initialization on config changes
def reset_agent():
    """Clear chat history to start a fresh conversation session."""
    st.session_state.pop("agent_executor", None)


# ==============================================================================
# 3. DOCUMENT INGESTION & FILE PROCESSING
# ==============================================================================
# Extract LangChain Document objects from uploaded files using temporary disk storage
def process_file(uploaded_file: str):
    """
    Processes an uploaded file (PDF, CSV, TXT, MD) and extracts its content.

    This function creates a temporary file to store the uploaded content,
    selects the appropriate LangChain loader based on the file extension,
    and returns a list of Document objects.

    Args:
        uploaded_file: The file object uploaded via Streamlit.

    Returns:
        List[Document] | None: A list of LangChain Document objects if successful, 
                               or None if the format is unsupported or an error occurs.
    """
    # Extract original filename and file extension
    filename = uploaded_file.name
    file_ext = os.path.splitext(filename)[-1]

    # Persist uploaded binary payload to a temporary file for LangChain loader compatibility
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name

    loader = None

    try:
        # Select the appropriate document loader based on file extension
        if file_ext.lower() == ".pdf" or filename.lower().endswith(".pdf"):
            loader = PyPDFLoader(tmp_file_path)
        elif file_ext.lower() == ".csv" or filename.lower().endswith(".csv"):
            loader = CSVLoader(tmp_file_path, encoding="utf-8")
        elif file_ext.lower() in [".txt", ".md"] or filename.lower().endswith((".txt", ".md")):
            loader = TextLoader(tmp_file_path, encoding="utf-8")
        else:
            st.warning(f"⚠️ Sorry, the file format '{file_ext}' is not supported. Please upload CSV, PDF, MD, or TXT files only.")
            return None

        # Parse and return extracted documents
        return loader.load()

    # Exception handling for file reading, encoding, and corruption errors
    except Exception as e:
        error_message = str(e)
        
        # Handle non-UTF-8 text encoding errors (common in CSV/TXT files)
        if "codec" in error_message or "decode" in error_message:
            st.error(f"🔤 **Failed to Read File: Encoding Error**")
            st.warning(
                """
                **Explanation:** The file uses a text format that is not standard UTF-8.
                
                **Solution:** Please try saving your CSV/TXT file specifically as **'UTF-8'** encoding and upload again.
                """
            )

        # Handle corrupt, damaged, or password-protected PDF errors
        elif "PDF" in error_message or "EOF" in error_message:
            st.error(f"📄 **Failed to Read File: Corrupt or Protected**")
            st.info("The PDF file appears to be damaged or password-protected. Please allow printing/extraction or try a different file.")

        # Handle all other unexpected file processing errors
        else:
            st.error(f"⚠️ **Failed to Process File**")
            st.write(f"**Error Details:** `{error_message}`")
        
        # Return None to halt further processing for this file
        return None

    finally:
        # Remove temporary file from disk after processing completes or fails
        if os.path.exists(tmp_file_path):
            os.remove(tmp_file_path)
