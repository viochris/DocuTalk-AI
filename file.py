# ==============================================================================
# 0. REQUIRED LIBRARIES & DEPENDENCIES
# ==============================================================================
# Standard library utilities for filesystem operations, JSON serialization, and temp files
import os
import json
import tempfile

# Core web framework and Google GenAI SDK
import streamlit as st
from google import genai

# Custom utility functions from local module
from function import init_state, change_on_api_key, reset_state, reset_agent, process_file

# LangChain, LangSmith, and Google Generative AI components for ReAct agent and RAG
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.memory import ConversationSummaryMemory
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, TextLoader
from langchain.tools.retriever import create_retriever_tool
from langsmith import Client as LangSmithClient
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler


# ==============================================================================
# 1. PAGE CONFIGURATION & MAIN UI HEADER
# ==============================================================================
# Configure browser tab metadata and page layout
st.set_page_config(
    page_title="DocuTalk-AI | Smart Document Assistant", 
    page_icon="📚", 
    layout="wide"
)

# Render application title and brief description
st.title("🤖 DocuTalk-AI: Interactive Document Intelligence")
st.markdown(
    """
    **Unlock insights from your documents.** Simply upload your files (PDF, CSV, MD, TXT) via the sidebar to create a personal knowledge base. 
    Once processed, you can chat, query, and analyze your content instantly using AI.
    """
)


# ==============================================================================
# 2. SESSION STATE INITIALIZATION
# ==============================================================================
# Initialize required session state variables before rendering UI components
init_state()


# ==============================================================================
# 3. SIDEBAR CONFIGURATION & DOCUMENT UPLOAD CONTROLS
# ==============================================================================
with st.sidebar:
    st.header("⚙️ System Configuration")

    # Securely capture the Google Gemini API key
    st.text_input(
        "🔑 Google Gemini API Key", 
        type="password",
        key="google_api_key",
        on_change=change_on_api_key,
        help="Paste your Google AI Studio API key here. It is required to power the AI models."
    )

    # Language selector for enforcing the AI's response language
    chosen_language = st.selectbox(
        "🌐 Response Language",
        options=["English", "Indonesian"],
        index=0,
        on_change=reset_agent,
        help="Select the language you want the AI to use when answering your questions."
    )

    # Button to reset conversation history and clear session memory
    st.button(
        "🔄 Reset Conversation", 
        help="Resets the conversation history and clears the current session memory.", 
        on_click=reset_state
    )

    st.divider()

    # Model hyperparameters configuration
    st.header("🧠 Model Settings")
    creativity = st.slider(
        "🌡️ Creativity Level (Temperature)",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.1,
        on_change=reset_agent,
        help="Lower values (0.0) make the AI more factual and strict. Higher values (0.7+) make it more creative."    
    )

    st.divider()

    # Multi-file uploader widget for building the knowledge base
    uploaded_files = st.file_uploader(
        label="📂 Upload Reference Documents",
        type=["pdf", "csv", "md", "txt"],
        accept_multiple_files=True,
        help="Upload PDF, CSV, Markdown, or Text files to build your knowledge base. You can select multiple files at once."
    )

    # Display file upload status feedback
    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} document(s) uploaded. Ready to process.")
    else:
        st.info("ℹ️ Awaiting documents. Upload documents to begin analysis.")
    
    # Trigger button for document processing and embedding
    process_btn = st.button("🚀 Process & Embed Documents")


# ==============================================================================
# 4. ACCESS CONTROL & DOCUMENT INGESTION PIPELINE
# ==============================================================================
# Display global warning if the Google API key is missing
if not st.session_state["google_api_key"]:
    st.warning("⚠️ Access Denied: Please provide a valid Google API Key in the sidebar.")

# Execute document extraction, chunking, and FAISS indexing upon button trigger
if process_btn and uploaded_files:
    try:
        new_docs = []
        new_filenames = []

        # Filter out files that have already been processed in the current session
        files_to_process = []
        for uploaded_file in uploaded_files:
            if uploaded_file.name not in st.session_state.processed_files:
                files_to_process.append(uploaded_file)

        if not files_to_process:
            st.toast("All uploaded documents are already in the knowledge base.", icon="ℹ️")
        else:
            with st.spinner(f"Processing {len(files_to_process)} new document(s)..."):
                
                for uploaded_file in files_to_process:
                    # Extract raw document objects from the uploaded file
                    docs = process_file(uploaded_file)

                    if docs is None:
                        st.warning(f"⚠️ Skipped '{uploaded_file.name}': Format not supported or file is empty.")
                        continue

                    # Filter out empty pages/rows and attach source filename metadata
                    valid_docs = []
                    for doc in docs:
                        if doc.page_content and doc.page_content.strip():
                            doc.metadata["source"] = uploaded_file.name
                            valid_docs.append(doc)

                    # Skip files with no extractable text (e.g., scanned PDFs)
                    if not valid_docs:
                        st.warning(f"⚠️ The file '{uploaded_file.name}' appears empty or unreadable (possibly a scanned PDF). Skipping this file.")
                        continue

                    new_docs.extend(valid_docs)
                    new_filenames.append(uploaded_file.name)

                # Chunk, embed, and store valid documents into FAISS
                if new_docs:
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
                    text_chunks = text_splitter.split_documents(new_docs)

                    # Initialize the Google Gemini embedding model
                    embeddings = GoogleGenerativeAIEmbeddings(
                        model="models/gemini-embedding-001", 
                        google_api_key=st.session_state["google_api_key"]
                    )

                    # Create a new FAISS vectorstore or append to the existing instance
                    if st.session_state.vectorstore is None:
                        st.session_state.vectorstore = FAISS.from_documents(text_chunks, embedding=embeddings)
                    else:
                        st.session_state.vectorstore.add_documents(text_chunks)

                    # Record processed filenames and reset agent executor to load updated store
                    st.session_state.processed_files.extend(new_filenames)
                    st.session_state.pop("agent_executor", None)
                    
                    st.toast(f"Successfully added: {', '.join(new_filenames)}", icon="✅")
                else:
                    st.info("ℹ️ No valid text could be extracted from the uploaded files.")

    # Exception handling for document ingestion and embedding failures
    except Exception as e:
        error_message = str(e)
        
        # Handle API quota and rate limit errors (HTTP 429)
        if "429" in error_message or "Quota exceeded" in error_message:
            st.error("🚨 **Oops! API Quota Exceeded**")
            st.warning(
                """
                **Explanation:** You have reached the free usage limit for the Google Gemini API.
                
                **Solutions:**
                1. Wait for a few minutes.
                2. Try again tomorrow or use a different API Key.
                """
            )
        
        # Handle invalid API key or permission errors (HTTP 403)
        elif "API key not valid" in error_message or "403" in error_message:
            st.error("🔑 **Invalid API Key**")
            st.info("Please ensure you have entered the correct Google API Key in the sidebar.")

        # Handle all other unexpected system errors
        else:
            st.error("⚠️ **System Error Occurred**")
            st.write(f"**Error Details:** `{error_message}`")
        
        # Halt execution on critical ingestion failure
        st.stop()


# ==============================================================================
# 5. LANGCHAIN REACT AGENT INITIALIZATION
# ==============================================================================
# Initialize the ReAct agent and toolset once the vectorstore is populated
if "agent_executor" not in st.session_state \
    and st.session_state.vectorstore is not None:

    try:
        # Configure vector retriever to fetch the top 3 most relevant chunks
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={'k': 3})

        # Wrap the vector retriever as a primary tool for the agent
        retriever_tool = create_retriever_tool(
            retriever,
            name="search_info_in_document",
            description="The PRIMARY SOURCE OF TRUTH. Contains the full content of user's uploaded documents (PDF, CSV, MD, TXT). You MUST query this tool first before answering any question."
        )

        # Initialize the Google Gemini chat model with user-defined temperature
        llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash", 
            google_api_key=st.session_state["google_api_key"],
            temperature=creativity
        )

        # Assemble the agent toolkit combining web search and document retrieval
        tools = [DuckDuckGoSearchRun(name="Web Search"), retriever_tool]

        # Pull the standard ReAct chat prompt template from LangSmith Hub
        prompt_agent = LangSmithClient().pull_prompt(
            "hwchase17/react-chat",
            dangerously_pull_public_prompt=True
        )

        # Define ReAct formatting rules, tool priorities, and strict language directives
        prefix_prompt = f"""
        You are a highly capable research assistant. 
        
        *** CRITICAL FORMATTING RULES (YOU MUST FOLLOW THIS) ***
        You are using the ReAct (Reasoning + Acting) framework. 
        Every time you want to use a tool, you MUST strictly use this exact structure (no extra text):

        Thought: [Your reasoning process]
        Action: [The tool name, e.g., search_info_in_document]
        Action Input: [The input query]
        Observation: [The result from the tool]

        If you have enough information to answer the user, or if you don't need a tool:
        
        Thought: I have the answer.
        Final Answer: [Your final response in {chosen_language}]

        ----------------------------------------------------------------
        
        *** WORKFLOW PRIORITIES ***
        1. **PRIORITY 1 - CHECK DOCUMENTS:** ALWAYS start by using the 'search_info_in_document' tool.
        2. **PRIORITY 2 - INTERNAL KNOWLEDGE:** Use internal knowledge only if documents fail.
        3. **PRIORITY 3 - WEB SEARCH:** Use 'Web Search' as a last resort.

        *** CRITICAL LANGUAGE RULE ***
        The user has explicitly selected to receive answers in: **{chosen_language}**.
        
        You MUST strictly follow this translation logic for EVERY response:
        1. **FINAL OUTPUT:** Your thought process and final answer MUST be in **{chosen_language}**.
        2. **INPUT INDEPENDENCE:** It does NOT matter what language the uploaded documents or the user's question are in.
          - IGNORE the language of the provided documents.
          - IGNORE the language of the user's question.
        3. **TRANSLATION EXAMPLES:**
          - If documents/question are in **English** and target is **Indonesian** -> YOU MUST ANSWER IN **INDONESIAN**.
          - If documents/question are in **Indonesian** and target is **English** -> YOU MUST ANSWER IN **ENGLISH**.

        NEVER skip Step 1. Your primary goal is to answer based on the documents.
        """
        
        # Prepend custom instructions to the base ReAct prompt template
        prompt_agent.template = prefix_prompt + "\n\n" + prompt_agent.template

        # Create the ReAct agent reasoning core
        agent_brain = create_react_agent(
            llm=llm,
            tools=tools,
            prompt=prompt_agent
        )

        # Initialize the agent executor with conversation summary memory
        st.session_state.agent_executor = AgentExecutor(
            agent=agent_brain,
            tools=tools,
            memory=ConversationSummaryMemory(llm=llm, memory_key="chat_history", return_messages=True),
            handle_parsing_errors=True
        )

    # Exception handling for agent initialization failures
    except Exception as e:
        error_message = str(e)
        
        # Handle API quota and rate limit errors (HTTP 429)
        if "429" in error_message or "Quota exceeded" in error_message:
            st.error("🚨 **Agent Initialization Failed: API Quota Exceeded**")
            st.warning(
                """
                **Explanation:** The Google Gemini API is currently unavailable due to usage limits.
                
                **Solution:** Please wait a moment before trying to chat, or try again tomorrow.
                """
            )

        # Handle invalid API key or permission errors (HTTP 403)
        elif "API key not valid" in error_message or "403" in error_message:
            st.error("🔑 **Agent Initialization Failed: Invalid API Key**")
            st.info("Please check the API Key entered in the sidebar.")

        # Handle network or LangSmith Hub connection failures
        elif "Connection error" in error_message or "Failed to establish" in error_message:
            st.error("🌐 **Network Error**")
            st.write("Failed to connect to LangChain Hub or Google API. Please check your internet connection.")

        # Handle all other unexpected initialization errors
        else:
            st.error("⚠️ **Failed to Initialize AI Agent**")
            st.write(f"**Error Details:** `{error_message}`")
        
        # Halt execution if agent initialization fails
        st.stop()


# ==============================================================================
# 6. RECOMMENDED QUESTIONS HELPER UI
# ==============================================================================
# Render copyable sample prompts when both agent executor and vectorstore are ready
if "agent_executor" in st.session_state \
    and st.session_state.agent_executor is not None \
    and st.session_state.vectorstore is not None:

    with st.expander("📝 Recommended Questions (Click to Copy)", expanded=False):
        
        # Organize prompt examples across two columns
        col_help1, col_help2 = st.columns(2)
        
        with col_help1:
            st.markdown("### 📑 Summarization & Key Points")
            st.code("Summarize the entire document in 3 concise paragraphs.", language="text")
            st.code("What are the 5 main takeaways from this document?", language="text")
            st.code("Explain the main objective and conclusion of this file.", language="text")

            st.markdown("### 🔍 Specific Details")
            st.code("What does the document say about [Specific Topic]?", language="text")
            st.code("Extract all dates, deadlines, and timeline events mentioned.", language="text")
            
        with col_help2:
            st.markdown("### 📊 Analysis & Methodology")
            st.code("What methodology or approach was used in this study?", language="text")
            st.code("What are the limitations or risks mentioned in the text?", language="text")
            st.code("Compare the pros and cons discussed in the document.", language="text")

            st.markdown("### 🎨 Tone & Structure")
            st.code("Analyze the tone of the writer (e.g., formal, persuasive).", language="text")
            st.code("Who is the intended audience for this document?", language="text")
            
        st.caption("💡 **Tip:** Click the copy icon on the right of any box above, then paste it into the chat!")


# ==============================================================================
# 7. CHAT HISTORY & INTERACTIVE AGENT EXECUTION
# ==============================================================================
# Ensure message history list exists in session state
if "message" not in st.session_state:
    st.session_state["message"] = []

# Render all previously exchanged user and assistant messages
for msg in st.session_state["message"]:
    st.chat_message(msg["role"]).write(msg["content"])

# Capture and process incoming user queries
if prompt_text := st.chat_input(placeholder="Ask specific questions about your documents..."):

    # Guard Clause: Ensure vectorstore has been populated
    if st.session_state.vectorstore is None:
        st.error("⚠️ Knowledge base is empty. Please upload a file (PDF, CSV, MD, TXT) and click 'Process & Embed Documents' first.")
    
    # Guard Clause: Ensure agent executor is initialized
    elif not st.session_state.agent_executor:
        st.error("⚠️ AI Agent is not ready. Please try clicking 'Reset Conversation' to reset the connection.")

    else: 
        # Append and render the user's message
        st.session_state["message"].append({"role": "human", "content": prompt_text})
        with st.chat_message("human"):
            st.markdown(prompt_text)

        # Execute the agent and render the assistant's response
        with st.chat_message("ai"):
            try:
                # Initialize callback handler to stream real-time agent reasoning steps
                st_callback = StreamlitCallbackHandler(st.container())

                # Invoke the agent executor with the live callback hook
                response = st.session_state.agent_executor.invoke(
                    {"input": prompt_text},
                    {"callbacks": [st_callback]}
                )

                # Validate that the agent returned a non-empty output string
                if "output" in response and len(response["output"]) > 0:
                    answer = response["output"]
                else:
                    answer = "I'm sorry, I couldn't find a relevant answer in the documents."

            # Exception handling for runtime agent execution failures
            except Exception as e:
                error_msg = str(e)
                
                # Handle API quota and rate limit errors
                if "429" in error_msg or "Quota exceeded" in error_msg:
                    answer = "🚨 **API Quota Exceeded**\n\nI cannot answer right now because the Google Gemini API limit has been reached. Please wait a minute before trying again."
                
                # Handle safety filter rejections
                elif "finish_reason" in error_msg and "SAFETY" in error_msg:
                    answer = "🛡️ **Safety Restriction**\n\nI cannot answer this question because it triggered Google's safety filters. Please rephrase your question."

                # Handle invalid API key errors
                elif "API key not valid" in error_msg:
                    answer = "🔑 **Invalid API Key**\n\nPlease check the Google API Key settings in the sidebar."

                # Handle web search tool rate limits or auth errors
                elif "ratelimit" in error_msg.lower():
                    answer = "🌐 **Search Tool Issue**\n\nThe web search tool is currently unavailable or rate limited. Please wait a moment and ask again."

                # Handle all other unexpected runtime errors
                else:
                    answer = f"❌ **An error occurred:**\n\nI encountered an issue while processing your request. \n\n**Details:** `{error_msg}`"

            # Display the final response and persist to session history
            st.markdown(answer)
            st.session_state.message.append({"role": "ai", "content": answer})


# ==============================================================================
# 8. SIDEBAR EXPORT, DOCUMENTATION & FOOTER
# ==============================================================================
with st.sidebar:
    st.divider()

    # Export chat history as JSON if conversation records exist
    if st.session_state.message:
        chat_str = json.dumps(st.session_state.message, indent=2)

        is_downloaded = st.download_button(
            label="Download Chat History",
            data=chat_str,
            file_name="docutalk_history.json",
            mime="application/json",
            icon="📥",
            key="dl_btn_bottom",  # Unique widget key to prevent duplicate element ID errors
            help="Save your conversation and research insights as a JSON file."
        )
        if is_downloaded:
            st.toast("✅ Chat history downloaded successfully!", icon="🎉")

    else:
        # Render disabled placeholder button when history is empty
        st.button(
            label="Download Chat History",
            icon="📥",
            disabled=True,
            key="dl_btn_disabled_bottom",  # Unique widget key to prevent duplicate element ID errors
            help="Chat history is empty. Start a conversation first to enable export."
        )

    st.divider()

    # Step-by-step usage guide expander
    with st.expander("📖 How To Use"):
        st.markdown("""
        1. **Setup:** Enter your valid **Google Gemini API Key**.
        2. **Language:** Select your preferred **Response Language** (English/Indonesian). The AI will translate answers for you automatically.
        3. **Creativity:** Adjust the slider. Low (0.1) for strict facts, High (0.7+) for fluid explanation.
        4. **Upload:** Click **'Browse files'** to select your PDF, CSV, MD, or TXT files.
        5. **Process:** Click **'Process & Embed Documents'**.
        6. **Chat:** Type your question. The AI searches your documents first, and uses its own knowledge or a web search only if the documents lack the answer.
        7. **Export:** Click **'Download Chat History'** to save the conversation as JSON.
        8. **Add More:** Need to add another file? Simply upload it and click **'Process'** again.
        """)

    # Frequently Asked Questions expander
    with st.expander("❓ Frequently Asked Questions"):
        st.markdown("""
        **Q: My document is in English, can the AI answer in Indonesian?** A: **Yes!** Just select "Indonesian" in the sidebar. The AI acts as a translator and researcher simultaneously.

        **Q: What does the "Creativity Level" (Temperature) do?** A: It controls the AI's imagination. 
        - **Low (0.0 - 0.3):** Best for strict fact-checking and precise data extraction.
        - **High (0.7 +):** Better for creative summaries or brainstorming.

        **Q: Can I save my conversation?** A: **Yes!** Use the "Download Chat History" button to get a JSON file of your session.

        **Q: Can I add more documents in the middle of a conversation?** A: **Yes!** Upload new files and click Process. The AI updates its knowledge base instantly.

        **Q: What happens if I refresh the page?** A: All data (documents & chat) will be lost because this session is temporary.
        
        **Q: Why does the AI say "I don't know"?** A: The AI checks your uploaded files first. If they do not contain the answer, it may use its own knowledge or a web search, and it may also say it does not know. Open the cards under your question to see which source it used.

        **Q: Is my API Key safe?** A: Yes. Your API Key is used only for this session to communicate with Google's servers and is not stored permanently.
        """)

    st.markdown("---")
    
    # Styled HTML footer with author attribution and contact links
    st.markdown(
        """
        <div style="text-align: center; font-size: 0.85rem; color: #888;">
            © 2026 <b>Silvio Christian, Joe</b><br>
            Powered by <b>Google Gemini</b> 🚀<br><br>
            <a href="https://www.linkedin.com/in/silvio-christian-joe/" target="_blank" style="text-decoration: none; margin-right: 10px;">🔗 LinkedIn</a>
            <a href="mailto:viochristian12@gmail.com" style="text-decoration: none;">📧 Email</a>
        </div>
        """, 
        unsafe_allow_html=True
    )
