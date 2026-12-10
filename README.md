# 📚 DocuTalk-AI (Smart Document Assistant)

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Gemini%203.5%20Flash-8E75B2?logo=google&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-0467DF)
![Status](https://img.shields.io/badge/Status-Stable-brightgreen)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://docutalk-ai-rag.streamlit.app/)

## 📌 Overview
**DocuTalk-AI** is an agent-based Retrieval-Augmented Generation (RAG) application powered by Google's **Gemini 3.5 Flash**. You upload your own documents (PDF, CSV, TXT, or MD), ask questions in a chat box, and an AI agent answers them while showing you the steps it takes.

RAG works in two stages. First, the documents are cut into small pieces called chunks, and each chunk is converted into a list of numbers called an embedding, which captures its meaning. These embeddings are stored in a vector database. Second, when a question arrives, the chunks whose meaning is closest to the question are retrieved and given to the language model, which writes the answer from them.

Unlike basic chatbots, and unlike a fixed retrieval pipeline, this system employs a **ReAct (Reasoning + Acting) Agent** architecture. ReAct means that the model works in a loop. It thinks about what it needs, chooses a tool, reads the result of that tool, and repeats until it can write a final answer. The agent in DocuTalk-AI has two tools: a search over your uploaded **Knowledge Base (PDF, CSV, TXT, MD)** and a **Web Search (DuckDuckGo)**. It is instructed to check your documents first and to use the web only as a last resort when the documents lack the information. It also features incremental indexing, strict language control, visible reasoning steps, and session management.

> 🔗 **Try it live:** [DocuTalk-AI on Streamlit Cloud](https://docutalk-ai-rag.streamlit.app/). You will need your own Google Gemini API key.

### ✨ At a Glance
* 🧠 **Agent with a priority protocol.** Documents first, then the model's own knowledge, then web search.
* 👀 **Visible thinking.** The tool calls of the agent appear live as cards under each question, so you can see which tool was used and what it returned.
* ⚡ **Incremental indexing.** Files that are already indexed are skipped, and only new files are embedded and appended.
* 🌐 **Answer in your language.** Choose English or Indonesian, and the AI answers in that language whatever the language of the documents.
* 📥 **Export and reset.** Download the conversation as a JSON file, or reset the session with one click.

---

## ✨ Key Features

### 🧠 Smart RAG & Agentic Workflow
Powered by `LangChain`, the app creates a "Brain" that follows a strict priority protocol, which is written into the instructions that the agent receives:
1.  **Priority 1:** Check Uploaded Documents (Vector Search via FAISS). The agent is told to always start with the tool `search_info_in_document`, which returns the **top 3 most relevant chunks** (`k=3`) for the query that the agent writes.
2.  **Priority 2:** Use Internal Knowledge. This is meant for cases where the documents fail to answer.
3.  **Priority 3:** Web Search (Fallback if info is missing). The agent uses the `Web Search` tool, which runs a DuckDuckGo search, as a last resort.

The agent follows the ReAct format. It writes a Thought, picks an Action with an Action Input, reads the Observation that the tool returns, and finally writes a Final Answer. By default, LangChain lets an agent take up to 15 of these steps for one question, and the app keeps `handle_parsing_errors` switched on, so a badly formatted step from the model is handled instead of crashing the app.

### 📂 Multi-Format Document Ingestion
Four file types can be uploaded together in any combination:
* **PDF:** Read page by page with `PyPDFLoader`.
* **CSV:** Read with `CSVLoader`, which turns each row into its own small text document made of column and value pairs.
* **TXT and MD:** Read with `TextLoader` as UTF-8 text.
* **Cleaning:** Pages or rows that contain no text are dropped, and every remaining piece is tagged with the uploaded file name as its source.
* **Chunking:** The text is split with `RecursiveCharacterTextSplitter` into chunks of up to **1000 characters** with an overlap of **100 characters**. The overlap repeats a little text at the edges of neighboring chunks so that a sentence cut at a boundary does not lose its context.

### 👀 Visual Thinking
The app uses `StreamlitCallbackHandler` to show the agent's work as it happens. Under each question, every tool call appears as a card whose title holds the tool name and the query, for example `search_info_in_document: summarize the entire document`. The card also holds the result that the tool returned, which is the document text or the web search result that the agent used. A final "Complete!" card marks the end of the run, and the answer follows below it. This makes it possible to check where an answer came from, which is useful because the agent can use more than one source.

### ⚡ Cost-Efficient Incremental Indexing
* **Smart Processing:** The app tracks filenames (`processed_files` state). If you add a new file to an existing batch, it **only processes the new file** without re-embedding the old ones.
* **Optimization:** Saves time and API quota by appending to the existing FAISS vector store instead of rebuilding it from scratch. Embedding is the step that calls the Google API, so skipping known files directly reduces usage.
* **Name-based tracking:** A file is recognized by its name. A different file that has the same name as an already processed file is treated as already indexed.

### 🌐 Strict Language Enforcement
The instructions of the agent contain a dedicated language rule that is filled in with your selected language.
* **User Control:** Select **English** or **Indonesian** in the sidebar.
* **Behavior:** The AI ignores the source document's language and the language of your question, and forces its thought process and final output into your selected language (for example, querying an English journal but getting the answer in Indonesian).
* **Live Switching:** Changing the language rebuilds the agent with the new setting. The indexed documents stay in place.

### 💬 Conversation Memory
The agent uses `ConversationSummaryMemory`. Instead of storing every message word for word, it keeps a running summary of the conversation that the model writes itself. This lets follow-up questions use earlier context without sending the full chat every time, which helps to keep the amount of text inside the model's limit. The memory belongs to the agent, so it starts empty whenever the agent is rebuilt (see Session Behavior below).

### ⚙️ Customizable Intelligence
* **Creativity Slider:** Adjust the `temperature` (0.0 - 1.0, in steps of 0.1, default 0.3) to switch between strict fact-extraction and creative summarization. Temperature controls how much randomness the model uses when it writes.
* **Recommended Questions:** Once the agent is ready, a **"📝 Recommended Questions (Click to Copy)"** panel appears above the chat. It offers ten ready-made prompts in four groups: Summarization & Key Points, Specific Details, Analysis & Methodology, and Tone & Structure. Each prompt sits in a code box with a copy icon, so a user who is unsure what to ask can copy one and paste it into the chat.

### 🛠️ Advanced Session Management
* **Chat History Export:** Download your entire conversation analysis as a JSON file. The button stays disabled until the first message exists.
* **Reset Conversation:** One click clears the visible chat, the agent together with its memory, the list of processed files, and the FAISS index. Click **Process & Embed Documents** again to rebuild the index from the files that are still in the uploader.
* **API Key Protection:** Entering a different API key automatically clears the chat, the agent, the processed files list, and the index.
* **Safety Rails:** Robust error handling for API quotas (429), invalid keys, safety restrictions, web search rate limits, network problems while the agent is created, and empty or corrupt files. Successes and short notices are shown as toast notifications, which are small pop-up messages.
* **Built-in Help:** A collapsible **"📖 How To Use"** panel with eight steps and a **"❓ Frequently Asked Questions"** panel with seven questions sit in the sidebar.

---

## 🎯 Context & Problem Statement

DocuTalk-AI is built around a common situation: you have a set of documents and you want to ask them questions in plain language, and you also want the assistant to be useful when the documents alone are not enough. Several things make that harder than it needs to be. Each one below describes a real friction point that the app is designed around, and the sections after it explain how the app answers each of them.

### 📚 The Problems
1. **Looking up information in documents by hand is slow.** Searching a long PDF, a table of data, or several files for one specific detail means a lot of scrolling, reading, and cross-checking.
2. **Documents do not always contain the whole answer.** A chatbot that is limited to your files can only reply that it does not know. Sometimes the reader still wants a general explanation or a current fact that the files do not hold.
3. **It is hard to tell where an AI answer came from.** A fluent answer does not show whether it was taken from your documents, from the model's own memory, or from the internet.
4. **Re-indexing everything whenever a file is added wastes time and API quota.** If a user builds a knowledge base and later adds one more document, rebuilding the entire index would repeat work that was already done.
5. **Documents are not always in the language you prefer.** A reader who is more comfortable in Indonesian may still be working with English documents.

### 💡 The Solution
Each of them maps onto a part of the application:
1. 📂 **Addressing slow manual lookup.** Users upload PDF, CSV, TXT, or MD files, the app indexes them, and a chat box returns answers. The Recommended Questions panel helps users get started.
2. 🧭 **Addressing incomplete documents.** The agent follows a priority protocol. It searches the documents first, then falls back on the model's own knowledge, and finally on a web search.
3. 👀 **Addressing unclear sources.** The agent's tool calls are shown as cards under each question, so the user can see whether the document search or the web search was used, together with the result that it returned.
4. ⚡ **Addressing repeated indexing.** The app remembers which files it has processed and appends only new files to the existing FAISS index.
5. 🌐 **Addressing the language gap.** A language selector and a strict language rule in the instructions make the AI answer in English or Indonesian whatever the language of the documents.

### 🧩 Problem, Solution, and Where It Lives in the Code

| Problem | How DocuTalk-AI addresses it | Where to find it |
| :--- | :--- | :--- |
| Slow manual lookup | Upload, index, and ask questions in a chat, with ready-made recommended questions | Sidebar and ingestion pipeline in `file.py` (sections 3 and 4), recommended questions (section 6) |
| Documents do not hold everything | ReAct agent with a document search tool and a web search tool, guided by a priority protocol | Agent initialization in `file.py` (section 5) |
| Unclear answer sources | Live tool cards from `StreamlitCallbackHandler` | Chat execution in `file.py` (section 7) |
| Re-indexing wastes quota | `processed_files` tracking and appending to the existing FAISS index | `init_state` in `function.py`, ingestion pipeline in `file.py` (section 4) |
| Language gap | Language selector and strict language rule | `chosen_language` in `file.py` and the instructions in section 5 |

### 🧭 Why This App Was Built
The goal of DocuTalk-AI is to give a conversational assistant that stays anchored in your own documents but is not trapped by them. The app uses retrieval so that each document search only sends a few relevant chunks to the model, and it uses an agent so that the assistant can decide what to do when the documents are not enough. It puts the agent's steps on screen so that the user can see what the assistant did instead of simply trusting the final text.

An agent is also a trade-off. It is more flexible than a fixed retrieval pipeline, but it makes several model calls for one question, so it is slower and its behavior is less predictable. The limitations below explain what that means in practice.

---

## 🛠️ Tech Stack
* **LLM:** Google Gemini 3.5 Flash (model name `gemini-3.5-flash`).
* **Framework:** Streamlit.
* **Orchestration:** LangChain (Agents, Tools, Memory).
* **Vector Database:** FAISS (In-memory).
* **Embeddings:** GoogleGenerativeAIEmbeddings (`models/gemini-embedding-001`).
* **Search Tool:** DuckDuckGo Search Run.
* **File Handling:** `PyPDFLoader`, `CSVLoader`, `TextLoader`.
* **Text Splitting:** `RecursiveCharacterTextSplitter` (1000 characters per chunk, 100 characters of overlap).

### 🧩 Component Roles
The table below lists each part of the app, the tool used for it, and what that tool is responsible for.

| Layer | Tool | Role |
| :--- | :--- | :--- |
| **Frontend & state** | Streamlit (`st.session_state`, sidebar, chat UI, expanders, toasts) | Page layout, settings, uploads, chat display, and the in-session memory for messages, processed files, the index, and the agent |
| **File loading** | `PyPDFLoader`, `CSVLoader`, `TextLoader` in `function.py` | Turn uploaded files into LangChain documents, using a temporary file that is deleted after loading |
| **Text splitting** | `RecursiveCharacterTextSplitter` | Cuts documents into chunks of up to 1000 characters with 100 characters of overlap |
| **Embeddings** | `GoogleGenerativeAIEmbeddings` with `models/gemini-embedding-001` | Converts chunks and queries into vectors that can be compared |
| **Vector store** | FAISS (in memory) | Stores the chunk vectors and finds the closest chunks to a query |
| **Document tool** | `create_retriever_tool` named `search_info_in_document` | Gives the agent a way to search the uploaded documents and receive the top 3 chunks |
| **Web tool** | `DuckDuckGoSearchRun` named `Web Search` | Lets the agent search the internet as a last resort |
| **Agent** | `create_react_agent` and `AgentExecutor` with the `hwchase17/react-chat` template | Runs the think, act, observe loop and writes the final answer |
| **LLM** | `ChatGoogleGenerativeAI` with `gemini-3.5-flash` | Powers the agent and the memory summaries, using the chosen temperature |
| **Memory** | `ConversationSummaryMemory` | Keeps a running summary of the conversation for follow-up questions |
| **Live reasoning view** | `StreamlitCallbackHandler` | Shows the agent's tool calls as cards in the chat |
| **Helpers** | `function.py` | Session state setup, reset callbacks, and file processing with friendly error messages |

---

## 🚀 How It Works
1.  **Setup:** User enters a Google Gemini API Key, then picks the response language and the creativity level.
2.  **Upload:** User uploads PDF, CSV, MD, or TXT files.
3.  **Index:** User clicks **Process & Embed Documents**. The app loads, cleans, chunks, embeds, and stores the new files in FAISS.
4.  **Ask:** User types a question in the chat box.
5.  **Think and Act:** The ReAct agent searches the documents first, and it uses its own knowledge or a web search only if the documents lack the answer.
6.  **Answer and Export:** The final answer appears in the selected language, and the user can download the chat as JSON.

### 🔎 The Workflow in Detail
**Building the knowledge base (when you click Process & Embed Documents)**
1.  **Filtering.** Files whose names are already in the processed list are skipped. If every file was already processed, the app shows a notice and does nothing else.
2.  **Loading.** Each new file is saved to a temporary file on disk, read with the loader that matches its extension, and then the temporary file is deleted. Text and CSV files are read as UTF-8.
3.  **Cleaning.** Pages or rows without text are removed, and every remaining document gets the uploaded file name as its source. A file with no readable text, such as a scanned PDF that has no selectable text, is skipped with a warning.
4.  **Chunking.** All new documents are split into chunks of up to 1000 characters with an overlap of 100 characters.
5.  **Embedding and storage.** The chunks are converted to embeddings with `models/gemini-embedding-001`. If no index exists yet, a new FAISS index is created. Otherwise the new chunks are added to the existing index.
6.  **Bookkeeping.** The new file names are added to the processed list, the agent is marked for rebuilding so that it works with the updated index, and a toast confirms which files were added.

**Creating the agent (once documents exist)**
1.  **Tools.** The retriever (top 3 chunks) is wrapped as the tool `search_info_in_document`, and a DuckDuckGo search is added as the tool `Web Search`.
2.  **Model.** `gemini-3.5-flash` is created with the chosen temperature.
3.  **Instructions.** The ReAct template `hwchase17/react-chat` is downloaded from the LangSmith hub. The app adds its own instructions in front of it, covering the ReAct format, the three priorities, and the language rule.
4.  **Executor.** The agent is wrapped in an `AgentExecutor` with `ConversationSummaryMemory`.

**Answering a question**
1.  **Safety checks.** If no index exists yet, the app asks the user to upload files and process them first.
2.  **Reasoning loop.** The agent writes a thought, calls `search_info_in_document` with a query, and reads the chunks that come back. If that is not enough, it may fall back on its own knowledge or call `Web Search`.
3.  **Live view.** Each tool call appears as a card while the agent works, and a "Complete!" card appears at the end.
4.  **Final answer.** The agent writes the Final Answer in the selected language, and the app shows it and saves it in the chat history.
5.  **Memory.** The conversation summary is updated by the model so that the next question can use the context.

### 🔄 Application Flowchart

```mermaid
flowchart TD
    A["User enters Google Gemini API Key, language, and creativity level (sidebar)"] --> B["Upload PDF, CSV, MD, or TXT files"]
    B --> C["Click Process and Embed Documents"]
    C --> D{"File name already processed?"}
    D -- "Yes" --> E["Skip file and show notice"]
    D -- "No" --> F["Load, clean, and split into chunks of 1000 characters with 100 overlap"]
    F --> G["Embed with gemini-embedding-001 and create or append to FAISS index"]
    G --> H["Build ReAct agent with two tools and fresh summary memory"]
    H --> I["User asks a question in the chat"]
    I --> J["Agent calls search_info_in_document first (top 3 chunks)"]
    J --> K{"Documents contain enough information?"}
    K -- "Yes" --> M["Final Answer in the selected language"]
    K -- "No" --> L["Fallback: internal knowledge or Web Search with DuckDuckGo"]
    L --> M
    M --> N["Answer shown, tool cards visible, summary memory updated"]
    N --> I
```

### 🧭 Interface Walkthrough
The page uses a wide layout. The browser tab is titled "DocuTalk-AI | Smart Document Assistant" and the page heading reads "🤖 DocuTalk-AI: Interactive Document Intelligence".

**Sidebar (⚙️ System Configuration)**
* **🔑 Google Gemini API Key:** A password field with a help tooltip. Changing the key clears the chat, the agent, the processed files list, and the index.
* **🌐 Response Language:** A drop-down with English (the default) and Indonesian.
* **🔄 Reset Conversation:** Clears the chat, the agent with its memory, the processed files list, and the index.
* **🧠 Model Settings:** The **Creativity Level (Temperature)** slider, from 0.0 to 1.0, default 0.3.
* **📂 Upload Reference Documents:** A drag-and-drop uploader for PDF, CSV, MD, and TXT files, with multiple files allowed. Below it, a green message shows how many documents are uploaded and ready to process, or a blue message says the app is awaiting documents.
* **🚀 Process & Embed Documents:** Builds or extends the knowledge base from the uploaded files.
* **📥 Download Chat History:** Exports the conversation as JSON. It is disabled until a conversation exists.
* **📖 How To Use and ❓ Frequently Asked Questions:** Two collapsible panels. The guide lists eight steps from API setup to adding more files. The FAQ answers seven questions about translation, the creativity level, saving a conversation, adding documents in the middle of a conversation, what happens on refresh, why the AI sometimes says it does not know, and whether the API key is safe.
* **Footer:** The author name, a "Powered by Google Gemini" line, and LinkedIn and email links.

**Main area**
* **Title and introduction:** A short description of the app.
* **Warning banner:** While no API key is entered, a warning says "Access Denied: Please provide a valid Google API Key in the sidebar."
* **Recommended Questions panel:** Appears once documents are indexed and the agent is ready.
* **Chat area:** Earlier questions and answers, the chat box "Ask specific questions about your documents...", and, for a new question, the live tool cards followed by the answer.

### 🔁 Session Behavior Worth Knowing
* The index, the chat, the processed files list, and the agent live in Streamlit session state, which is the temporary memory that Streamlit keeps for one open browser tab. Refreshing the page wipes all of it.
* The agent is created only after the first documents are processed. Before that, a question gets a message asking the user to upload and process files.
* The agent is rebuilt when new documents are processed, when the **language** changes, and when the **creativity level** changes. The indexed documents and the chat on the screen stay in place, but the memory of the agent starts empty again, because the memory is part of the agent.
* Changing the **API key** or clicking **Reset Conversation** clears the chat, the agent, the processed files list, and the index. After a reset, click **Process & Embed Documents** again to rebuild the index from the files that are still shown in the uploader.
* New files can be added at any time. After clicking **Process & Embed Documents**, only the new files are indexed.

---

## 📦 Installation & Usage

### 📋 Prerequisites
* **Python** 3.11 or newer. At the time of writing, the latest release of Streamlit requires it.
* **Package Manager** pip
* A **Google Gemini API Key** (subject to the quota limits of your Google account or plan)
* An internet connection, since the app calls the Gemini API for embeddings and answers, downloads the ReAct prompt template from the LangSmith hub whenever the agent is built, and uses DuckDuckGo for web search

### 🛠️ Setup

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/viochris/DocuTalk-AI.git
    cd DocuTalk-AI
    ```

2.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Application**
    ```bash
    streamlit run file.py
    ```

> ℹ️ **Note:** `requirements.txt` pins `langchain` (0.3.27), `langchain-community` (0.3.30), `google-genai` (1.41.0), `duckduckgo-search` (8.1.1), and `ddgs` (9.6.0), asks for `langchain-google-genai` 2.1.0 or newer, and leaves `streamlit`, `faiss-cpu`, and `pypdf` unpinned. The app imports classes such as `AgentExecutor` and `ConversationSummaryMemory` from `langchain`, and newer major versions of LangChain may move or remove them, so keep the pinned versions. `file.py` imports the helpers from `function.py`, so keep both files in the same folder.

> 💡 **Tip:** A virtual environment is recommended to avoid dependency conflicts (`python -m venv venv`, then activate it before running `pip install`).

### 🗂️ Project Structure

```text
DocuTalk-AI/
├── file.py               # Main Streamlit app: UI, ingestion pipeline, ReAct agent, chat, export
├── function.py           # Helpers: session state, reset callbacks, file processing
├── requirements.txt      # Python dependencies
├── assets/               # Screenshots used in this README
│   ├── home_ui.png
│   ├── sidebar.png
│   └── used_ui.png
└── README.md
```

### 🚀 Usage Guide

1.  **Setup:**
    * Get your API Key from [Google AI Studio](https://aistudio.google.com/).
    * Enter the key in the sidebar.
2.  **Configuration:**
    * Choose **Response Language** (English/Indonesian).
    * Adjust **Creativity Level** (Lower for facts, Higher for creative summaries).
3.  **Build Knowledge Base:**
    * Upload your documents (**PDF, CSV, MD, or TXT**).
    * Click **"🚀 Process & Embed Documents"**.
    * *Wait for the "Successfully added" toast notification.*
4.  **Chat & Analyze:**
    * Ask questions like *"Summarize the methodology"* or *"What does the row for [name] say in the CSV?"*.
    * Open the **Recommended Questions** panel for quick start ideas, and copy a prompt into the chat.
    * Watch the tool cards under your question to see which source the agent used.
5.  **Expand Anytime:**
    * Upload more files and click **"🚀 Process & Embed Documents"** again. Only the new files are processed.
6.  **Export or Restart:**
    * Click **"📥 Download Chat History"** to save your insights as a JSON file.
    * Click **"🔄 Reset Conversation"** to start a new topic. Then click **"🚀 Process & Embed Documents"** again to rebuild the index.

---

## 💡 Best Practices & FAQ

* **What happens when the answer is not in my documents?**
    The agent is instructed to search the documents first. If they do not help, it may answer from the model's own knowledge or use the web search tool. Because of this, an answer is not always taken from your files. Open the tool cards under the question to see what the document search returned and whether a web search was made.

* **How can I check where an answer came from?**
    Look at the cards that appear under your question. A card named `search_info_in_document` shows the query that the agent wrote and the document text that came back. A card named `Web Search` means that the internet was used.

* **How should I ask about tables and CSV files?**
    Each CSV row is stored as its own small document, and each document search returns only 3 chunks. Questions about specific rows or values work best. Questions that need the whole table at once, such as totals or averages over every row, go beyond what a few retrieved rows can support.

* **Do scanned PDFs work?**
    The app reads the text that is stored inside a PDF. A scanned PDF that contains only images has no text to read, so the file is skipped with a warning. Use a PDF with selectable text, or run OCR on it first.

* **Why does the AI seem to forget the earlier conversation?**
    The memory belongs to the agent, and the agent is rebuilt whenever you process new documents or change the language or the creativity level. The messages stay on the screen, but the agent starts with a fresh memory. If the conversation depends on earlier answers, restate the needed context in your next question.

* **Why did the index disappear after I clicked Reset Conversation?**
    The reset clears the index on purpose so that a new topic starts clean. The files stay in the uploader, so click **Process & Embed Documents** again to rebuild the index.

* **Is my question sent to the internet?**
    When the agent decides to use `Web Search`, the search text that it writes is sent to DuckDuckGo. The document search itself stays inside the app, although the chunks and questions are still sent to Google's API for embedding and answering.

---

## 📷 Gallery

This gallery shows the app in three screenshots, from the landing page to an answered question. Each image has a short explanation of what it shows, what it is for, and what is happening in it.

### 1. Landing Interface
![Home UI](assets/home_ui.png)
This is the screen right after the app opens, before an API key is entered. The sidebar shows the **System Configuration** section with an empty **Google Gemini API Key** field, **Response Language** set to English, the **Reset Conversation** button, and the **Model Settings** section with the **Creativity Level (Temperature)** slider at 0.30. The main area shows the title "DocuTalk-AI: Interactive Document Intelligence" and a short description that explains how to upload files from the sidebar and ask questions. A yellow warning reads "Access Denied: Please provide a valid Google API Key in the sidebar." The chat box is already visible at the bottom.

### 2. Comprehensive Sidebar Controls
![Sidebar Settings](assets/sidebar.png)
This screenshot shows the lower part of the sidebar, which is not visible in the landing screenshot. It starts with the **Upload Reference Documents** box, which accepts PDF, CSV, MD, and TXT files up to 200MB per file. The sidebar is narrow, so the list of formats is shortened with an ellipsis. Under it, a blue message says that the app is awaiting documents, and the **Process & Embed Documents** button is ready to build the knowledge base. Further down, the **Download Chat History** button is greyed out because there is no conversation yet. At the bottom are the collapsed **How To Use** and **Frequently Asked Questions** panels and the footer with the author name, "Powered by Google Gemini," and the LinkedIn and Email links.

### 3. Interactive Analysis & Chat
![Active Session](assets/used_ui.png)
This screenshot shows a working session. The API key is filled in, the language is English, the temperature is 0.30, and the upload box is visible at the bottom of the sidebar. Above the chat, the collapsed **Recommended Questions (Click to Copy)** panel is visible. The user asked "Summarize the entire document in 3 concise paragraphs," which is one of the recommended prompts. Under the question, the live tool cards show the agent's work. The first card, `search_info_in_document: summarize the entire document`, shows that the agent searched the uploaded documents first, with the query it wrote itself. The second card, "Complete!", marks the end of the run. The answer below summarizes the uploaded document, a CV in this demo, in English. This is the core experience of the app, where the answer comes together with a visible record of how the agent got it.

---

## ⚠️ System Limitations

### 🏗️ Architectural Limitations
* **Session volatility.** The FAISS index lives in memory (Streamlit session state). Refreshing the browser clears the index, the chat, the agent, and the processed files list, so documents have to be uploaded and processed again. Downloading the chat history before refreshing keeps the conversation.
* **Agent overhead.** The agent can take several reasoning steps and several model calls for one question, and the conversation summary also uses the model. This makes answers slower and uses more API quota than a fixed retrieval pipeline would.
* **Less predictable behavior.** The agent follows its instructions through the language model, so the priority order is a strong guide and not a guarantee. The model may choose a different tool order or write a step in the wrong format. Parsing errors are handled, but the quality of a run can still vary.
* **Answers may come from outside your files.** Because the agent can use its own knowledge and a web search, an answer is not always based on your documents. The app does not mark the source inside the answer text, so the tool cards under the question are the way to check it.
* **Retrieval limit.** Each document search returns the 3 chunks that rank as closest to the agent's query. If the needed information is not in those chunks, or is spread across many parts of a long document, the answer can be incomplete. Very broad questions, such as asking for a summary of the entire document, are built from the retrieved chunks and may leave out parts.
* **No page numbers or scores.** The tool cards show the retrieved text, but the app does not show page numbers or similarity scores.
* **Memory resets when the agent is rebuilt.** Processing new documents or changing the language or the creativity level creates a new agent with an empty summary memory, even though the earlier messages stay on the screen.
* **Web search depends on an outside service.** The DuckDuckGo search can be rate limited or unavailable. When it is rate limited, the app shows a notice that the web search tool is unavailable or rate limited and asks the user to try again. Other web search failures are shown as a general error message with the technical details.
* **Bring your own API key.** The app depends on the user's own Gemini key and its quota. Indexing documents and answering questions both use the API, so the quota can run out. Chunks of your documents and your questions are sent to Google's API for embedding and answering.
* **Runtime downloads.** The ReAct prompt template is downloaded from the LangSmith hub each time the agent is built, so the app needs a working internet connection beyond the Gemini API itself.
* **File recognition by name.** A new file with the same name as an already processed file is skipped as a duplicate, even if its content is different.
* **No OCR.** Scanned PDFs without selectable text are skipped.
* **UTF-8 text only.** TXT, MD, and CSV files are read as UTF-8, so a file saved with another encoding can fail to load. The app then shows an error message, and re-saving the file as UTF-8 solves it.

### 🔬 Model & Domain Limitations
* **Answers are not guaranteed to be correct.** The instructions tell the model to rely on your documents first, but a language model can still make mistakes. Check important facts, numbers, and quotes against the original document.
* **Retrieval can miss.** If the agent's query uses different words from the document, retrieval may rank the wrong chunks first. Rephrasing the question often helps.
* **Tabular data has limits.** Each CSV row is a separate small document, so questions that require calculating over the whole table are not reliable.
* **Language enforcement is instruction-based.** The language rule is part of the agent's instructions. It guides the model, and it is not a technical filter.

---

## 🚀 Future Work
* **Show sources inside the answer.** Add the source file name, and the page of a PDF, to each answer so that the origin is clear without opening the tool cards.
* **Option to turn off web search.** Let users restrict the agent to their documents only when privacy or strictness matters.
* **Persistent index.** Save the FAISS index, or use a hosted vector database, so that documents survive a page refresh.
* **Keep the memory when the agent is rebuilt.** Carry the conversation summary over to the new agent, so that adding documents or changing a setting does not restart the context.
* **Adjustable retrieval settings.** Let users choose the number of retrieved chunks, the chunk size, and the overlap from the sidebar.
* **Content-based duplicate detection.** Recognize files by a hash of their content instead of only by name.
* **OCR support.** Read scanned PDFs by adding an OCR step before indexing.
* **Model selection in the UI.** Allow switching between Gemini models from the sidebar.

---
**Author:** [Silvio Christian, Joe](https://www.linkedin.com/in/silvio-christian-joe)
*"Unlock insights from your documents instantly."*
