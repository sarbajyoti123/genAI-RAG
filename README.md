Multi-Format Document Support: Implemented document processing for PDF, DOCX, PPTX, TXT, EML, JPG, JPEG, and PNG files.

Document Parsing: Extracted text, tables, and images from PDF, DOCX, and PPTX files, along with plain text from TXT files and email bodies from EML files.

Gemini Vision OCR: Integrated Google Gemini Vision to extract text from images, including embedded images in documents and email attachments.

Content Merging: Combined extracted text, table content, and OCR results into unified document content for further processing.

Semantic Chunking: Implemented LangChain's SemanticChunker to split documents into meaningful chunks based on semantic similarity and contextual changes.

Google Gemini Embeddings: Integrated Gemini embedding models to convert document chunks into vector representations.

ChromaDB Vector Storage: Implemented ChromaDB to store and manage document embeddings for efficient similarity searches.

Context-Based Information Retrieval: Developed a retriever to identify and fetch relevant document chunks based on user queries.

Gemini LLM Integration: Integrated Google Gemini LLM to generate context-aware answers using retrieved document information.

Conversational Memory: Implemented chat memory using LangGraph's InMemorySaver and thread-based session management to retain conversation history and support follow-up questions.

Multi-Turn Question Answering: Enabled users to ask multiple related questions while maintaining conversational context.

ReAct Agent Integration: Implemented a Reasoning and Acting (ReAct) agent using LangChain to dynamically select and execute tools based on user queries.

Internet Search Integration: Integrated DuckDuckGoSearchResults to retrieve relevant information from the internet for questions requiring external knowledge.

RAG as an Agent Tool: Integrated the existing RAG pipeline as a callable tool, enabling the ReAct agent to retrieve information from uploaded documents.

Intelligent Tool Selection: Enabled the ReAct agent to choose between document-based retrieval and internet search depending on the user's question.

Hybrid Question Answering: Combined internal document knowledge with external web search results to generate comprehensive, context-aware responses.

Structured Output Generation: Implemented structured response generation using Pydantic models to ensure LLM responses follow predefined schemas and data formats.

Pydantic Output Validation: Integrated Pydantic-based validation to enforce field types, required attributes, and data constraints, improving response consistency and reliability.

End-to-End Agentic RAG Pipeline: Developed an integrated workflow combining multi-format document parsing, Gemini Vision OCR, semantic chunking, Gemini embeddings, ChromaDB, conversational memory, ReAct agent orchestration, internet search, structured output validation, and AI-powered question answering.

Project Summary

Developed a Multimodal Agentic RAG System using Python, LangChain, LangGraph, Google Gemini, ChromaDB, DuckDuckGo Search, and Pydantic, featuring multi-format document intelligence, OCR, semantic retrieval, conversational memory, autonomous tool selection, hybrid knowledge retrieval, and validated structured AI responses.
