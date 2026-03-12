# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PDF RAG (Retrieval-Augmented Generation) system using LangChain, PostgreSQL with pgvector, and multiple LLM providers. The system processes PDF documents, stores them as vector embeddings, and allows users to ask questions about the content via terminal.

## Architecture

### Three-Script Design

1. **src/ingest.py** - PDF Ingestion
   - Loads PDF using PyPDFLoader
   - Splits into chunks (1000 chars, 150 overlap) using RecursiveCharacterTextSplitter
   - Generates embeddings (OpenAI or Google Gemini)
   - Stores in PostgreSQL using langchain_postgres.PGVector

2. **src/search.py** - Vector Search
   - Connects to PGVector database
   - Performs similarity_search_with_score(query, k=10)
   - Returns top 10 most similar chunks with scores

3. **src/chat.py** - Interactive RAG Chat
   - Sets up RAG chain with retriever (k=10) and LLM
   - Supports multiple LLM providers (Google Gemini primary, OpenAI GPT-4 fallback)
   - Interactive loop for Q&A

### Data Flow

**Ingestion:**
```
document.pdf → PyPDFLoader → RecursiveCharacterTextSplitter (1000/150) →
Embeddings → PGVector.from_documents() → PostgreSQL
```

**Search:**
```
Query → Embeddings → similarity_search_with_score(k=10) → Top 10 chunks
```

**Chat:**
```
Question → Retriever (k=10) → Context → LLM → Answer
```

### Database Schema

- **PostgreSQL with pgvector extension**
- Collection name: `pdf_documents`
- Each chunk stored with:
  - page_content (text)
  - embedding (vector)
  - metadata (page number, source)

## Common Development Commands

### Docker Operations
```bash
# Build and start services
docker-compose up -d --build

# Check service status
docker-compose ps

# View logs
docker-compose logs -f app

# Stop services
docker-compose down

# Stop and remove all data
docker-compose down -v
```

### Running Scripts
```bash
# Ingest PDF
docker-compose exec app python src/ingest.py

# Search (one-off query)
docker-compose exec app python src/search.py "your question"

# Interactive chat
docker-compose exec app python src/chat.py

# Access container shell
docker-compose exec app bash
```

### Database Operations
```bash
# Access PostgreSQL
docker-compose exec postgres psql -U postgres -d vectordb

# Check pgvector extension
docker-compose exec postgres psql -U postgres -d vectordb -c "SELECT * FROM pg_extension WHERE extname='vector';"

# List collections
docker-compose exec postgres psql -U postgres -d vectordb -c "\dt"
```

## Configuration

### Required Environment Variables
- `OPENAI_API_KEY` (recommended) or `GOOGLE_API_KEY`
- `DATABASE_URL` (auto-configured in docker-compose)

### Optional Environment Variables
- `CHUNK_SIZE` - default 1000
- `CHUNK_OVERLAP` - default 150

### Provider Priority Order

**Embeddings (ingest.py, search.py, chat.py):**
1. **OpenAI** (primary) - requires `OPENAI_API_KEY` - No rate limit issues
2. **Google Gemini Embedding** (fallback) - requires `GOOGLE_API_KEY` - Free tier has restrictive limits

**LLM/Chat (chat.py only):**
1. **Google Gemini 2.5 Flash** (primary) - requires `GOOGLE_API_KEY` - Fast and efficient
2. **OpenAI GPT-4** (fallback) - requires `OPENAI_API_KEY` - High quality responses

**Recommended Setup:**
- Use OpenAI for embeddings (reliable, no rate limits)
- Use Google Gemini 2.5 Flash for chat (fast, cost-effective)

## Key Dependencies

- `langchain` - Main RAG framework
- `langchain-postgres` - PGVector integration (NOT generic pgvector)
- `langchain-openai` - OpenAI embeddings and LLM
- `langchain-google-genai` - Google Gemini embeddings and LLM
- `pypdf` - PDF loading
- `psycopg2-binary` - PostgreSQL adapter

## Important Notes

- **Embeddings must match** between ingest and search/chat
- **Chunking parameters** are fixed at 1000/150 per specification
- **Search always uses k=10** for similarity_search_with_score
- **Collection name** is hardcoded as "pdf_documents"
- **Pre-delete collection** is True in ingest.py (overwrites previous data)
