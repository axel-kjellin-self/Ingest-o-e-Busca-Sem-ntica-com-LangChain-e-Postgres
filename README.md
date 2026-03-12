# Sistema RAG de PDF com LangChain e PostgreSQL

Sistema de Retrieval-Augmented Generation (RAG) que permite fazer perguntas sobre documentos PDF usando embeddings vetoriais e LLMs (Large Language Models).

## 📋 Pré-requisitos

- Docker
- Docker Compose
- API key de pelo menos um provedor (OpenAI ou Google Gemini)

## 🚀 Setup Rápido

### 1. Configurar Variáveis de Ambiente

Copie o arquivo de exemplo e configure suas API keys:

```bash
cp .env.example .env
```

Edite o arquivo `.env` e adicione pelo menos uma API key:

```env
# Para usar OpenAI
OPENAI_API_KEY=sk-...

# OU para usar Google Gemini
GOOGLE_API_KEY=...
```

### 2. Adicionar Documento PDF

Coloque seu arquivo PDF na raiz do projeto com o nome `document.pdf`:

```bash
cp seu_documento.pdf document.pdf
```

### 3. Iniciar Serviços

Construa e inicie os containers:

```bash
docker-compose up -d --build
```

Verifique se os serviços estão rodando:

```bash
docker-compose ps
```

### 4. Ingerir o PDF

Execute o script de ingestão para processar o PDF e armazenar no banco:

```bash
docker-compose exec app python src/ingest.py
```

O script irá:
- Carregar o PDF
- Dividir em chunks de 1000 caracteres com overlap de 150
- Gerar embeddings para cada chunk
- Armazenar no PostgreSQL com pgvector

### 5. Fazer Perguntas

Você tem duas opções:

#### Opção A: Busca Direta (Search)

Busca os 10 chunks mais similares à sua pergunta:

```bash
docker-compose exec app python src/search.py "Qual é o tema principal do documento?"
```

#### Opção B: Chat Interativo (Recomendado)

Inicia um chat interativo que usa RAG para responder perguntas:

```bash
docker-compose exec app python src/chat.py
```

No chat, você pode fazer perguntas consecutivas. Para sair, digite `exit` ou pressione `Ctrl+C`.

## 🔧 Configuração de Provedores

### Embeddings

O sistema suporta dois provedores de embeddings:

1. **OpenAI** (padrão se OPENAI_API_KEY estiver configurada)
   - Modelo: text-embedding-ada-002
   - Requer: `OPENAI_API_KEY`

2. **Google Gemini**
   - Modelo: models/embedding-001
   - Requer: `GOOGLE_API_KEY`

### LLM (Large Language Model)

O sistema suporta três provedores de LLM para o chat:

1. **OpenAI GPT-4** (prioridade 1)
   - Requer: `OPENAI_API_KEY`
   - Modelo: gpt-4

2. **Google Gemini** (prioridade 2)
   - Requer: `GOOGLE_API_KEY`
   - Modelo: gemini-pro

3. **Ollama** (prioridade 3 - opcional, LLM local)
   - Requer: Descomentar serviço ollama no docker-compose.yml
   - Configurar: `OLLAMA_BASE_URL=http://ollama:11434`
   - Fazer pull do modelo: `docker-compose exec ollama ollama pull llama2`

## 🛠️ Usando Ollama (LLM Local)

Se você quiser usar um LLM local sem custos de API:

1. Edite `docker-compose.yml` e descomente as linhas do serviço `ollama`
2. Reinicie os serviços: `docker-compose up -d`
3. Faça pull de um modelo:
   ```bash
   docker-compose exec ollama ollama pull llama2
   # ou
   docker-compose exec ollama ollama pull mistral
   ```
4. Configure no `.env`:
   ```env
   OLLAMA_BASE_URL=http://ollama:11434
   ```

## 📁 Estrutura do Projeto

```
├── docker-compose.yml      # Orquestração dos serviços
├── Dockerfile              # Container Python
├── requirements.txt        # Dependências Python
├── .env.example           # Template de configuração
├── .env                   # Suas configurações (não versionado)
├── src/
│   ├── ingest.py         # Script de ingestão do PDF
│   ├── search.py         # Script de busca vetorial
│   └── chat.py           # Interface de chat interativo
├── document.pdf          # Seu PDF (não versionado)
└── README.md             # Este arquivo
```

## 🔍 Como Funciona

### Ingestão (ingest.py)
```
document.pdf → PyPDFLoader → RecursiveCharacterTextSplitter (1000/150) →
Embeddings (OpenAI/Gemini) → PGVector → PostgreSQL
```

### Busca (search.py)
```
Query → Embeddings → similarity_search_with_score(k=10) →
Top 10 chunks mais similares
```

### Chat (chat.py)
```
Pergunta → Retriever (k=10) → Context → LLM (GPT-4/Gemini/Ollama) →
Resposta baseada no contexto
```

## 🐛 Troubleshooting

### Erro: "PDF não encontrado"
- Certifique-se de que há um arquivo `document.pdf` na raiz do projeto

### Erro: "Nenhuma API key configurada"
- Verifique se o arquivo `.env` existe e contém pelo menos uma API key válida

### Erro de conexão com PostgreSQL
- Verifique se o container postgres está rodando: `docker-compose ps`
- Reinicie os serviços: `docker-compose restart`

### Performance lenta na ingestão
- É normal! Gerar embeddings para muitos chunks pode demorar
- A velocidade depende do tamanho do PDF e da API de embeddings

### Chat não responde corretamente
- Verifique se a ingestão foi concluída com sucesso
- Tente fazer perguntas mais específicas sobre o conteúdo do documento
- O LLM só responde com base no contexto do PDF

## 🧹 Limpeza

Para parar e remover todos os containers e volumes:

```bash
docker-compose down -v
```

**Atenção**: Isso irá apagar todos os dados do banco de dados. Você precisará executar a ingestão novamente.

## 📊 Detalhes Técnicos

- **Chunking**: Chunks de 1000 caracteres com overlap de 150
- **Busca**: Top 10 resultados usando similarity_search_with_score
- **Banco de Dados**: PostgreSQL 15 com extensão pgvector
- **Python**: 3.11
- **Framework**: LangChain

## 📝 Licença

Este projeto é para fins educacionais.
