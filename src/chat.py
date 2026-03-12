#!/usr/bin/env python3
"""
Script de chat interativo.
Interface CLI para fazer perguntas sobre o PDF usando RAG (Retrieval-Augmented Generation).
"""
import os
import sys
from dotenv import load_dotenv
from langchain_postgres import PGVector
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

# Carregar variáveis de ambiente
load_dotenv()

# Configurações
DATABASE_URL = os.getenv("DATABASE_URL")
COLLECTION_NAME = "pdf_documents"

# Template do prompt para RAG (conforme especificação do desafio)
PROMPT_TEMPLATE = """CONTEXTO:
{context}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{question}

RESPONDA A "PERGUNTA DO USUÁRIO" """


def get_embeddings():
    """Retorna o modelo de embeddings com fallback automático."""
    # Tentar OpenAI primeiro (sem rate limit restritivo)
    if os.getenv("OPENAI_API_KEY"):
        try:
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            embeddings.embed_query("teste")
            return embeddings
        except Exception as e:
            print(f"❌ OpenAI falhou: {str(e)[:150]}")
            print("⏭️  Tentando próximo provedor...")

    # Tentar Google Gemini como fallback
    if os.getenv("GOOGLE_API_KEY"):
        try:
            embeddings = GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001",
                task_type="retrieval_query"
            )
            embeddings.embed_query("teste")
            return embeddings
        except Exception as e:
            print(f"❌ Google Gemini falhou: {str(e)[:100]}")

    print("\n❌ ERRO: Nenhum provedor de embeddings funcionou!")
    print("Configure OPENAI_API_KEY (recomendado) ou GOOGLE_API_KEY no arquivo .env")
    sys.exit(1)


def get_llm():
    """Retorna o LLM com fallback automático."""
    # Tentar Google Gemini 2.5 Flash Lite primeiro
    if os.getenv("GOOGLE_API_KEY"):
        try:
            print("🤖 Tentando Google Gemini 2.5 Flash Lite...")
            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)
            # Teste rápido
            llm.invoke("oi")
            print("✅ Google Gemini 2.5 Flash Lite funcionando!")
            return llm
        except Exception as e:
            print(f"❌ Google Gemini 2.5 Flash falhou: {str(e)[:150]}")
            print("⏭️  Tentando próximo provedor...")

    # Tentar OpenAI como fallback
    if os.getenv("OPENAI_API_KEY"):
        try:
            print("🤖 Tentando OpenAI GPT-4 Mini...")
            llm = ChatOpenAI(model="gpt-4-mini", temperature=0)
            # Teste rápido
            llm.invoke("oi")
            print("✅ OpenAI GPT-4 Mini funcionando!")
            return llm
        except Exception as e:
            print(f"❌ OpenAI falhou: {str(e)[:100]}")

    print("\n❌ ERRO: Nenhum provedor de LLM funcionou!")
    print("Configure GOOGLE_API_KEY ou OPENAI_API_KEY no arquivo .env")
    sys.exit(1)


def format_docs(docs):
    """Formata os documentos recuperados para o contexto."""
    return "\n\n".join(doc.page_content for doc in docs)


def setup_rag_chain():
    """Configura a chain RAG com retriever e LLM."""
    # Obter embeddings e LLM
    embeddings = get_embeddings()
    llm = get_llm()

    # Conectar ao vector store
    vectorstore = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=DATABASE_URL,
    )

    # Criar retriever (k=10 conforme especificação)
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 10}
    )

    # Criar prompt
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    # Criar chain RAG
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def chat():
    """Interface de chat interativo."""
    print("=" * 80)
    print("💬 Chat Interativo - Sistema RAG de PDF")
    print("=" * 80)
    print("Digite suas perguntas sobre o documento PDF.")
    print("Para sair, digite 'exit', 'quit' ou pressione Ctrl+C\n")

    try:
        # Configurar RAG chain
        print("🔧 Inicializando sistema RAG...")
        rag_chain = setup_rag_chain()
        print("✅ Sistema pronto!\n")

        # Loop de chat
        while True:
            # Obter pergunta do usuário
            question = input("👤 Você: ").strip()

            # Verificar se quer sair
            if question.lower() in ['exit', 'quit', 'sair']:
                print("\n👋 Até logo!")
                break

            # Ignorar entradas vazias
            if not question:
                continue

            # Processar pergunta
            print("\n🤔 Pensando...\n")
            try:
                response = rag_chain.invoke(question)
                print(f"🤖 Assistente: {response}\n")
            except Exception as e:
                print(f"❌ Erro ao processar pergunta: {e}\n")

    except KeyboardInterrupt:
        print("\n\n👋 Chat encerrado pelo usuário. Até logo!")
    except Exception as e:
        print(f"\n❌ Erro: {e}")
        sys.exit(1)


if __name__ == "__main__":
    chat()
