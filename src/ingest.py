#!/usr/bin/env python3
"""
Script de ingestão do PDF.
Carrega o PDF, divide em chunks e armazena no banco de dados com embeddings.
"""
import os
import sys
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_postgres import PGVector
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai

# Carregar variáveis de ambiente
load_dotenv()

# Configurações
DATABASE_URL = os.getenv("DATABASE_URL")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))
PDF_PATH = "/app/document.pdf"

# Nome da coleção no banco de dados
COLLECTION_NAME = "pdf_documents"


def get_embeddings():
    """
    Retorna o modelo de embeddings com fallback automático.
    Tenta em ordem: OpenAI > Google Gemini
    """
    # Tentar OpenAI primeiro (sem rate limit restritivo)
    if os.getenv("OPENAI_API_KEY"):
        try:
            print("🔧 Tentando OpenAI Embeddings...")
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            # Testar com um embedding simples
            embeddings.embed_query("teste")
            print("✅ OpenAI Embeddings funcionando!")
            return embeddings
        except Exception as e:
            print(f"❌ OpenAI falhou: {str(e)[:150]}")
            print("⏭️  Tentando próximo provedor...")

    # Tentar Google Gemini como fallback
    if os.getenv("GOOGLE_API_KEY"):
        try:
            print("🔧 Tentando Google Gemini Embeddings...")
            embeddings = GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001",
                task_type="retrieval_document"
            )
            # Testar com um embedding simples
            embeddings.embed_query("teste")
            print("✅ Google Gemini Embeddings funcionando!")
            return embeddings
        except Exception as e:
            print(f"❌ Google Gemini falhou: {str(e)[:100]}")

    # Se nenhum provedor funcionou
    print("\n❌ ERRO: Nenhum provedor de embeddings funcionou!")
    print("Configure OPENAI_API_KEY (recomendado) ou GOOGLE_API_KEY no arquivo .env")
    print("Tentativas:")
    print("  - OpenAI: " + ("configurado" if os.getenv("OPENAI_API_KEY") else "não configurado"))
    print("  - Google Gemini: " + ("configurado" if os.getenv("GOOGLE_API_KEY") else "não configurado"))
    sys.exit(1)


def ingest_pdf():
    """
    Função principal de ingestão do PDF.
    """
    # Verificar se o PDF existe
    if not os.path.exists(PDF_PATH):
        print(f"❌ Erro: PDF não encontrado em {PDF_PATH}")
        print("Coloque seu PDF como 'document.pdf' na raiz do projeto")
        sys.exit(1)

    print(f"📄 Carregando PDF: {PDF_PATH}")

    # 1. Carregar PDF
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    print(f"✅ PDF carregado: {len(documents)} páginas")

    # 2. Dividir em chunks
    print(f"✂️  Dividindo em chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Criados {len(chunks)} chunks")

    # 3. Obter modelo de embeddings
    embeddings = get_embeddings()

    # 4. Criar/atualizar vector store no PostgreSQL
    print(f"💾 Armazenando chunks no PostgreSQL (collection: {COLLECTION_NAME})")
    print("⏳ Gerando embeddings e armazenando com rate limiting...")

    # Detectar se está usando Google (tem rate limit baixo no tier gratuito)
    is_google = isinstance(embeddings, GoogleGenerativeAIEmbeddings)

    # Configurar batch size baseado no provider
    if is_google:
        batch_size = 10  # Google free tier: 100 RPM, então 10 chunks por batch
        delay_between_batches = 8  # 8 segundos entre batches = ~7.5 chunks/seg
        print(f"🔧 Usando Google Gemini: processando em batches de {batch_size} chunks")
        print(f"⏱️  Delay entre batches: {delay_between_batches}s (respeitando rate limit)")
    else:
        batch_size = 50  # OpenAI tem limites mais altos
        delay_between_batches = 1
        print(f"🔧 Usando OpenAI: processando em batches de {batch_size} chunks")

    try:
        # Processar em batches
        total_batches = (len(chunks) + batch_size - 1) // batch_size

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            batch_num = (i // batch_size) + 1

            print(f"\n📦 Processando batch {batch_num}/{total_batches} ({len(batch)} chunks)...")

            # Primeira batch: criar vectorstore (com pre_delete_collection)
            if i == 0:
                vectorstore = PGVector.from_documents(
                    documents=batch,
                    embedding=embeddings,
                    collection_name=COLLECTION_NAME,
                    connection=DATABASE_URL,
                    pre_delete_collection=True,
                )
                print(f"✅ Batch {batch_num} processado!")
            else:
                # Batches seguintes: adicionar documentos
                vectorstore.add_documents(batch)
                print(f"✅ Batch {batch_num} processado!")

            # Delay entre batches (exceto no último)
            if i + batch_size < len(chunks):
                print(f"⏳ Aguardando {delay_between_batches}s antes do próximo batch...")
                time.sleep(delay_between_batches)

        print("\n" + "="*60)
        print("✅ Ingestão concluída com sucesso!")
        print(f"📊 Total de chunks armazenados: {len(chunks)}")
        print(f"📦 Total de batches processados: {total_batches}")
        print(f"🗄️  Collection: {COLLECTION_NAME}")
        print("="*60)

    except Exception as e:
        print(f"\n❌ Erro durante a ingestão: {e}")
        print("\n💡 Dicas:")
        if "429" in str(e) or "quota" in str(e).lower():
            print("  - Erro de quota/rate limit do Google Gemini")
            print("  - Tente novamente em alguns minutos")
            print("  - Ou adicione créditos na OpenAI para usar como alternativa")
        sys.exit(1)


if __name__ == "__main__":
    ingest_pdf()
