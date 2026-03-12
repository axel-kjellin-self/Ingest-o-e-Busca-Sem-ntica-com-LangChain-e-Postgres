#!/usr/bin/env python3
"""
Script de busca com k customizável.
Permite buscar mais chunks para encontrar todas as ocorrências.
"""
import os
import sys
from dotenv import load_dotenv
from langchain_postgres import PGVector
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Carregar variáveis de ambiente
load_dotenv()

# Configurações
DATABASE_URL = os.getenv("DATABASE_URL")
COLLECTION_NAME = "pdf_documents"


def get_embeddings():
    """Retorna o modelo de embeddings com fallback automático."""
    # Tentar OpenAI primeiro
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


def search(query: str, k: int = 10):
    """
    Busca por similaridade no banco vetorial.

    Args:
        query: Pergunta/consulta do usuário
        k: Número de resultados a retornar
    """
    print(f"🔍 Buscando por: '{query}'")
    print(f"📊 Retornando top {k} resultados\n")

    # Obter modelo de embeddings
    embeddings = get_embeddings()

    # Conectar ao vector store
    try:
        vectorstore = PGVector(
            embeddings=embeddings,
            collection_name=COLLECTION_NAME,
            connection=DATABASE_URL,
        )

        # Busca por similaridade com scores
        results = vectorstore.similarity_search_with_score(query, k=k)

        if not results:
            print("❌ Nenhum resultado encontrado")
            return

        # Exibir resultados
        print("=" * 80)
        for i, (doc, score) in enumerate(results, 1):
            print(f"\n📄 Resultado {i} - Score: {score:.4f}")
            print("-" * 80)
            print(f"Conteúdo:\n{doc.page_content}")
            print(f"\nMetadata: {doc.metadata}")
            print("-" * 80)

        print(f"\n✅ Busca concluída! Total: {len(results)} resultados")

    except Exception as e:
        print(f"❌ Erro durante a busca: {e}")
        sys.exit(1)


if __name__ == "__main__":
    # Verificar se a query foi fornecida
    if len(sys.argv) < 2:
        print("❌ Uso: python src/search_all.py 'sua pergunta' [k]")
        print("Exemplo: python src/search_all.py 'empresas de 2020' 20")
        print("\nOnde:")
        print("  - 'sua pergunta': query de busca")
        print("  - k (opcional): número de resultados (padrão: 10)")
        sys.exit(1)

    # Obter query e k dos argumentos
    query = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    # Realizar busca
    search(query, k)
