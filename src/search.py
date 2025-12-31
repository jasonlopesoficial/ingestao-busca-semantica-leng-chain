"""
Script de busca semântica no banco de dados PostgreSQL com pgVector.
"""

import os
from dotenv import load_dotenv
from langchain_postgres import PGVector
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Carrega variáveis de ambiente
load_dotenv()

# Configurações
COLLECTION_NAME = "document_embeddings"
K_RESULTS = 10  # Número de resultados a retornar


def get_connection_string():
    """Retorna a string de conexão com o PostgreSQL."""
    host = os.getenv("DATABASE_HOST", "localhost")
    port = os.getenv("DATABASE_PORT", "5432")
    database = os.getenv("DATABASE_NAME", "vectordb")
    user = os.getenv("DATABASE_USER", "postgres")
    password = os.getenv("DATABASE_PASSWORD", "postgres")

    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{database}"


def get_embeddings():
    """Retorna o modelo de embeddings baseado na configuração."""
    provider = os.getenv("EMBEDDING_PROVIDER", "openai").lower()

    if provider == "gemini":
        return GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )
    else:
        return OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )


def get_vector_store():
    """Retorna a instância do vector store conectada ao banco."""
    connection_string = get_connection_string()
    embeddings = get_embeddings()

    vector_store = PGVector(
        collection_name=COLLECTION_NAME,
        connection=connection_string,
        embeddings=embeddings,
    )

    return vector_store


def search(query: str, k: int = K_RESULTS):
    """
    Realiza busca semântica no banco de dados.

    Args:
        query: A pergunta ou termo de busca
        k: Número de resultados a retornar (padrão: 10)

    Returns:
        Lista de tuplas (documento, score)
    """
    vector_store = get_vector_store()
    results = vector_store.similarity_search_with_score(query, k=k)
    return results


def format_context(results):
    """
    Formata os resultados da busca como contexto para o LLM.

    Args:
        results: Lista de tuplas (documento, score)

    Returns:
        String com o contexto formatado
    """
    context_parts = []

    for i, (doc, score) in enumerate(results, 1):
        context_parts.append(f"[Trecho {i}] {doc.page_content}")

    return "\n\n".join(context_parts)


def main():
    """Função para testar a busca."""
    print("=" * 50)
    print("Teste de Busca Semântica")
    print("=" * 50)

    query = input("\nDigite sua pergunta: ")

    print("\nBuscando...")
    results = search(query)

    print(f"\nEncontrados {len(results)} resultados:\n")

    for i, (doc, score) in enumerate(results, 1):
        print(f"--- Resultado {i} (Score: {score:.4f}) ---")
        print(doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content)
        print()


if __name__ == "__main__":
    main()
