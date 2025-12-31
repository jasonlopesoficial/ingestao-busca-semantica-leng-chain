"""
Script de ingestão do PDF para o banco de dados PostgreSQL com pgVector.
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres import PGVector
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Carrega variáveis de ambiente
load_dotenv()

# Configurações
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
COLLECTION_NAME = "document_embeddings"

# Caminho do PDF (na raiz do projeto)
PDF_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "document.pdf")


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


def load_pdf(pdf_path: str):
    """Carrega o PDF e retorna os documentos."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Arquivo PDF não encontrado: {pdf_path}")

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"PDF carregado: {len(documents)} página(s)")
    return documents


def split_documents(documents):
    """Divide os documentos em chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )

    chunks = text_splitter.split_documents(documents)
    print(f"Documento dividido em {len(chunks)} chunks")
    return chunks


def ingest_to_database(chunks, embeddings, connection_string):
    """Armazena os chunks no banco de dados com pgVector."""

    # Cria o vector store e adiciona os documentos
    vector_store = PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        connection=connection_string,
        pre_delete_collection=True,  # Limpa a coleção antes de inserir
    )

    print(f"Ingestão concluída! {len(chunks)} chunks armazenados no banco de dados.")
    return vector_store


def main():
    """Função principal de ingestão."""
    print("=" * 50)
    print("Iniciando processo de ingestão do PDF")
    print("=" * 50)

    # Verifica se o arquivo PDF existe
    if not os.path.exists(PDF_PATH):
        print(f"\nERRO: Arquivo '{PDF_PATH}' não encontrado!")
        print("Por favor, coloque o arquivo 'document.pdf' na raiz do projeto.")
        return

    # Obtém configurações
    connection_string = get_connection_string()
    embeddings = get_embeddings()

    provider = os.getenv("EMBEDDING_PROVIDER", "openai")
    print(f"\nProvider de embeddings: {provider}")
    print(f"Conexão: {connection_string.replace(os.getenv('DATABASE_PASSWORD', 'postgres'), '****')}")

    # Carrega e processa o PDF
    print("\n1. Carregando PDF...")
    documents = load_pdf(PDF_PATH)

    print("\n2. Dividindo em chunks...")
    chunks = split_documents(documents)

    print("\n3. Gerando embeddings e salvando no banco...")
    ingest_to_database(chunks, embeddings, connection_string)

    print("\n" + "=" * 50)
    print("Processo de ingestão finalizado com sucesso!")
    print("=" * 50)


if __name__ == "__main__":
    main()
