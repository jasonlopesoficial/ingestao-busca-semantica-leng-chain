"""
CLI para interação com o usuário - Chat baseado em RAG.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from search import search, format_context

# Carrega variáveis de ambiente
load_dotenv()

# Template do prompt conforme especificação
PROMPT_TEMPLATE = """CONTEXTO:
{contexto}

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
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""


def get_llm():
    """Retorna o modelo LLM baseado na configuração."""
    provider = os.getenv("EMBEDDING_PROVIDER", "openai").lower()

    if provider == "gemini":
        return ChatGoogleGenerativeAI(
            model="gemini-2.0-flash-lite",
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0
        )
    else:
        return ChatOpenAI(
            model="gpt-4o-mini",
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            temperature=0
        )


def ask_question(question: str) -> str:
    """
    Processa uma pergunta do usuário.

    Args:
        question: A pergunta do usuário

    Returns:
        A resposta gerada pelo LLM
    """
    # 1. Busca os 10 resultados mais relevantes
    results = search(question, k=10)

    # 2. Formata o contexto
    context = format_context(results)

    # 3. Monta o prompt
    prompt = PROMPT_TEMPLATE.format(
        contexto=context,
        pergunta=question
    )

    # 4. Chama o LLM
    llm = get_llm()
    response = llm.invoke(prompt)

    return response.content


def main():
    """Função principal do chat CLI."""
    print("=" * 60)
    print("  Chat RAG - Perguntas sobre o documento PDF")
    print("=" * 60)
    print("\nDigite 'sair' para encerrar o chat.\n")

    while True:
        print("-" * 60)
        question = input("Faça sua pergunta:\n\nPERGUNTA: ").strip()

        if question.lower() in ['sair', 'exit', 'quit', 'q']:
            print("\nEncerrando chat. Até logo!")
            break

        if not question:
            print("Por favor, digite uma pergunta.")
            continue

        try:
            response = ask_question(question)
            print(f"RESPOSTA: {response}\n")
        except Exception as e:
            print(f"\nErro ao processar pergunta: {e}")
            print("Verifique se o banco de dados está rodando e se a ingestão foi realizada.\n")


if __name__ == "__main__":
    main()
