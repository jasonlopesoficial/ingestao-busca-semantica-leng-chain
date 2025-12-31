# Ingestão e Busca Semântica com LangChain e PostgreSQL

Sistema de perguntas e respostas baseado em RAG (Retrieval-Augmented Generation) que permite fazer perguntas sobre o conteúdo de documentos PDF.

## Estrutura do Projeto

```
├── docker-compose.yml      # Configuração do PostgreSQL com pgVector
├── requirements.txt        # Dependências Python
├── .env.example           # Template de variáveis de ambiente
├── docs/                  
│   ├── execute.txt        # Passo a passo simplificado para execução
├── src/
│   ├── ingest.py          # Script de ingestão do PDF
│   ├── search.py          # Script de busca semântica
│   └── chat.py            # CLI para interação com usuário
├── document.pdf           # PDF para ingestão (adicionar aqui)
└── README.md              # Este arquivo
```

## Pré-requisitos

- Python 3.9+
- Docker e Docker Compose
- Chave de API da OpenAI ou Google (Gemini)

## Configuração

### 1. Criar ambiente virtual

```bash
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate     # Windows
```

### 2. Instalar dependências

```bash
pip install -r requirements.txt
```

### 3. Configurar variáveis de ambiente

Copie o arquivo de exemplo e configure suas chaves:

```bash
cp .env.example .env
```

Edite o arquivo `.env` com suas configurações:

```env
# Para usar OpenAI
OPENAI_API_KEY=sua_chave_openai_aqui
EMBEDDING_PROVIDER=openai

# OU para usar Gemini
GOOGLE_API_KEY=sua_chave_google_aqui
EMBEDDING_PROVIDER=gemini
```

### 4. Adicionar o documento PDF

Coloque o arquivo PDF que deseja processar na raiz do projeto com o nome `document.pdf`.

## Execução

### 1. Subir o banco de dados

```bash
docker compose up -d
```

### 2. Executar ingestão do PDF

```bash
python src/ingest.py
```

Este script irá:
- Carregar o PDF
- Dividir em chunks de 1000 caracteres com overlap de 150
- Gerar embeddings para cada chunk
- Armazenar no PostgreSQL com pgVector

### 3. Rodar o chat

```bash
python src/chat.py
```

## Exemplo de uso

```
============================================================
  Chat RAG - Perguntas sobre o documento PDF
============================================================

Digite 'sair' para encerrar o chat.

------------------------------------------------------------
Faça sua pergunta:

PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: O faturamento foi de 10 milhões de reais.

------------------------------------------------------------
Faça sua pergunta:

PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
```

## Tecnologias utilizadas

- **Python**: Linguagem de programação
- **LangChain**: Framework para aplicações com LLMs
- **PostgreSQL + pgVector**: Banco de dados vetorial
- **OpenAI/Gemini**: Modelos de embeddings e LLM
- **Docker**: Containerização do banco de dados

## Configurações técnicas

| Parâmetro | Valor |
|-----------|-------|
| Tamanho do chunk | 1000 caracteres |
| Overlap | 150 caracteres |
| Resultados de busca (k) | 10 |
| Modelo embeddings (OpenAI) | text-embedding-3-small |
| Modelo embeddings (Gemini) | models/embedding-001 |
| Modelo LLM (OpenAI) | gpt-4o-mini |
| Modelo LLM (Gemini) | gemini-2.0-flash-lite |

## Parar o banco de dados

```bash
docker compose down
```

Para remover também os dados persistidos:

```bash
docker compose down -v
```
