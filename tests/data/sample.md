# Sample Markdown Document

## What is Retrieval-Augmented Generation?

Retrieval-Augmented Generation (RAG) grounds a language model's answers in
real documents rather than relying only on the model's training data. It
has two stages:

1. **Retrieval** — find the most relevant pieces of text for a given
   question using vector similarity search.
2. **Generation** — feed the retrieved text to a language model as context
   so it can produce a grounded, citable answer.

## Why use pgvector?

`pgvector` is a PostgreSQL extension that adds a native vector column type
and nearest-neighbor search operators, so embeddings can be stored and
queried directly in a relational database without a separate vector store.
