# KubeDocs Copilot

A local AI assistant that answers questions about the Kubernetes documentation, with links to its sources.

## What is this project?

Ask a question in natural language. KubeDocs Copilot finds relevant parts of the Kubernetes documentation and writes an answer using only those parts. If the docs don't contain the answer, it says so. It uses RAG (Retrieval-Augmented Generation), a way to find information before generating an answer.

## Why?

- Keyword search can miss the meaning of a question.
- General chatbots can invent commands or mix documentation versions.
- Answers should match your Kubernetes version and be easy to verify.

## How it works

Prepare: read the docs, clean them, cut them into pieces, and store them.

Answer: find the best pieces for a question, then let the AI write an answer with sources.

## Technologies

Python and FastAPI: the backend.

Ollama with llama3.1:8b for writing answers and nomic-embed-text for understanding text meaning: local AI models.

Qdrant: stores vectors for search by meaning, in local mode with no server.

rank-bm25: searches by keywords.

React, TypeScript, and Vite: the chat interface.

python-frontmatter and pytest: reading documentation and testing.

Everything runs locally, free, and private.

## Data source

The project uses the official Kubernetes documentation for versions 1.36 and 1.37. The sections used for now are concepts, tasks, and tutorials. The Kubernetes project is credited as the source of the documentation.

## Where we are now

The project is being built step by step. The environment is ready, including the project folders, Python setup, local AI models llama3.1:8b and nomic-embed-text, and a health check script that confirms everything works.

The Kubernetes documentation for versions 1.36 and 1.37 has been downloaded and cleaned. About 790 pages are loaded, and formatting noise from the website generator has been removed so the text is readable.

We are now working on chunking: cutting each page into small pieces so the system can search them. The settings and data structures are defined; next we will split pages by headings and build the pieces. Coming next are storing the pieces for search, searching by meaning and keywords, generating answers with sources, the API, the chat interface, and measuring answer quality.



This README is updated after each step of the project.
