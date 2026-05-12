# Agentic AI System for Automated Bug Detection and Fixing

## Overview

This project is an AI-powered debugging framework designed to automatically analyze software bugs and generate contextual fix suggestions using Retrieval-Augmented Generation (RAG), AST-based semantic retrieval, and Large Language Models (LLMs).

The system integrates GitHub repository analysis, multi-step agentic reasoning, and structured output generation to assist developers in debugging large-scale software repositories.

---

# Features

* GitHub repository integration
* AST-based code analysis
* Semantic retrieval using embeddings
* Retrieval-Augmented Generation (RAG)
* Multi-step agentic reasoning pipeline
* Bug explanation and fix generation
* Streamlit-based interactive dashboard
* Evaluation and confidence metrics

---

# System Workflow

1. Fetch repository and issues from GitHub
2. Perform AST-based code extraction
3. Generate embeddings for semantic retrieval
4. Build contextual prompts
5. Execute LLM reasoning
6. Reflect and refine generated fixes
7. Display structured results

---

# Project Structure

```text
project/
│
├── agent/
│   └── core.py
│
├── config/
│   └── settings.py
│
├── evaluation/
│   └── metrics.py
│
├── gh_client/
│   └── client.py
│
├── llm/
│   ├── client.py
│   ├── parser.py
│   └── prompts.py
│
├── retrieval/
│   ├── context_builder.py
│   └── embedder.py
│
├── app.py
├── requirements.txt
├── utils.py
└── README.md
```

---

# Technologies Used

* Python
* Streamlit
* GitHub API
* Large Language Models (LLMs)
* AST Parsing
* Retrieval-Augmented Generation (RAG)

---

# Prerequisites

Before running the project, ensure the following are installed:

* Python 3.10 or higher
* Git
* Internet connection
* GitHub account
* OpenAI API key (or equivalent LLM API)

---

# Installation and Setup

## Step 1 — Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

---

## Step 2 — Navigate to Project Folder

```bash
cd YOUR_REPOSITORY
```

---

## Step 3 — Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux/macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Step 4 — Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Environment Variables Setup

Create a `.env` file in the root directory.

Example:

```env
OPENAI_API_KEY=your_openai_api_key
GITHUB_TOKEN=your_github_token
```

---

# Running the Application

Run the Streamlit application:

```bash
streamlit run app.py
```

---

# Application Workflow

1. Open the Streamlit dashboard
2. Enter GitHub repository URL
3. Fetch repository issues
4. Select an issue
5. Run AI analysis
6. View generated bug explanations and fix suggestions

---

# Future Enhancements

* Execution-based validation
* Automated test generation
* Multi-agent collaboration
* CI/CD integration
* Self-learning feedback loops

---

# Limitations

* Does not execute generated fixes
* No runtime verification
* Depends on LLM output quality
* Requires internet connectivity

---

# Author

Shiva Jadi
