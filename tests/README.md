
# Project Genesis

Genesis is a private, local-first personal AI assistant
developed in Python.

## Mission

Build a personal AI assistant that operates locally,
protects personal information, and supports optional
cloud AI integration when explicitly required.

## Current Version

v0.3.0

## Features

- Local LLM inference through Ollama
- Qwen3 1.7B language model
- Interactive command-line interface
- Real-time streaming responses
- Short-term conversational memory
- Configurable thinking mode
- Environment-based configuration
- Inference performance monitoring
- Persistent CSV benchmark logging
- Modular application architecture
- Automated unit and integration testing

## Technology Stack

- Python 3.12+
- Ollama
- Qwen3
- llama.cpp
- Ollama Python SDK
- python-dotenv
- Pydantic
- unittest
- Git

## Installation

Install Ollama separately, then download the model:

    ollama pull qwen3:1.7b

From the Genesis project root:

    py -3.12 -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python -m pip install -e .
    copy .env.example .env

Ensure Ollama is running before launching Genesis.
Do not overwrite an existing .env configuration.

## Usage

    python main.py

## Available Commands

| Command | Description |
|---------|-------------|
| /help | Display available commands |
| /config | Display current configuration |
| /stats | Display latest inference metrics |
| /think on | Enable thinking mode |
| /think off | Disable thinking mode |
| /history | Display conversation history |
| /clear | Reset conversation |
| /exit | Exit Genesis |

## Architecture

    main.py
        app/cli.py
            src/genesis/config.py
            src/genesis/conversation.py
            src/genesis/inference.py
            src/genesis/metrics.py

## Testing

Run automated tests:

    python -m unittest discover -s tests -v

Install development dependencies:

    python -m pip install -e ".[dev]"

Generate coverage report:

    python -m coverage run --source=genesis,app -m unittest discover -s tests -v
    python -m coverage report -m
    python -m coverage html

## Privacy

Genesis uses a locally hosted language model by default.

Conversation history is currently retained in memory
during the active application session.

Benchmark logs record performance metadata rather than
user prompts or generated answers.

Local hosting reduces external data exposure but does
not eliminate all security or privacy risks.

## Known Limitations

- No proactive context budget enforcement
- No persistent conversation memory
- No document retrieval or RAG
- No tool execution or autonomous agents
- No graphical user interface
- Limited capabilities of the initial small language model

## Development Roadmap

- v0.4.0: Context management
- v0.5.0: Structured outputs
- v0.6.0: Embeddings and semantic search
- v0.7.0: Retrieval-Augmented Generation
- v0.8.0: Persistent personal memory
- v0.9.0: AI agents and tool calling
- v1.0.0: Integrated private AI assistant
