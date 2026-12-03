
# Changelog

All significant changes to Project Genesis
are documented in this file.

## [0.3.0]

### Added

- Modular Python package architecture
- Editable package installation
- pyproject.toml configuration
- Environment-based application settings
- Configuration validation
- Conversation management class
- Reusable inference engine
- Streaming callback interface
- Structured inference result objects
- Performance metrics calculation
- Persistent CSV benchmark logging
- Benchmark analysis utility
- Interactive slash commands
- Runtime thinking-mode switching
- Automated unit tests
- Mock inference tests
- Code coverage reporting

### Changed

- Refactored main.py into an application entry point
- Separated CLI from core AI application logic
- Centralized model configuration
- Improved exception handling and fault isolation

### Known Limitations

- Context window overflow is not proactively managed
- Conversation history is not persistent
- Thinking text is not displayed
- CSV logging assumes a single application process

## [0.2.0]

### Added

- Streaming inference
- Time to first visible content measurement
- End-to-end latency measurement
- Generation interruption handling
- Improved performance statistics

## [0.1.0]

### Added

- Initial local AI conversational assistant
- Ollama Python SDK integration
- Qwen3 1.7B model
- System prompt
- In-memory conversation history
- Basic performance monitoring
- Clear and exit commands
