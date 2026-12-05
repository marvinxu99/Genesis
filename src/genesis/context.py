# ContextManager:
# This component determines what information should be sent to the AI model on each inference request.
"""
Instead of simply increasing context capacity indefinitely, we will eventually use a combination of 
recent conversation history, summarized history, relevant retrieved information, persistent user 
preferences and reserved generation capacity.

This is part of a broader AI engineering discipline known as context engineering.
"""
