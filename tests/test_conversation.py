from genesis.config import settings
from genesis.conversation import Conversation

conversation = Conversation(settings.system_prompt)

conversation.add_user_message("What is AI?")
conversation.add_assistant_message("Artificial intelligence.")

print(conversation.messages)
print(conversation.message_count)