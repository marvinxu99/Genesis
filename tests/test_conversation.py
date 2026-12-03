
import unittest

from genesis.conversation import Conversation


class TestConversation(unittest.TestCase):

    def setUp(self):

        self.conversation = Conversation(
            "You are Genesis."
        )

    def test_initial_state(self):

        self.assertEqual(
            self.conversation.message_count,
            1
        )

    def test_add_messages(self):

        self.conversation.add_user_message("Hello")

        self.conversation.add_assistant_message("Hi")

        self.assertEqual(
            self.conversation.message_count,
            3
        )

    def test_clear(self):

        self.conversation.add_user_message("Hello")

        self.conversation.add_assistant_message("Hi")

        self.conversation.clear()

        self.assertEqual(
            self.conversation.message_count,
            1
        )

        self.assertEqual(
            self.conversation.messages[0]["role"],
            "system"
        )

    def test_rollback(self):

        self.conversation.add_user_message("Hello")

        self.conversation.rollback_user_message()

        self.assertEqual(
            self.conversation.message_count,
            1
        )

    def test_message_isolation(self):

        messages = self.conversation.messages

        messages[0]["content"] = "Modified"

        self.assertEqual(
            self.conversation.messages[0]["content"],
            "You are Genesis."
        )


if __name__ == "__main__":
    unittest.main()
