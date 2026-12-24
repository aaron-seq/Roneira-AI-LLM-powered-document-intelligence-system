"""Builds the messages sent to the chat model."""

from typing import Dict, List, Optional


class PromptService:
    """Puts the system prompt, the found passages and the conversation together."""

    SYSTEM_PROMPT = """You are a helpful AI assistant with access to document knowledge.
Answer questions accurately based on the provided context. If information is not
available in the context, acknowledge this honestly."""

    def build_chat_messages(
        self,
        user_message: str,
        context: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:
        """Return the messages in the format of chat models.

        ``[{"role": "system", "content": "..."}, ...]``
        """
        system = self.SYSTEM_PROMPT
        if context:
            system += f"\n\nRelevant Context:\n{context}"
        return [
            {"role": "system", "content": system},
            *(history or []),
            {"role": "user", "content": user_message},
        ]
