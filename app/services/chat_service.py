"""Chat service for orchestrating conversations and context building."""

import json
import re
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

import config
from app.data.database import Conversation, Message, UserProfile, db
from app.models.base import BaseLLM
from app.prompts import format_rolling_summary_prompt, format_title_summary_prompt
from app.services.memory_service import MemoryService
from utils.logger import get_logger
from utils.time_helpers import utcnow_naive

logger = get_logger()


class ChatService:
    """
    Handles LLM generation, prompt assembly, and conversation management.

    Retrieval and gatekeeper logic has moved to ChatOrchestrator.
    """

    def __init__(
        self,
        llm: BaseLLM,
        memory: MemoryService,
        prompts: dict[str, Any],
    ):
        self.llm = llm
        self.memory = memory
        self.prompts = prompts

    def get_user_profile_context(self) -> str:
        """Build user profile prefix for AI context."""
        profile = UserProfile.query.first()
        if not profile or (not profile.name and not profile.details):
            return ''

        parts = ['[User Profile]']
        if profile.name:
            parts.append(f'Name: {profile.name}.')
        if profile.details:
            parts.append(f'About the user: {profile.details}')
        return ' '.join(parts) + '\n\n'

    def build_prompt(
        self,
        mode_prefix: str,
        user_profile: str,
        memories: str,
        rolling_summary: str,
        recent_history: str,
        current_turn: str,
        web_context: str = "",
    ) -> str:
        """
        Assemble the LLM prompt from pre-built parts.

        Called by ChatOrchestrator after retrieval is complete.
        Pure string assembly — no DB queries, no retrieval.
        """
        parts = []

        if mode_prefix:
            parts.append(mode_prefix)

        if user_profile:
            parts.append(f"[User Profile]: {user_profile}")

        if web_context:
            parts.append(web_context)
            parts.append(
                "[Instruction]: You have access to the above web search results. "
                "Use them to inform your response. Cite sources inline "
                "(e.g., 'According to BBC News, ...') and list all sources "
                "with their URLs at the end of your response."
            )

        if memories:
            parts.append(f"[Relevant Memory]:\n{memories}")

        if rolling_summary:
            parts.append(f"[Conversation Summary]: {rolling_summary}")

        if recent_history:
            parts.append(recent_history)

        parts.append(current_turn)

        return "\n".join(parts)

    def auto_summarize(self, conversation_id: int) -> bool:
        """
        Auto-update rolling summary when enough new messages exist.

        Args:
            conversation_id: Conversation to summarize

        Returns:
            True if summarization occurred
        """
        convo = Conversation.query.get(conversation_id)
        if not convo:
            return False

        total_messages = Message.query.filter_by(conversation_id=conversation_id).count()
        messages_in_summary = convo.messages_summarized or 0
        unsummarized_count = total_messages - messages_in_summary

        if unsummarized_count < config.UNSUMMARIZED_THRESHOLD:
            return False

        # Get messages to summarize (excluding last 8 for raw context)
        all_msgs = Message.query.filter_by(conversation_id=conversation_id)\
            .order_by(Message.timestamp.asc()).all()

        messages_to_summarize = all_msgs[messages_in_summary:total_messages - config.MAX_RECENT_MESSAGES]

        if len(messages_to_summarize) < config.MIN_MESSAGES_TO_SUMMARIZE:
            return False

        new_messages_text = "\n".join([
            f"{'User' if m.role == 'user' else 'Assistant'}: {m.content}"
            for m in messages_to_summarize
        ])

        existing_summary = convo.rolling_summary or "No previous summary."

        prompt = format_rolling_summary_prompt(
            self.prompts,
            existing_summary,
            new_messages_text
        )

        try:
            new_summary = self.llm.generate(prompt, stream=False)

            if new_summary:
                convo.rolling_summary = new_summary.strip()
                convo.messages_summarized = total_messages - config.MAX_RECENT_MESSAGES
                convo.last_summary_at = utcnow_naive()
                db.session.commit()

                # Trigger semantic fact extraction from summarized messages
                try:
                    message_ids = [m.id for m in messages_to_summarize]
                    facts_stored = self.memory.process_semantic_memory(
                        conversation_id,
                        new_messages_text,
                        message_ids
                    )
                    if facts_stored > 0:
                        logger.info("Stored %d semantic facts from conversation %d", facts_stored, conversation_id)
                except Exception as e:  # sub-step: the summary is already committed
                    logger.warning("Semantic memory extraction error: %s", e, exc_info=True)

                return True
        except Exception as e:  # boundary: runs inside POST /message after the save
            logger.error("Auto-summarization error: %s", e, exc_info=True)  # noqa: G201 - keep message text
            # A failed commit leaves the session unusable; the caller still reads from it
            db.session.rollback()

        return False

    def save_chat_with_metadata(
        self,
        messages: list[dict[str, str]]
    ) -> dict[str, Any]:
        """
        Save conversation with AI-generated title and summary.

        Args:
            messages: List of message dictionaries with 'role' and 'content'

        Returns:
            Dictionary with id, title, summary on success
            Dictionary with error on failure
        """
        if not messages:
            return {'error': 'No messages to save'}

        # Build prompt for title/summary generation
        history = "\n".join([f"{m['role']}: {m['content']}" for m in messages])
        prompt = format_title_summary_prompt(self.prompts, history)

        try:
            response_text = self.llm.generate_json(prompt)

            # Try to parse JSON from response
            title = 'Untitled Chat'
            summary = ''

            if response_text:
                try:
                    json_match = re.search(r'\{[^}]+\}', response_text, re.DOTALL)
                    if json_match:
                        parsed = json.loads(json_match.group())
                        title = parsed.get('title', 'Untitled Chat')[:100]
                        summary = parsed.get('summary', '')
                except json.JSONDecodeError:
                    pass

            # Create conversation record
            convo = Conversation(title=title, summary=summary)
            db.session.add(convo)
            db.session.flush()  # Get the ID

            # Save all messages
            for msg in messages:
                m = Message(
                    conversation_id=convo.id,
                    role=msg['role'],
                    content=msg['content']
                )
                db.session.add(m)

            db.session.commit()

            return {
                'id': convo.id,
                'title': title,
                'summary': summary
            }

        # TypeError: a null/non-string LLM title currently fails the whole save instead of
        # falling back to 'Untitled Chat'. Known bug, tracked separately; not intended.
        except (SQLAlchemyError, TypeError) as e:
            logger.error("Error saving chat: %s", e)
            return {'error': str(e)}
