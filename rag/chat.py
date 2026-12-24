"""A conversation about the documents: rewrite -> retrieve -> generate."""

from dataclasses import dataclass

from . import config
from .gemini import generate

REWRITE_PROMPT = """You rewrite follow-up questions so they can be understood without the conversation.

Conversation so far:
{history}

Follow-up question: {question}

Rewrite the follow-up question as one standalone question. Replace words like "they", "it", "that" and "this" with what they refer to in the conversation. If the question is already standalone, return it unchanged. Do not answer it. Return only the question, with no quotes, labels or explanation."""

ANSWER_INSTRUCTIONS = f"""You answer questions about the user's documents, using only the numbered context passages sent with each question.

Follow these rules:
1. If the context answers the question directly, answer it.
2. If the context does not state the answer but contains clues, answer from those clues, and make clear which parts the documents state and which parts are your inference.
3. If the context has nothing relevant to the question, reply exactly: "{config.FALLBACK_ANSWER}"

Never add facts that are not in the context, even if you know them from elsewhere.
Cite the passages you used by number in square brackets, like [1] or [2][3].
Keep answers concise and write in plain text without Markdown formatting."""


@dataclass
class Answer:
    text: str
    standalone_question: str
    results: list      # (chunk, score) pairs that were sent as context


class ChatSession:
    def __init__(self, client, index, top_k=config.TOP_K, history_turns=config.HISTORY_TURNS):
        self.client = client
        self.index = index
        self.top_k = top_k
        self.history_turns = history_turns
        # Only the user's questions and the model's answers are stored, never
        # the retrieved chunks, so each request stays small.
        self.history = []

    def reset(self):
        self.history = []

    def history_to_text(self):
        lines = []
        for message in self._recent_history():
            role = message["role"].capitalize()
            lines.append(f"{role}: {message['parts'][0]['text']}")
        return "\n".join(lines)

    def rewrite_question(self, question):
        """Turn a follow-up like "What were they doing?" into a standalone
        question, so retrieval knows what "they" means."""
        if not self.history:
            return question   # nothing to refer back to, so skip the API call

        prompt = REWRITE_PROMPT.format(history=self.history_to_text(), question=question)
        rewritten = generate(self.client, prompt)
        rewritten = rewritten.strip().splitlines()[0].strip().strip('"') if rewritten.strip() else ""
        return rewritten or question

    def ask(self, question):
        question = question.strip()
        if not question:
            raise ValueError("The question is empty")

        standalone = self.rewrite_question(question)
        results = self.index.search(self.client, standalone, self.top_k)

        context = "\n\n".join(
            f"[{number}] ({chunk.label})\n{chunk.text}"
            for number, (chunk, _score) in enumerate(results, start=1)
        )
        prompt = f"Context:\n{context}\n\nQuestion: {standalone}"

        # Recent history lets the model handle requests about the conversation
        # itself, such as "say that in one sentence".
        contents = self._recent_history() + [_message("user", prompt)]
        answer = generate(self.client, contents, system_instruction=ANSWER_INSTRUCTIONS)
        if not answer:
            answer = config.FALLBACK_ANSWER

        self.history.append(_message("user", question))
        self.history.append(_message("model", answer))
        return Answer(text=answer, standalone_question=standalone, results=results)

    def _recent_history(self):
        return self.history[-2 * self.history_turns:] if self.history_turns > 0 else []


def _message(role, text):
    return {"role": role, "parts": [{"text": text}]}
