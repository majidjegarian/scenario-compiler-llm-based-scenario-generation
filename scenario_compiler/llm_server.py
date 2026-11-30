"""LLM server: the semantic backend of the Scenario Interpretation Layer.

A small TCP service in front of a local Ollama model. It loads one concrete
scenario at startup and answers schema-level questions from the orchestrator
(a value, a choice, a number of instances). Every request is stateless: the
fixed header with the full scenario text is prepended to the question.
"""

import logging
import socket

from .protocol import DEFAULT_HOST, DEFAULT_PORT, EXIT, append_log, receive_message, send_message

log = logging.getLogger(__name__)

SYSTEM_HEADER = """
# SYSTEM INSTRUCTIONS

You are provided with a *concrete driving scenario description*.
The goal is to extract structured information needed to generate a valid OpenSCENARIO XML file.

## Guidelines:
- Use **only information** explicitly present in the scenario text.
- **Do not** provide explanations or additional comments.
- If a number, value, or name is requested, respond **with only that value**.
- Use a **single line** per response.
- If information is missing, return the string: `UNKNOWN`.

## Scenario Text:
{scenario}
"""


def ollama_chat(model, temperature=None):
    """Return prompt -> answer using one user message to a local Ollama model."""
    import ollama

    options = {"temperature": temperature} if temperature is not None else None

    def chat(prompt):
        response = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}], options=options)
        return response.message.content

    return chat


class LLMServer:
    def __init__(self, scenario_text, chat, log_file=None, host=DEFAULT_HOST, port=DEFAULT_PORT):
        self.header = SYSTEM_HEADER.format(scenario=scenario_text)
        self.chat = chat
        self.log_file = log_file
        self.host = host
        self.port = port

    def answer(self, question):
        answer = self.chat(self.header + question).strip()
        append_log(self.log_file, f"\n\n->Assistant: {answer}\n\n")
        return answer

    def serve_forever(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((self.host, self.port))
            server.listen()
            log.info("LLM server listening on %s:%d", self.host, self.port)
            while True:
                conn, addr = server.accept()
                log.debug("client connected: %s", addr)
                with conn:
                    self._handle(conn)

    def _handle(self, conn):
        # Requests are processed one at a time, in order.
        while True:
            message = receive_message(conn)
            if message is None:
                return
            if message.strip() == EXIT:
                send_message(conn, "exit_received")
                return
            send_message(conn, self.answer(message))
