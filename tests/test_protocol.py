import socket
import threading
import unittest

from scenario_compiler.llm_server import LLMServer
from scenario_compiler.protocol import LLMClient, wait_for_server


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ProtocolTest(unittest.TestCase):
    def test_round_trip_through_the_server(self):
        prompts = []

        def chat(prompt):
            prompts.append(prompt)
            return f"  {len(prompt)}  "

        port = free_port()
        server = LLMServer("Ego drives on a motorway.", chat, port=port)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.assertTrue(wait_for_server("127.0.0.1", port, timeout=10))

        # Longer than one chunk and with multi-byte characters split across chunks.
        question = "Wie viele Fahrzeuge? " + "ä" * 3000
        with LLMClient("127.0.0.1", port) as client:
            answer = client(question)
            second = client("short")

        self.assertEqual(answer, str(len(server.header + question)))
        self.assertEqual(second, str(len(server.header) + 5))
        self.assertTrue(prompts[0].startswith(server.header))
        self.assertIn("Ego drives on a motorway.", server.header)


if __name__ == "__main__":
    unittest.main()
