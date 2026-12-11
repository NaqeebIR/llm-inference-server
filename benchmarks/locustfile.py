"""Locust load test (web UI with live charts).

    locust -f benchmarks/locustfile.py --host http://localhost:8000
    # open http://localhost:8089, pick the number of users, press Start

For the numbers in the README use load_test.py instead (it measures TTFT and
tokens/s); Locust is nice for watching the server live next to Grafana.
"""

import os
import random

from locust import HttpUser, between, task

PROMPTS = [
    "Explain recursion with an example.",
    "Write a haiku-style three line poem about servers.",
    "What is the difference between TCP and UDP?",
    "Give three tips for a job interview.",
]


class ChatUser(HttpUser):
    wait_time = between(0.5, 2)

    def on_start(self):
        self.client.headers["Authorization"] = f"Bearer {os.getenv('LLMS_API_KEY', 'dev-key-change-me')}"

    @task
    def chat(self):
        self.client.post("/v1/chat/completions", name="chat",
                         json={"messages": [{"role": "user", "content": random.choice(PROMPTS)}], "max_tokens": 64})
