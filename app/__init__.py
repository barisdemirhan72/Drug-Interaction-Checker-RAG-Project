import os

# ChromaDB sends anonymous usage pings by default; keep this project private by default.
# Set here (not lazily) so every Chroma client in the process uses identical settings.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
