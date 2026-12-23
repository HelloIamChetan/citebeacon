# Who can send what

The reader assumes a local user. It has no team accounts or administrator roles. The server binds to 127.0.0.1. It checks the host, browser origin, session and anti-forgery values on POST requests. Keep it on loopback.

Hosted answers require an enabled library setting. The choice persists across restarts and applies to future additions. Mark a document local only to exclude it from hosted answers while keeping it searchable locally.

The reader checks the selected sources and settings revision before sending evidence and again before accepting a reply. Turning off sharing cannot recall evidence already sent. See `Indexes._scope` and `Indexes.ask` in `indexing.py`.
