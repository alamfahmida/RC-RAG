# Security

Do not report credentials through a public issue. Revoke an exposed credential
at its provider immediately, remove it from the working tree and Git history,
and rotate any dependent credentials.

This project reads the optional summarization credential only from
`OPENAI_API_KEY`. Model access credentials should be managed by the Hugging Face
CLI or `HF_TOKEN`. Neither value should be committed.
