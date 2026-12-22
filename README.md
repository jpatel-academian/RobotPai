---
title: Template Final Assignment
emoji: 🕵🏻‍♂️
colorFrom: indigo
colorTo: indigo
sdk: gradio
sdk_version: 5.25.2
app_file: app.py
pinned: false
hf_oauth: true
# optional, default duration is 8 hours/480 minutes. Max duration is 30 days/43200 minutes.
hf_oauth_expiration_minutes: 480
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

## RobotPai evaluation agent

`app.py` is the Hugging Face Spaces entry point. Agent tools and graph setup live
in `robotpai/agent.py`, while benchmark API requests and submissions are handled
by `robotpai/evaluation.py`. The root `agent.py` remains as a compatibility
module for existing imports. The graph retains the original behavior: it uses
Supabase vector search to retrieve a matching answer.

Configure these Space secrets:

- `SUPABASE_URL`
- `SUPABASE_SERVICE_KEY`

Hugging Face Spaces provides `SPACE_ID` automatically; it is used to include the
public Space code link in submissions. Keep credentials out of source control.

The public code repository excludes `metadata.jsonl`, `supabase_docs.csv`, and
`test.ipynb`; keep those benchmark assets local.