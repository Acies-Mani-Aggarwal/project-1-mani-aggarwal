# <Project name>

## Problem
Who has this problem and what the project does about it, in two or three sentences.

## Design
How it works: the main components and how data flows between them.

## Trade-offs
At least two decisions you made, the alternatives, and why you chose as you did.
These become your interview stories, so write down the numbers behind each one.

## Results
Eval scores, latency and cost per request. Before-and-after tables for every improvement.

## How to run
```bash
uv sync --extra dev          # add --extra p0 / p1 / p2 / p4 for the current project
cp .env.example .env         # then fill in your key and model
uv run pytest
uv run uvicorn app.main:app --reload --app-dir src
```

## Known limitations
What does not work yet, and what you would do next.
