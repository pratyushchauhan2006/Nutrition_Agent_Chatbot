# AI Multi-Agent Nutrition Helper (NutriPulse AI)

Multi-agent Chainlit chatbot built with the OpenAI Agents SDK, ChromaDB RAG
(`nutrition_db`), optional Exa AI Web Search MCP, SQLite short-term session
memory, input guardrails, and credential authentication.

## How it fits together

```
user message
   └─ food_topic_guardrail  (LLM classifier, blocks off-topic / injection)
      └─ breakfast_advisor_guarded
         ├─ tool: breakfast-planner      (healthy_breakfast_planner_agent.as_tool)
         ├─ tool: calorie-calculator     (calorie_agent_with_search.as_tool)
         │        ├─ calorie_lookup_tool → ChromaDB "nutrition_db" (RAG)
         │        └─ Exa MCP (optional live web search)
         └─ handoff: breakfast_price_checker_agent (INR prices)
```

| File | Purpose |
| --- | --- |
| `multi_agent_chatbot/agentic_chatbot.py` | Chainlit UI: auth, starters, streaming, tool steps |
| `multi_agent_chatbot/nutrition_agent.py` | Agents, RAG tool, MCP server, guardrail |
| `chroma/` | Pre-built persistent ChromaDB used by the RAG tool |

## Quick local run

1. Create a virtual environment (Python 3.13):

   ```bash
   py -3.13 -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # macOS / Linux
   ```

2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   > The `traceloop-sdk` / `opentelemetry` pins in `requirements.txt` are not
   > optional: without them pip picks a combination that fails at startup with
   > `cannot import name 'LogExporter' from 'opentelemetry.sdk._logs.export'`.

3. Create `.env` from the template and fill it in:

   ```bash
   cp .env.template .env
   ```

   | Variable | Required | Notes |
   | --- | --- | --- |
   | `OPENAI_API_KEY` | yes | Used by the guardrail and every agent |
   | `OPENAI_DEFAULT_MODEL` | no | Read by the Agents SDK; defaults to `gpt-5-nano` here |
   | `CHAINLIT_AUTH_SECRET` | yes | Generate with `chainlit create-secret` |
   | `CHAINLIT_USERNAME` / `CHAINLIT_PASSWORD` | yes | Login form credentials |
   | `EXA_API_KEY` | no | Without it the bot answers from local RAG only |

4. Start the chatbot:

   ```bash
   cd multi_agent_chatbot
   chainlit run agentic_chatbot.py --port 10000 --host 0.0.0.0
   ```

5. Open `http://localhost:10000` and log in with `CHAINLIT_USERNAME` /
   `CHAINLIT_PASSWORD` (template default: `admin` / `admin`).

### Notes

- The first RAG query downloads ChromaDB's default embedding model
  (`all-MiniLM-L6-v2`, ~80 MB) once, so it needs internet access.
- Chat memory is in-process (`SQLiteSession` on `:memory:`); it resets when the
  server restarts.
- If `EXA_API_KEY` is empty, the Exa MCP server is not attached and the agents
  fall back to the local database instead of failing.

## Render deployment settings

- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `cd multi_agent_chatbot && chainlit run agentic_chatbot.py --port 10000 --host 0.0.0.0`
- **Environment Variables:** `OPENAI_API_KEY`, `OPENAI_DEFAULT_MODEL=gpt-5-nano`,
  `CHAINLIT_AUTH_SECRET`, `CHAINLIT_USERNAME`, `CHAINLIT_PASSWORD`,
  `PYTHON_VERSION=3.13.5`, and optionally `EXA_API_KEY`
