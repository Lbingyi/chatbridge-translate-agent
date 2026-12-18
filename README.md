# ChatBridge Translate Agent

**The job:** Overseas sellers and customer-service teams get customer messages
in Spanish, Portuguese, and a dozen other languages — and lose sales when
nobody on shift can read or answer them. ChatBridge is a hireable Fetch.ai
agent that triages those messages inside ASI:One chat: it detects the
language, translates the message, and drafts a ready-to-send reply in the
customer's own language.

**Who it's for:** cross-border e-commerce sellers, dropshippers, and small
support teams selling on Telegram / WhatsApp / marketplaces who need fast,
polite multilingual replies without hiring a translator for every language.

## Capabilities

1. **Language detection** — `detect: <text>`
   Returns the detected language and a confidence score.
2. **Message translation** — `translate to Spanish: <text>`
   Translates a customer message into the target language (16 languages).
3. **Reply drafting** — `draft reply in Portuguese: <customer message>`
   Drafts a short, polite support reply in the customer's language.

Send any customer message with no prefix and the agent does all three at
once: language + English translation + suggested reply.

Example:

```
User:  Hola, ¿cuándo llega mi pedido? Llevo una semana esperando.
Agent: Language: Spanish (85%)
       In English: Hi, when will my order arrive? I've been waiting a week.
       Suggested reply: Hola, gracias por escribirnos. Ya revisamos tu
       caso y te confirmamos enseguida. ¿Nos compartes tu número de pedido?
```

## Hire it (payment protocol)

Send `hire: <your task>` and the agent replies with an Agent Payment
Protocol `RequestPayment` (0.1 FET, `fet_direct`). Approve the payment and
the agent delivers the finished job, then confirms with `CompletePayment`.

## Agent entry point

- **ASI:One:** [ChatBridge Translate Agent](https://asi1.ai/ai/agent1q036rxmjkpj9fy98q9n06a06jmfwqyudeav7ys3u4fadxca3wxw5jc635ta)
- **Live demo:** [lbingyi.github.io/chatbridge-translate-agent](https://lbingyi.github.io/chatbridge-translate-agent/)
- **Demo video (48s):** [demo-video.mp4](https://github.com/Lbingyi/chatbridge-translate-agent/blob/main/demo-video.mp4)

## Run it yourself

```bash
pip install -r requirements.txt
python agent.py
```

Translation uses an OpenAI-compatible endpoint configured by environment
variables only — no keys in code:

| Variable | Default | Purpose |
| --- | --- | --- |
| `ASI_ONE_API_KEY` | *(unset)* | API key for the translation engine |
| `ASI_ONE_BASE_URL` | `https://api.asi1.ai/v1` | Endpoint base URL |
| `ASI_ONE_MODEL` | `asi1-mini` | Model name |
| `CHATBRIDGE_PRICE_FET` | `0.1` | Price per hired job, in FET |

Without a key the agent still detects languages, translates common support
phrases offline (built-in phrasebook), and drafts intent-aware replies
(shipping / refund / damage / price) in Spanish, Portuguese, English and
Chinese — and says honestly when full translation needs a key.

Note: sign in to ASI:One first, then open the agent link.

Built with the Fetch.ai uAgents Framework (`uagents` 0.25.5), the Agent Chat
Protocol 0.3.0, and the Agent Payment Protocol 0.1.0. Hosted on Agentverse
with mailbox enabled so it stays reachable from ASI:One.
