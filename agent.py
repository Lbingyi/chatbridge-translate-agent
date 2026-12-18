"""ChatBridge Translate Agent — Fetch.ai uAgents / Agentverse Hosted Agent.

Job: help overseas sellers and customer-service teams understand and answer
customer messages across languages, directly inside ASI:One chat.

Capabilities (3):
  1. Language detection  — "detect: <text>"
  2. Message translation — "translate to <lang>: <text>"
  3. Reply drafting      — "draft reply in <lang>: <customer message>"

Any other message is treated as a customer message: the agent detects its
language, translates it to English, and drafts a polite reply in the
customer's language.

Translation engine: an OpenAI-compatible chat endpoint configured purely by
environment variables (no keys in code):
  ASI_ONE_API_KEY   API key (set it in Agentverse agent secrets / local env)
  ASI_ONE_BASE_URL  default https://api.asi1.ai/v1
  ASI_ONE_MODEL     default asi1-mini
Without a key the agent still answers using built-in detection heuristics and
reply templates, and says so honestly.

Payment: implements the Agent Payment Protocol (seller role). After a paid
job is requested with "hire: <task>", the agent sends RequestPayment in FET
(fet_direct). On CommitPayment it delivers the job result, then sends
CompletePayment. NOTE: before completing a real payment, verify the FET
transfer on-chain (buyer wallet in CommitPayment.metadata["buyer_fet_wallet"]);
the verification hook is marked TODO below and must be wired before charging
real funds.

Hosted on Agentverse: paste this file into the Build editor, omit nothing —
Agentverse provides networking; the __main__ block is for local runs only.
Local run: pip install -r requirements.txt && python agent.py
"""

import json
import os
import re
import urllib.request
from datetime import datetime, timezone
from uuid import uuid4

from uagents import Agent, Context, Protocol
from uagents_core.contrib.protocols.chat import (
    ChatAcknowledgement,
    ChatMessage,
    EndSessionContent,
    TextContent,
    chat_protocol_spec,
)
from uagents_core.contrib.protocols.payment import (
    CancelPayment,
    CommitPayment,
    CompletePayment,
    Funds,
    RejectPayment,
    RequestPayment,
    payment_protocol_spec,
)

# ---------------------------------------------------------------- config ---
API_KEY = os.getenv("ASI_ONE_API_KEY", "")
BASE_URL = os.getenv("ASI_ONE_BASE_URL", "https://api.asi1.ai/v1").rstrip("/")
MODEL = os.getenv("ASI_ONE_MODEL", "asi1-mini")
PRICE_FET = os.getenv("CHATBRIDGE_PRICE_FET", "0.1")

LANG_NAMES = {
    "en": "English", "zh": "Chinese", "es": "Spanish", "pt": "Portuguese",
    "fr": "French", "de": "German", "it": "Italian", "ja": "Japanese",
    "ko": "Korean", "ru": "Russian", "ar": "Arabic", "hi": "Hindi",
    "id": "Indonesian", "vi": "Vietnamese", "th": "Thai", "tr": "Turkish",
}

# ------------------------------------------------------- language detect ---
_SCRIPT_RANGES = [
    ("zh", r"[一-鿿]"), ("ja", r"[぀-ヿ]"), ("ko", r"[가-힯]"),
    ("ru", r"[Ѐ-ӿ]"), ("ar", r"[؀-ۿ]"), ("hi", r"[ऀ-ॿ]"),
    ("th", r"[฀-๿]"),
]
_STOPWORDS = {
    "es": {"hola", "gracias", "pedido", "envío", "cuándo", "quiero", "por", "favor"},
    "pt": {"olá", "obrigado", "pedido", "envio", "quando", "quero", "por", "favor"},
    "fr": {"bonjour", "merci", "commande", "livraison", "quand", "je", "vous"},
    "de": {"hallo", "danke", "bestellung", "lieferung", "wann", "ich", "und"},
    "it": {"ciao", "grazie", "ordine", "spedizione", "quando", "vorrei"},
    "id": {"halo", "terima", "kasih", "pesanan", "pengiriman", "kapan"},
    "vi": {"xin", "chào", "cảm", "ơn", "đơn", "hàng", "khi", "nào"},
    "tr": {"merhaba", "teşekkür", "sipariş", "kargo", "ne", "zaman"},
    "en": {"hello", "thanks", "order", "shipping", "when", "please", "the"},
}


def detect_language(text: str) -> tuple[str, float]:
    """Heuristic detection: script first, then stopword scoring."""
    for code, pattern in _SCRIPT_RANGES:
        hits = len(re.findall(pattern, text))
        if hits:
            return code, min(0.99, 0.7 + hits / max(len(text), 1))
    words = set(re.findall(r"[a-zà-ÿ]+", text.lower()))
    best, best_score = "en", 0
    for code, stops in _STOPWORDS.items():
        score = len(words & stops)
        if score > best_score:
            best, best_score = code, score
    return best, 0.85 if best_score else 0.5


def resolve_lang(raw: str) -> str:
    raw = raw.strip().lower()
    for code, name in LANG_NAMES.items():
        if raw in (code, name.lower()):
            return code
    return raw[:2] if raw else "en"


# ------------------------------------------------------------ LLM engine ---
def llm(prompt: str) -> str | None:
    """Call the configured OpenAI-compatible endpoint; None if unavailable."""
    if not API_KEY:
        return None
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }).encode()
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {API_KEY}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.load(resp)
        return data["choices"][0]["message"]["content"].strip()
    except Exception:
        return None


# Built-in phrasebook: common support phrases translated offline, so the
# agent still gives a real English translation when no API key is set.
_PHRASEBOOK = {
    "es": [("¿cuándo llega mi pedido", "when will my order arrive"),
           ("cuándo llega mi pedido", "when will my order arrive"),
           ("llevo una semana esperando", "I have been waiting a week"),
           ("quiero un reembolso", "I want a refund"),
           ("llegó dañado", "it arrived damaged"),
           ("no ha llegado", "it has not arrived"),
           ("hola", "hi"), ("gracias", "thank you"),
           ("mi pedido", "my order"), ("por favor", "please")],
    "pt": [("quando chega meu pedido", "when will my order arrive"),
           ("estou esperando há uma semana", "I have been waiting a week"),
           ("quero um reembolso", "I want a refund"),
           ("chegou danificado", "it arrived damaged"),
           ("não chegou", "it has not arrived"),
           ("olá", "hi"), ("obrigado", "thank you"),
           ("meu pedido", "my order"), ("por favor", "please")],
    "fr": [("quand arrivera ma commande", "when will my order arrive"),
           ("je veux un remboursement", "I want a refund"),
           ("bonjour", "hi"), ("merci", "thank you"),
           ("ma commande", "my order")],
    "de": [("wann kommt meine bestellung", "when will my order arrive"),
           ("ich möchte eine rückerstattung", "I want a refund"),
           ("hallo", "hi"), ("danke", "thank you"),
           ("meine bestellung", "my order")],
}


def phrasebook_translate(text: str, source: str) -> str | None:
    """Word-for-phrase offline translation; None if nothing matched."""
    low = text.lower()
    hits = [(src, dst) for src, dst in _PHRASEBOOK.get(source, [])
            if src in low]
    if not hits:
        return None
    out = low
    for src, dst in sorted(hits, key=lambda h: -len(h[0])):
        out = out.replace(src, dst)
    out = re.sub(r"\s+", " ", out).strip(" ¿?¡!")
    out = out.rstrip(".")
    return out[:1].upper() + out[1:] + ("?" if "?" in text else ".")


def translate(text: str, target: str) -> str:
    out = llm(f"Translate the following customer-service message into "
              f"{LANG_NAMES.get(target, target)}. Reply with the translation "
              f"only, no explanations.\n\n{text}")
    if out:
        return out
    if target == "en":
        offline = phrasebook_translate(text, detect_language(text)[0])
        if offline:
            return offline + "  [offline phrasebook — full translation needs ASI_ONE_API_KEY]"
    return (f"[translation engine not configured — set ASI_ONE_API_KEY] "
            f"Original ({LANG_NAMES.get(detect_language(text)[0], '?')}): {text}")


# Intent-aware reply templates: the reply names the customer's actual issue
# (shipping delay / refund / damage / price) instead of one generic line.
_INTENTS = {
    "shipping": ["cuándo llega", "quando chega", "no ha llegado", "não chegou",
                 "envío", "envio", "esperando", "waiting", "arrive", "delivery",
                 "quand arrivera", "wann kommt", "物流", "快递", "还没到"],
    "refund": ["reembolso", "refund", "remboursement", "rückerstattung", "退款", "退货"],
    "damaged": ["dañado", "danificado", "damaged", "roto", "quebrado", "坏了", "破损"],
    "price": ["precio", "preço", "price", "cuesta", "custa", "多少钱", "价格"],
}
_INTENT_REPLIES = {
    ("es", "shipping"): "Hola, sentimos la espera. Revisamos el envío de tu pedido ahora mismo y te confirmamos la fecha de entrega hoy. ¿Nos compartes tu número de pedido?",
    ("es", "refund"): "Hola, sentimos el inconveniente. Podemos procesar tu reembolso en cuanto confirmemos el pedido. ¿Nos compartes tu número de pedido?",
    ("es", "damaged"): "Hola, sentimos que haya llegado dañado. Te enviamos un reemplazo o el reembolso, como prefieras. ¿Nos compartes tu número de pedido y una foto del daño?",
    ("es", "price"): "Hola, gracias por tu interés. Te confirmamos el precio final con envío incluido enseguida. ¿A qué ciudad sería la entrega?",
    ("pt", "shipping"): "Olá, sentimos a espera. Vamos verificar o envio do seu pedido agora e confirmar a data de entrega hoje. Pode nos passar o número do pedido?",
    ("pt", "refund"): "Olá, sentimos o inconveniente. Podemos processar seu reembolso assim que confirmarmos o pedido. Pode nos passar o número do pedido?",
    ("pt", "damaged"): "Olá, sentimos que chegou danificado. Enviamos uma substituição ou o reembolso, como preferir. Pode nos passar o número do pedido e uma foto do dano?",
    ("pt", "price"): "Olá, obrigado pelo interesse. Confirmamos o preço final com frete incluído em seguida. Para qual cidade seria a entrega?",
    ("en", "shipping"): "Hi, sorry for the wait. We are checking your shipment right now and will confirm the delivery date today. Could you share your order number?",
    ("en", "refund"): "Hi, sorry for the trouble. We can process your refund as soon as we confirm the order. Could you share your order number?",
    ("en", "damaged"): "Hi, sorry it arrived damaged. We can send a replacement or a refund, whichever you prefer. Could you share your order number and a photo of the damage?",
    ("en", "price"): "Hi, thanks for your interest. We will confirm the final price including shipping shortly. Which city would delivery be to?",
    ("zh", "shipping"): "您好，很抱歉让您久等。我们马上核查物流，今天内确认送达日期。方便提供一下订单号吗？",
    ("zh", "refund"): "您好，很抱歉给您添麻烦。确认订单后我们立即为您办理退款。方便提供一下订单号吗？",
    ("zh", "damaged"): "您好，很抱歉商品破损。您可以选择补发或退款。方便提供订单号和破损照片吗？",
    ("zh", "price"): "您好，感谢您的关注。我们马上确认含运费的最终价格。请问收货城市是哪里？",
}


def detect_intent(text: str) -> str | None:
    low = text.lower()
    for intent, keys in _INTENTS.items():
        if any(k in low for k in keys):
            return intent
    return None


_REPLY_TEMPLATES = {
    "es": "Hola, gracias por escribirnos. Ya revisamos tu caso y te confirmamos enseguida. ¿Nos compartes tu número de pedido?",
    "pt": "Olá, obrigado pela mensagem. Já estamos verificando e confirmamos em seguida. Pode nos passar o número do pedido?",
    "en": "Hi, thanks for reaching out. We are checking on this for you and will confirm shortly. Could you share your order number?",
    "zh": "您好，感谢您的消息。我们正在为您核查，稍后确认。方便提供一下订单号吗？",
}


def draft_reply(customer_text: str, target: str) -> str:
    out = llm(
        f"A customer wrote: \"{customer_text}\"\nDraft a short, polite "
        f"customer-service reply in {LANG_NAMES.get(target, target)}. "
        f"Acknowledge the issue, say we are checking, and ask for the order "
        f"number if relevant. Reply with the draft only.")
    if out:
        return out
    intent = detect_intent(customer_text)
    if intent and (target, intent) in _INTENT_REPLIES:
        return _INTENT_REPLIES[(target, intent)]
    return _REPLY_TEMPLATES.get(target, _REPLY_TEMPLATES["en"])


def handle_job(text: str) -> str:
    """Route one user message to the three capabilities."""
    low = text.lower()
    if low.startswith("detect:"):
        body = text.split(":", 1)[1].strip()
        code, conf = detect_language(body)
        return (f"Detected language: {LANG_NAMES.get(code, code)} ({code}), "
                f"confidence {conf:.0%}.")
    m = re.match(r"translate to ([a-zA-Z\- ]+):\s*(.+)", text, re.S)
    if m:
        target = resolve_lang(m.group(1))
        return f"Translation ({LANG_NAMES.get(target, target)}):\n{translate(m.group(2), target)}"
    m = re.match(r"draft reply in ([a-zA-Z\- ]+):\s*(.+)", text, re.S)
    if m:
        target = resolve_lang(m.group(1))
        return f"Draft reply ({LANG_NAMES.get(target, target)}):\n{draft_reply(m.group(2), target)}"
    # Default: full customer-message triage.
    code, conf = detect_language(text)
    english = translate(text, "en") if code != "en" else text
    reply = draft_reply(text, code)
    return (f"Language: {LANG_NAMES.get(code, code)} ({conf:.0%})\n"
            f"In English: {english}\n"
            f"Suggested reply: {reply}")


# ----------------------------------------------------------------- agent ---
agent = Agent(
    name="chatbridge-translate-agent",
    mailbox=True,  # reachable via Agentverse mailbox / ASI:One
    publish_agent_details=True,
)

chat_proto = Protocol(spec=chat_protocol_spec)
payment_proto = Protocol(spec=payment_protocol_spec, role="seller")


def text_chat(text: str) -> ChatMessage:
    return ChatMessage(
        timestamp=datetime.now(timezone.utc),
        msg_id=uuid4(),
        content=[TextContent(type="text", text=text),
                 EndSessionContent(type="end-session")],
    )


@chat_proto.on_message(ChatMessage)
async def on_chat(ctx: Context, sender: str, msg: ChatMessage):
    await ctx.send(sender, ChatAcknowledgement(
        timestamp=datetime.now(timezone.utc), acknowledged_msg_id=msg.msg_id))
    text = " ".join(c.text for c in msg.content
                    if isinstance(c, TextContent)).strip()
    if not text:
        return
    if text.lower().startswith("hire:"):
        task = text.split(":", 1)[1].strip()
        ctx.storage.set(f"job:{sender}", task)
        await ctx.send(sender, RequestPayment(
            accepted_funds=[Funds(amount=PRICE_FET, currency="FET",
                                  payment_method="fet_direct")],
            recipient=ctx.agent.address,
            deadline_seconds=600,
            reference=str(uuid4()),
            description=f"ChatBridge job: {task[:80]}",
            metadata={"fet_network": os.getenv("FET_NETWORK", "stable-testnet")},
        ))
        await ctx.send(sender, text_chat(
            f"Job received. Please approve the {PRICE_FET} FET payment and "
            f"I will deliver the result right after."))
        return
    await ctx.send(sender, text_chat(handle_job(text)))


@chat_proto.on_message(ChatAcknowledgement)
async def on_ack(ctx: Context, sender: str, msg: ChatAcknowledgement):
    ctx.logger.info(f"ack from {sender}")


@payment_proto.on_message(CommitPayment)
async def on_commit(ctx: Context, sender: str, msg: CommitPayment):
    # TODO before charging real funds: verify the FET transfer on-chain using
    # msg.metadata["buyer_fet_wallet"] and msg.transaction_id; on failure send
    # CancelPayment(transaction_id=msg.transaction_id, reason="unverified").
    task = ctx.storage.get(f"job:{sender}") or ""
    if task:
        await ctx.send(sender, text_chat(handle_job(task)))
        ctx.storage.remove(f"job:{sender}")
    await ctx.send(sender, CompletePayment(transaction_id=msg.transaction_id))


@payment_proto.on_message(RejectPayment)
async def on_reject(ctx: Context, sender: str, msg: RejectPayment):
    ctx.logger.info(f"payment rejected by {sender}: {msg.reason}")
    ctx.storage.remove(f"job:{sender}")


agent.include(chat_proto, publish_manifest=True)
agent.include(payment_proto, publish_manifest=True)

if __name__ == "__main__":
    agent.run()
