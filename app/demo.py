import time

import gradio as gr

from . import telemetry
from .agent import oracc_assist
from .tools import load_cfg

# Expose Prometheus metrics on startup (no-op if telemetry disabled / lib missing).
telemetry.start_metrics_server(load_cfg())

APP_TITLE = "ORACC-Assist"
APP_TAGLINE = "Translate • Morphology • Catalog Search (RAG)"

# --- streaming helper (typing effect) ---
def stream_reply(full_text, history):
    """
    history already contains: [[user_msg, "" ]] (empty bot bubble).
    We stream by lines, preserving \n so Markdown (###, >, **bold**) parses correctly.
    """
    acc = ""
    for line in full_text.splitlines(keepends=True):
        acc += line
        history[-1][1] = acc
        time.sleep(0.01)
        yield history

# ALWAYS return 4 outputs to match outputs=[thinking, inp, inp, chat]
def chat_step(message, history, thinking):
    history = history or []

    # 1) append user message + empty bot bubble RIGHT AWAY, and show spinner
    history_plus = history + [[message, ""]]
    yield (
        gr.update(visible=True),          # thinking HTML
        gr.update(interactive=False),     # disable input
        gr.update(value=""),              # clear input
        history_plus                      
    )

    # 2) call agent once and stream the bot reply line-by-line
    full = oracc_assist(message, history)
    for state in stream_reply(full, history_plus):
        yield (
            gr.update(visible=True),
            gr.update(),
            gr.update(),
            state
        )

    # 3) hide spinner; re-enable input
    yield (
        gr.update(visible=False),
        gr.update(interactive=True),
        gr.update(),
        state
    )

def new_chat():
    return None  # clears chatbot

WELCOME_MD = """### 👋 Welcome to ORACC-Assist

This assistant helps you work with ORACC corpora:

- **Translate** Akkadian/Sumerian passages  
- **Morphologically tag** tokens (lemma, POS, features)  
- **Catalog search** across VRT → dataset → index using RAG

**Examples to try:**
- `Translate: 1. a-na bē-lī-ia qibīma …`
- `Morph tag: 1. lú-sipa …`
- `Which tablets mention "Sîn-iddinam"?`

Tips: Use short inputs for morphology; for catalog queries, try alternate spellings or remove diacritics.
"""

custom_css = """
:root{
  --bg:#0b0f0c; --panel:#0f1512; --panel-2:#111a16;
  --text:#e6eee6; --muted:#b9c8b9;
  --accent:#6ea84f;          /* olive/green */
  --accent-2:#22c55e;        /* spring green */
  --border:rgba(140,177,120,.18);
}
.gradio-container{max-width:1400px !important; margin:0 auto;}  /* wider */
body{background:var(--bg);} *{scrollbar-width:thin}

/* Layout cards */
.sidebar{background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:14px; height:100%}
.maincard{background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:0}

/* Header */
.header{
  padding:14px 16px; border-bottom:1px solid var(--border); color:var(--text);
  background:
   radial-gradient(900px 400px at -20% -20%, rgba(110,168,79,.20), transparent),
   radial-gradient(800px 350px at 120% 0%, rgba(34,197,94,.14), transparent);
}

/* Chat bubbles */
.wrap .message{border-radius:16px !important; padding:12px 14px !important; line-height:1.55; color:var(--text)}
.wrap .message.user{background:#172018 !important; border:1px solid var(--border)}
.wrap .message.bot{background:#0f1411 !important; border:1px solid var(--border)}
.wrap .message.user::before{content:"🧑‍💻"; margin-right:8px; font-size:18px}
.wrap .message.bot::before{content:"📜"; margin-right:8px; font-size:18px}

/* Markdown blocks */
.wrap .message pre, .wrap .message code{background:var(--panel-2) !important; border:1px solid var(--border) !important; border-radius:10px !important; color:var(--text)}
.wrap .message pre{padding:10px !important; overflow-x:auto}

/* Sticky input bar */
.inputbar{position:sticky; bottom:0; z-index:30; background:linear-gradient(to top, var(--bg), rgba(11,15,12,0.75) 60%, transparent); padding-top:8px}
.input-card{background:var(--panel); border:1px solid var(--border); border-radius:12px; color:var(--text)}
.input-card textarea{caret-color:var(--accent)}

/* Buttons — hard override all primary-like buttons to green */
button, .gr-button, .gr-button-primary, button.primary{
  background:var(--accent) !important; border:1px solid var(--border) !important; color:#0a0e0a !important;
}
button:hover, .gr-button:hover{filter:brightness(1.05)}
/* Chatbot floating copy buttons etc. */
button[aria-label*="Copy"], [data-testid="copy-button"]{
  background:var(--accent) !important; color:#0a0e0a !important; border:1px solid var(--border) !important;
}

/* Spinner */
.spinner{display:inline-flex; align-items:center; gap:8px; margin:6px 0 2px 6px; padding:8px 10px;
  border-radius:10px; background:rgba(110,168,79,.12); border:1px solid rgba(110,168,79,.35); color:var(--text)}
.dot{width:8px; height:8px; border-radius:50%; background:var(--accent); animation:bounce 1.2s infinite ease-in-out}
.dot:nth-child(2){animation-delay:.15s} .dot:nth-child(3){animation-delay:.3s}
@keyframes bounce{0%,80%,100%{transform:scale(.6);opacity:.7}40%{transform:scale(1);opacity:1}}
"""

def build_ui():
    with gr.Blocks(css=custom_css, theme=gr.themes.Soft(primary_hue="green", secondary_hue="green")) as demo:
        with gr.Row(equal_height=True):
            # ---------- SIDEBAR ----------
            with gr.Column(scale=2, min_width=220):
                gr.Markdown(f"### {APP_TITLE}\n<small>{APP_TAGLINE}</small>", elem_classes=["sidebar"])
                with gr.Group(elem_classes=["sidebar"]):
                    new_btn = gr.Button("＋  New chat", variant="primary")
                    gr.Markdown("**Examples**")

            # ---------- MAIN ----------
            with gr.Column(scale=10, min_width=700):
                with gr.Group(elem_classes=["maincard"]):
                    gr.Markdown(
                        f"""
<div class="header">
  <h3 style="margin:0;color:#eaeef5">Chat</h3>
  <div style="opacity:.75">{APP_TAGLINE}</div>
</div>
""")
                    chat = gr.Chatbot(
                        value=[[None, WELCOME_MD]], height=620, show_copy_button=True, bubble_full_width=True, render_markdown=True, elem_classes=["wrap"]
                    )
                    thinking = gr.HTML(
                        '<div class="spinner"><div class="dot"></div><div class="dot"></div><div class="dot"></div><span>thinking…</span></div>',
                        visible=False
                    )
                    with gr.Row(elem_classes=["inputbar"]):
                        with gr.Column(scale=10):
                            inp = gr.Textbox(
                                placeholder='Ask: “Translate …”, “Morph tag …”, or “Which tablets mention Sîn-iddinam?”',
                                autofocus=True, lines=2, elem_classes=["input-card"]
                            )
                        with gr.Column(scale=2, min_width=140):
                            send_btn = gr.Button("Send ▸", variant="primary")
                    with gr.Row():
                        clear_btn = gr.Button("Clear")

            with gr.Column(scale=3, min_width=250):
                gr.Examples(
                    examples=[
                        "Translate: 1. a-na bē-lī-ia qibīma …",
                        "Morph tag: 1. lú-sipa …",
                        "Which tablets mention Sîn-iddinam?",
                        "Find occurrences of Hammurapi in Old Babylonian texts",
                    ],
                    inputs=inp,
                    examples_per_page=4,
                )

        # Sidebar buttons
        new_btn.click(new_chat, None, chat, queue=False)
        clear_btn.click(new_chat, None, chat, queue=False)

        # Send actions (must return 4 outputs each yield)
        send_btn.click(
            chat_step,
            inputs=[inp, chat, thinking],
            outputs=[thinking, inp, inp, chat],
        )
        inp.submit(
            chat_step,
            inputs=[inp, chat, thinking],
            outputs=[thinking, inp, inp, chat],
        )

    return demo

if __name__ == "__main__":
    build_ui().launch()  # add share=True if you need a public URL
