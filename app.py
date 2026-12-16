"""Streamlit UI for the Kiruva Skin support assistant (demo, fictional brand).

    python -m streamlit run app.py
"""
import streamlit as st

from src import config
from src.answer import Assistant
from src.data_loader import load_products

st.set_page_config(page_title="Kiruva Skin Assistant", page_icon="🧴")

EXAMPLES = [
    "How do I use the vitamin C serum?",
    "Can I use the retinol serum with the AHA peel?",
    "Which products contain niacinamide?",
    "How should I start using the retinol serum?",
    "What SPF does the mineral sunscreen have?",
    "Is the ceramide cream okay for sensitive skin?",
    "Can I use retinol with vitamin C?",
    "Do I need to wash off the micellar water?",
    "What is the caffeine eye cream supposed to help with?",
    "How should I store the vitamin C serum?",
    "Who won the football world cup?",
    "My face is red and itchy after using a serum",
]
PER_ROW = 4


@st.cache_resource(show_spinner="Loading product information...")
def get_assistant():
    return Assistant.from_data()


@st.cache_data
def products_by_url():
    return {p["source_url"]: p for p in load_products()}


@st.dialog("Product information", width="large")
def show_product(url):
    p = products_by_url()[url]
    st.subheader(p["name"])
    st.caption(f"{p['category']} · {p['price']} {p['currency']} · {p['id']}")
    st.markdown("**Ingredients:** " + ", ".join(p["ingredients"]))
    st.markdown("**How to use:** " + p["how_to_use"])
    st.markdown("**Claims:** " + "; ".join(p["claims"]))
    if p["faqs"]:
        st.markdown("**FAQs**")
        for faq in p["faqs"]:
            st.markdown(f"- *{faq['question']}* {faq['answer']}")
    # Backticks stop Streamlit auto-linking a URL that cannot be opened.
    st.caption(f"Source record (fictional, demo data, not a web page): `{url}`")


def show_sources(urls, key):
    """Each source is a button that opens the cited product's record in this app.
    (The stored URLs belong to a fictional brand and cannot be opened in a browser.)"""
    known = products_by_url()
    if not urls:
        return
    st.caption("Sources (click to open the product record)")
    for url in urls:
        name = known[url]["name"] if url in known else url
        if st.button(f"📄 {name}", key=f"{key}-{url}"):
            show_product(url)


def show_result(result, key):
    kind = result["kind"]
    if kind == "reaction":
        st.warning(result["text"])
        return
    if kind == "no_answer":
        st.info(result["text"])
        return
    if kind == "fallback":
        st.warning(result["text"])
        for p in result["passages"]:
            st.markdown(f"> {p['text']}")
        if result.get("error"):
            with st.expander("Why did the AI step fail?"):
                st.code(result["error"])
    else:
        st.markdown(result["text"])
    show_sources(result["sources"], key)


st.title("Kiruva Skin Assistant")
st.caption(
    "Demo project. Kiruva Skin is a fictional brand with invented products. "
    "Answers come only from the product information, and cite their source. "
    "For skin reactions, please contact a professional."
)

if not config.GEMINI_API_KEY:
    st.info("No Gemini key found (.env). Questions that reach the AI step will show "
            "the most relevant passages instead.")

assistant = get_assistant()

if "history" not in st.session_state:
    st.session_state.history = []

with st.expander("Try an example question", expanded=not st.session_state.history):
    for start in range(0, len(EXAMPLES), PER_ROW):
        cols = st.columns(PER_ROW)
        for col, (i, ex) in zip(cols, enumerate(EXAMPLES[start:start + PER_ROW], start)):
            if col.button(ex, key=f"ex-{i}", use_container_width=True):
                st.session_state.pending = ex

for n, item in enumerate(st.session_state.history):
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        show_result(item["result"], key=f"h{n}")

typed = st.chat_input("Ask about a product, ingredient or how to use it")
clicked = st.session_state.pop("pending", None)
last = st.session_state.history[-1]["question"] if st.session_state.history else None
if clicked == last:
    clicked = None  # double-click on the same example: do not ask it twice
question = typed or clicked
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            result = assistant.ask(question)
        show_result(result, key=f"h{len(st.session_state.history)}")
    st.session_state.history.append({"question": question, "result": result})
