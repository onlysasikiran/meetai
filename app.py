"""Local Streamlit interface. All requests go to the local MeetAI API."""

import json
import os

import requests
import streamlit as st

API = os.environ.get("MEETAI_API", "http://127.0.0.1:8000")

st.set_page_config(page_title="MeetAI", layout="centered")
st.title("MeetAI")
transcript = st.file_uploader("Meeting transcript", type=["pdf", "md", "txt"])
operation = st.radio(
    "Task",
    ["Ask a question", "Summarize the meeting", "Extract decisions and actions"],
    horizontal=True,
)
task = {
    "Ask a question": "ask",
    "Summarize the meeting": "summary",
    "Extract decisions and actions": "extract",
}[operation]
system = "meetai"
if task != "extract":
    system = st.selectbox(
        "System",
        ["meetai", "baseline"],
        format_func={"meetai": "MeetAI", "baseline": "Standard RAG"}.get,
    )
question = st.text_input("Question", max_chars=2000) if task == "ask" else ""
if st.button(
    "Run",
    type="primary",
    disabled=not transcript or (task == "ask" and not question.strip()),
):
    with st.spinner("Reading the transcript and checking evidence…"):
        try:
            response = requests.post(
                API + "/analyze",
                files={"transcript": (transcript.name, transcript.getvalue())},
                data={"operation": task, "system": system, "question": question},
                timeout=(5, 1800),
            )
            result = response.json()
            if not response.ok:
                st.error(str(result.get("detail", "The request failed")))
            elif result["abstained"]:
                st.info("No supported answer was found in the transcript.")
            else:
                if "items" in result:
                    for item in result["items"]:
                        st.markdown(f"**{item['kind'].replace('_', ' ').title()}**")
                        st.text(item["text"])
                        for field in ("owner", "deadline"):
                            if item.get(field):
                                st.text(f"{field.title()} · {item[field]['value']}")
                        st.caption(" · ".join(f"T{r}" for r in item["cites"]))
                else:
                    for claim in result["claims"]:
                        st.text(claim["text"])
                        st.caption(" · ".join(f"T{r}" for r in claim["cites"]))
                with st.expander("Source evidence"):
                    for ref, source in result["evidence"].items():
                        time = (
                            f" · {source['timestamp']}"
                            if source.get("timestamp")
                            else ""
                        )
                        st.text(f"T{ref} · {source['speaker']}{time}")
                        st.text(source["text"])
                st.download_button(
                    "Download JSON",
                    json.dumps(result, ensure_ascii=False, indent=2),
                    "meetai-results.json",
                    "application/json",
                    on_click="ignore",
                )
        except (requests.RequestException, ValueError):
            st.error(
                "The local MeetAI service could not respond. Check the API and model setup."
            )
