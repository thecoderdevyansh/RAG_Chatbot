import streamlit as st
import requests

st.title("RAG Query Tool")

query = st.text_input("Ask a question:")

if st.button("Search"):
    response = requests.post(
        "http://127.0.0.1:8001/ask",
        json={"query": query, "top_k": 5, "score_threshold": 2.0}
    )
  
    data = response.json()

    st.subheader("Answer")
    st.write(data["answer"])

    st.subheader("Sources")
    for source in data["sources"]:
        st.caption(f"Source: {source['metadata']['source_file']} | Score: {source['similarity_score']:.2f}")
        st.write(source["content"][:200] + "...")