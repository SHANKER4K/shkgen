import streamlit as st
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lightweight_qa_system import IslamicQASystem
from transformer_qa import TransformerQASystem

st.set_page_config(page_title="QA System Comparison", layout="wide")

st.sidebar.title("QA System Comparison")

with st.sidebar.expander(" Islamic Dataset Config", expanded=True):
    data_source = st.radio(
        "Data Source",
        ["Default (Kaggle Islamic Fatwa)", "Custom CSV"],
        label_visibility="collapsed",
    )

    if data_source == "Custom CSV":
        data_path = st.text_input(
            "CSV File Path",
            placeholder="/path/to/your/dataset.csv",
            help="CSV must have 'question' and 'answer' columns. Optional: 'category' column.",
        )
        c1, c2 = st.columns([1, 1])
        with c1:
            load_btn = st.button(" Load Dataset", type="primary", width='stretch')
        with c2:
            st.download_button(
                " Example CSV",
                data="question,answer,category\nما هي أركان الإسلام؟,أركان الإسلام خمسة: الشهادتان...،,العقيدة\n",
                file_name="example_dataset.csv",
                mime="text/csv",
                width='stretch',
            )
    else:
        data_path = None
        load_btn = False

    if st.button(" Reset to Default", width='stretch'):
        for key in ['qa_system', 'tqa_system']:
            st.session_state.pop(key, None)
        st.rerun()


if 'qa_system' not in st.session_state:
    with st.spinner("Building BM25 index..."):
        st.session_state.qa_system = IslamicQASystem()
    with st.spinner("Initializing Transformer QA (DistilBERT)..."):
        st.session_state.tqa_system = TransformerQASystem(data=st.session_state.qa_system.data)
    st.rerun()

if load_btn:
    if data_path and os.path.exists(data_path):
        with st.spinner("Building BM25 index..."):
            st.session_state.qa_system = IslamicQASystem(data_path=data_path)
        with st.spinner("Initializing Transformer QA (DistilBERT)..."):
            st.session_state.tqa_system = TransformerQASystem(data=st.session_state.qa_system.data)
        st.rerun()
    elif data_path:
        st.error("File not found. Please check the path.")
    else:
        st.warning("Please enter a CSV file path.")

qa = st.session_state.qa_system
tqa = st.session_state.tqa_system

st.sidebar.divider()
st.sidebar.subheader(" Islamic Settings")
top_k = st.sidebar.slider("Number of results", 1, 10, 2)
threshold_bm25 = st.sidebar.slider("BM25 threshold", 0.0, 5.0, 0.0, 0.1)
threshold_tfidf = st.sidebar.slider("TF-IDF threshold", 0.0, 1.0, 0.0, 0.05)

st.sidebar.divider()
st.sidebar.subheader(" System Info")
st.sidebar.write(f"**Q&A pairs:** {len(qa.data)}")
st.sidebar.write(f"**Columns:** {', '.join(qa.data.columns)}")
if 'category' in qa.data.columns:
    cats = qa.get_categories()
    st.sidebar.write(f"**Categories:** {len(cats)}")
    with st.sidebar.expander("View categories"):
        for c in cats:
            st.sidebar.write(f"- {c}")
st.sidebar.write(f"**BM25 vocabulary:** {len(qa.ranker.vocabulary)} tokens")
st.sidebar.write(f"**TF-IDF vocabulary:** {len(qa.tfidf_ranker.vocabulary)} tokens")
st.sidebar.write(f"**Avg doc length:** {qa.ranker.avg_doc_length:.0f} tokens")

st.sidebar.divider()
st.sidebar.markdown("####  Dataset Preview")
st.sidebar.dataframe(qa.data.head(3), width='stretch')

tab1, tab2, tab3 = st.tabs([
    " Islamic QA (BM25)",
    " Transformer QA (BM25Okapi + DistilBERT)",
    " Islamic QA (TF-IDF + Cosine)",
])

with tab1:
    st.title(" Islamic Question Answering (BM25)")
    st.markdown("Ask a question in **Arabic** — BM25 ranks Islamic fatwa documents by relevance. Scores are unbounded (can exceed 1.0).")

    c1, c2 = st.columns([5, 1])
    with c1:
        query = st.text_area(
            "Your Question",
            placeholder="اكتب سؤالك هنا...",
            height=100,
            label_visibility="collapsed",
            key="islamic_query",
        )
    with c2:
        st.write("")
        st.write("")
        ask = st.button(" Ask", type="primary", width='stretch', key="islamic_ask")

    if ask:
        if not query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Searching for answers..."):
                results = qa.answer(query.strip(), top_k=top_k, threshold=threshold_bm25)

            if results:
                st.success(f"Found {len(results)} relevant answer(s)")

                for i, result in enumerate(results):
                    with st.container():
                        st.subheader(f"Answer #{i+1}")
                        score = result['confidence']
                        c1, c2 = st.columns([3, 1])
                        with c1:
                            st.markdown(f"**BM25 relevance score:** `{score:.4f}`")
                        with c2:
                            st.metric("Score", f"{score:.2f}")
                        st.markdown("** Matched Question:**")
                        st.info(result['question'])
                        st.markdown("** Answer:**")
                        st.success(result['answer'])
                        st.divider()
            else:
                st.warning("No matching answers found. Try rephrasing or lowering the threshold.")

with tab2:
    st.title(" Transformer Question Answering")
    st.markdown("Ask a question in **Arabic** — BM25Okapi retrieves the best matching answer, then DistilBERT extracts a precise answer span from it.")

    c1, c2 = st.columns([5, 1])
    with c1:
        query2 = st.text_area(
            "Your Question",
            placeholder="اكتب سؤالك هنا...",
            height=100,
            label_visibility="collapsed",
            key="transformer_query",
        )
    with c2:
        st.write("")
        st.write("")
        ask2 = st.button(" Ask", type="primary", width='stretch', key="transformer_ask")

    if ask2:
        if not query2.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("BM25Okapi retrieval + DistilBERT inference..."):
                try:
                    result = tqa.answer(query2.strip())
                except Exception as e:
                    st.error(f"Error: {e}")
                    st.stop()

            st.success("Answer extracted!")

            cc1, cc2, cc3 = st.columns([2, 2, 1])
            with cc1:
                st.metric("Extracted Answer", result['answer'])
            with cc2:
                st.metric("Confidence", f"{result['confidence']:.1%}")
            with cc3:
                st.metric("Doc #", result['context_index'] + 1)

            st.markdown("** Matched Question (retrieved by BM25Okapi):**")
            st.info(result['matched_question'])

            st.markdown("** Full Answer (context fed to DistilBERT):**")
            st.info(result['context'])

            st.markdown("** Extracted Answer (DistilBERT span):**")
            st.success(result['answer'])

            st.divider()
            st.caption("Pipeline: BM25Okapi (retrieve best answer) → DistilBERT (extract precise span)")

with tab3:
    st.title(" Islamic Question Answering (TF-IDF + Cosine Similarity)")
    st.markdown("Ask a question in **Arabic** — TF-IDF vectorizes questions and ranks by cosine similarity. Scores are in [0, 1].")

    c1, c2 = st.columns([5, 1])
    with c1:
        query3 = st.text_area(
            "Your Question",
            placeholder="اكتب سؤالك هنا...",
            height=100,
            label_visibility="collapsed",
            key="tfidf_query",
        )
    with c2:
        st.write("")
        st.write("")
        ask3 = st.button(" Ask", type="primary", width='stretch', key="tfidf_ask")

    if ask3:
        if not query3.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Computing TF-IDF cosine similarity..."):
                results = qa.answer_tfidf(query3.strip(), top_k=top_k, threshold=threshold_tfidf)

            if results:
                st.success(f"Found {len(results)} relevant answer(s)")

                for i, result in enumerate(results):
                    with st.container():
                        st.subheader(f"Answer #{i+1}")
                        score = result['confidence']
                        c1, c2 = st.columns([3, 1])
                        with c1:
                            st.markdown(f"**Cosine similarity:** `{score:.4f}`")
                        with c2:
                            st.metric("Score", f"{score:.1%}")
                        st.progress(min(score, 1.0))
                        st.markdown("** Matched Question:**")
                        st.info(result['question'])
                        st.markdown("** Answer:**")
                        st.success(result['answer'])
                        st.divider()
            else:
                st.warning("No matching answers found. Try rephrasing or lowering the threshold.")

st.markdown("---")
st.caption("Tab 1: BM25 · Tab 2: BM25Okapi + DistilBERT · Tab 3: TF-IDF + Cosine Similarity")
