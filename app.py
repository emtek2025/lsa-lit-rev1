import streamlit as st
from Bio import Entrez
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
import matplotlib.pyplot as plt
import re

# ----------------------------
# Streamlit Page Setup
# ----------------------------
st.set_page_config(page_title="PubMed LSA Explorer", layout="wide")
st.title("🔬 PubMed Literature Explorer with LSA")

# ----------------------------
# Sidebar Parameters
# ----------------------------
st.sidebar.header("🔎 Search Parameters")

keywords = st.sidebar.text_input("Keywords (comma separated)", "cancer, immunotherapy")
years = st.sidebar.slider("Publication Year Range", 2000, 2025, (2020, 2025))
language = st.sidebar.selectbox("Language", ["all", "english", "spanish"])
article_type = st.sidebar.multiselect("Article Type", ["Review", "Clinical Trial", "Case Reports"], default=["Review"])
max_results = st.sidebar.slider("Max Results", 10, 200, 50)

# Email required by NCBI
Entrez.email = "your_email@example.com"

# ----------------------------
# Helper Functions
# ----------------------------
def build_query(keywords=[], years=None, language='english', article_type=None):
    query_parts = []
    if keywords:
        query_parts.append(" AND ".join([k.strip() for k in keywords if k.strip()]))
    if years:
        query_parts.append(f"{years[0]}:{years[1]}[dp]")
    if language != "all":
        query_parts.append(f"{language}[lang]")
    if article_type:
        types = " OR ".join([f"{t}[pt]" for t in article_type])
        query_parts.append(f"({types})")
    return " AND ".join(query_parts)

def fetch_pubmed(query, max_results=50):
    handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results)
    record = Entrez.read(handle)
    ids = record["IdList"]
    abstracts = []
    for pmid in ids:
        fetch = Entrez.efetch(db="pubmed", id=pmid, rettype="abstract", retmode="text")
        abstracts.append(fetch.read())
    return abstracts, ids

def preprocess(text):
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text.lower()

def run_lsa(docs, n_topics=5):
    docs_clean = [preprocess(d) for d in docs]
    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(docs_clean)
    svd = TruncatedSVD(n_components=n_topics)
    X_lsa = svd.fit_transform(X)
    terms = vectorizer.get_feature_names_out()
    topic_keywords = []
    for i, comp in enumerate(svd.components_):
        terms_in_topic = [terms[j] for j in comp.argsort()[-10:][::-1]]
        topic_keywords.append((f"Topic {i+1}", terms_in_topic))
    return X_lsa, topic_keywords

# ----------------------------
# Run Search
# ----------------------------
if st.sidebar.button("🚀 Run Search"):
    query = build_query(keywords.split(","), years, language, article_type)
    st.subheader("📝 PubMed Query")
    st.code(query)

    abstracts, pmids = fetch_pubmed(query, max_results)

    if not abstracts:
        st.warning("⚠ No abstracts found. Try different filters.")
    else:
        st.success(f"✅ Fetched {len(abstracts)} abstracts.")

        # Run LSA
        X_lsa, topic_keywords = run_lsa(abstracts)

        # Show Topic Keywords
        st.subheader("📌 Topics Identified by LSA")
        for topic, words in topic_keywords:
            st.write(f"**{topic}:** {', '.join(words)}")

        # Plot PCA 2D map
        st.subheader("📊 Abstract Similarity Map (PCA Projection)")
        pca = PCA(n_components=2)
        coords = pca.fit_transform(X_lsa)
        plt.figure(figsize=(8, 6))
        plt.scatter(coords[:, 0], coords[:, 1], c="blue", alpha=0.6)
        for i, pmid in enumerate(pmids):
            plt.annotate(pmid, (coords[i, 0], coords[i, 1]), fontsize=8, alpha=0.6)
        plt.title("Abstract Similarity Map (2D PCA Projection)")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        st.pyplot(plt)

        # Show abstracts with PubMed links
        st.subheader("📄 Abstracts")
        for i, abs_text in enumerate(abstracts):
            st.markdown(f"**PMID:** [{pmids[i]}](https://pubmed.ncbi.nlm.nih.gov/{pmids[i]}/)")
            st.text_area("Abstract", abs_text[:1000] + "...", height=150)
