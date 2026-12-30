
import streamlit as st
import pymupdf as fitz
import re
import tiktoken
import json

from embeddings import load_embedding_model


from vector_store import (
    create_vector_index,
    search_similar_chunks
)

from llm import generate_answer
from hybrid_search import hybrid_search


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI Study Assistant")

st.caption(
    "Upload your PDF, explore its contents, "
    "and ask questions using AI-powered RAG."
)


# ==========================================
# 2. LOAD EMBEDDING MODEL
# ==========================================

@st.cache_resource
def get_embedding_model():
    """
    Load the embedding model only once.
    Streamlit reuses the loaded model across reruns.
    """
    return load_embedding_model()


# ==========================================
# 3. TEXT CLEANING
# ==========================================

def clean_text(text):
    """Clean extracted PDF text."""

    # Join words split by hyphens at line endings.
    text = re.sub(
        r"(?<=\w)-\s*\n\s*(?=\w)",
        "",
        text
    )

    # Normalize line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove unnecessary spaces and tabs.
    text = re.sub(r"[ \t]+", " ", text)

    # Reduce excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ==========================================
# 4. PDF TEXT EXTRACTION
# ==========================================

@st.cache_data(show_spinner=False)
def extract_pdf_text(pdf_bytes):
    """Extract and clean text from every PDF page."""

    pdf_document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    try:
        pages = []

        for page_number in range(len(pdf_document)):

            page = pdf_document.load_page(page_number)

            raw_text = page.get_text(
                "text",
                sort=True
            )

            cleaned_text = clean_text(raw_text)

            pages.append({
                "page_number": page_number + 1,
                "text": cleaned_text
            })

        return pages

    finally:
        pdf_document.close()


# ==========================================
# CACHED FAISS VECTOR INDEX
# ==========================================

@st.cache_resource(show_spinner=False)
def get_vector_index(embeddings):
    """
    Create and cache the FAISS index.

    Streamlit reuses the existing index when
    the same embeddings are provided again.
    """
    index = create_vector_index(embeddings)

    return index


# ==========================================
# 5. DOCUMENT STATISTICS
# ==========================================

def calculate_statistics(pages):

    full_text = "\n\n".join(
        page["text"] for page in pages
    )

    return {
        "total_pages": len(pages),
        "total_words": len(full_text.split()),
        "total_characters": len(full_text),
        "full_text": full_text
    }


# ==========================================
# 6. TOKEN-BASED CHUNKING ENGINE
# ==========================================

def create_chunks(
    pages,
    document_name,
    chunk_size=500,
    chunk_overlap=100
):
    """
    Divide PDF text into smaller token-based chunks.
    Each chunk retains its original PDF page number.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative "
            "and smaller than chunk size."
        )

    encoding = tiktoken.get_encoding("cl100k_base")

    chunks = []

    for page in pages:

        text = page["text"]

        if not text:
            continue

        tokens = encoding.encode(text)

        start = 0

        while start < len(tokens):

            end = min(
                start + chunk_size,
                len(tokens)
            )

            chunk_tokens = tokens[start:end]

            chunk_text = encoding.decode(chunk_tokens)

            chunks.append({
                "chunk_id": len(chunks) + 1,
                "document_name": document_name,
                "page_number": page["page_number"],
                "text": chunk_text,
                "token_count": len(chunk_tokens)
            })

            if end == len(tokens):
                break

            start = end - chunk_overlap

    return chunks


# ==========================================
# 7. CACHED EMBEDDING GENERATION
# ==========================================

@st.cache_data(show_spinner=False)
def create_document_embeddings(texts):
    """
    Generate embeddings for document chunks.
    Cache results to avoid recalculating embeddings
    during repeated Streamlit reruns.
    """

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


# ==========================================
# 8. PDF UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)


# ==========================================
# 9. DOCUMENT PROCESSING
# ==========================================

if uploaded_file is not None:

    try:

        pdf_bytes = uploaded_file.getvalue()

        with st.spinner("Processing your PDF..."):

            # Extract PDF text.
            pages = extract_pdf_text(pdf_bytes)

            # Calculate document statistics.
            stats = calculate_statistics(pages)

            # Divide text into chunks.
            chunks = create_chunks(
                pages = pages,
                document_name= uploaded_file.name,
                chunk_size=500,
                chunk_overlap=100
            )

        # Check whether the PDF contains extractable text.
        if not any(chunk["text"].strip() for chunk in chunks):

            st.warning(
                "No extractable text was found in this PDF. "
                "It may be a scanned document requiring OCR."
            )

            st.stop()

        st.success("Document processed successfully!")

        # ==================================
        # 10. DOCUMENT STATISTICS
        # ==================================

        st.divider()

        st.subheader("📊 Document Statistics")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Pages",
            stats["total_pages"]
        )

        col2.metric(
            "Total Words",
            f"{stats['total_words']:,}"
        )

        col3.metric(
            "Total Characters",
            f"{stats['total_characters']:,}"
        )

        col4.metric(
            "Total Chunks",
            len(chunks)
        )

        # ==================================
        # 11. DOWNLOAD EXTRACTED TEXT
        # ==================================

        st.download_button(
            "📥 Download Extracted Text",
            data=stats["full_text"],
            file_name="extracted_text.txt",
            mime="text/plain"
        )

        # ==================================
        # 12. CHUNK VISUALIZATION
        # ==================================

        st.divider()

        st.subheader("📄 Document Chunks")

        st.write(
            "Your PDF has been divided into "
            "smaller token-based pieces."
        )

        for chunk in chunks:

            with st.expander(
                f"Chunk {chunk['chunk_id']} | "
                f"Page {chunk['page_number']} | "
                f"{chunk['token_count']} tokens"
            ):

                st.write(chunk["text"])

        # ==================================
        # 13. DOWNLOAD CHUNKS
        # ==================================

        chunks_json = json.dumps(
            chunks,
            indent=4,
            ensure_ascii=False
        )

        st.download_button(
            "📥 Download Document Chunks",
            data=chunks_json,
            file_name="document_chunks.json",
            mime="application/json"
        )

        # ==================================
        # 14. ORIGINAL PAGE CONTENT
        # ==================================

        st.divider()

        st.subheader("📖 Original PDF Pages")

        for page in pages:

            with st.expander(
                f"Page {page['page_number']}"
            ):

                st.write(
                    page["text"] or "No extractable text found."
                )

        # ==================================
        # 15. GENERATE DOCUMENT EMBEDDINGS
        # ==================================

        st.divider()

        st.subheader("🧠 Document Embeddings")

        with st.spinner(
            "Generating embeddings for document chunks..."
        ):

            chunk_texts = [
                chunk["text"]
                for chunk in chunks
            ]

            embeddings = create_document_embeddings(
                chunk_texts
            )

        st.success("Embeddings generated successfully!")

        col1, col2 = st.columns(2)

        col1.metric(
            "Embedded Chunks",
            embeddings.shape[0]
        )

        col2.metric(
            "Vector Dimensions",
            embeddings.shape[1]
        )

        # ==================================
        # 16. CREATE FAISS VECTOR INDEX
        # ==================================

        with st.spinner(
            "Creating or loading FAISS vector index..."
        ):

            index = get_vector_index(embeddings)

        st.success(
            "FAISS vector index is ready!"
        )

        st.write(
            f"Total vectors stored in FAISS: {index.ntotal}"
        )

        # ==================================
        # 17. RAG QUESTION-ANSWERING INTERFACE
        # ==================================

        st.divider()

        st.header("🤖 Ask Your AI Study Assistant")

        st.write(
            "Ask questions about your uploaded PDF. "
            "The application retrieves relevant passages "
            "and uses Groq to generate answers."
        )

        # User question.
        query = st.text_input(
            "Enter your question",
            placeholder="What is the main topic of this document?"
        )

        # Number of chunks to retrieve.
        top_k = st.slider(
            "Number of relevant chunks to retrieve",
            min_value=1,
            max_value=min(10, len(chunks)),
            value=min(3, len(chunks))
        )

        # Minimum similarity score for accepting retrieved chunks.
        similarity_threshold = st.slider(
            "Minimum similarity score",
            min_value=0.0,
            max_value=1.0,
            value=0.35,
            step=0.05,
            help=(
                "Only chunks with a similarity score at or above "
                "this value will be used to answer your question."
            )
        )

        st.caption(
            "A higher threshold is stricter. If no passages are "
            "retrieved, try lowering the threshold or rephrasing "
            "your question."
        )

        # Generate answer button.
        if st.button(
            "✨ Generate Answer",
            type="primary"
        ):

            if not query.strip():

                st.warning(
                    "Please enter a question."
                )

            else:

                try:

                    # STEP 1 and 2: Retrieve relevant chunks.
                    with st.spinner("Searching your PDF..."):

                        model = get_embedding_model()

                        retrieved_chunks = hybrid_search(
                            query=query,
                            model=model,
                            index=index,
                            chunks=chunks,
                            top_k=top_k,
                            candidate_k=max(top_k * 3, 10),
                            similarity_threshold=similarity_threshold,
                            alpha=0.5
                        )

                    # Do not call the LLM when retrieval finds no matches.
                    if not retrieved_chunks:

                        st.warning(
                            "I couldn't find sufficiently relevant "
                            "information in your PDF. Try rephrasing "
                            "your question or lowering the similarity "
                            "threshold."
                        )

                    else:

                        # STEP 3: Generate answer using Groq.
                        with st.spinner("Generating your answer with Groq..."):

                            rag_result = generate_answer(
                                question=query,
                                retrieved_chunks=retrieved_chunks
                            )

                        # ==================================
                        # DISPLAY AI-GENERATED ANSWER
                        # ==================================

                        st.divider()
                        st.subheader("💡 AI-Generated Answer")
                        st.markdown(rag_result["answer"])

                        # ==================================
                        # DISPLAY SOURCE REFERENCES
                        # ==================================

                        st.subheader("📚 Source References")

                        sources = rag_result.get("sources", [])

                        if sources:
                            st.write(
                                "Information was retrieved from these PDF pages:"
                            )

                            source_labels = [
                                f"Page {page}" for page in sources
                            ]

                            st.write(" | ".join(source_labels))

                        else:
                            st.info("No source pages were identified.")

                        # ==================================
                        # DISPLAY RETRIEVED CHUNKS
                        # ==================================

                        with st.expander(
                            "🔍 View Retrieved Document Passages"
                        ):

                            for rank, result in enumerate(
                                retrieved_chunks,
                                start=1
                            ):

                                chunk = result["chunk"]

                                st.markdown(
                                    f"**Retrieved Passage {rank}**"
                                )

                                st.write(f"Document: {chunk['document_name']}")

                                st.write(
                                    f"Chunk ID: {chunk['chunk_id']}"
                                )

                                st.write(
                                    f"PDF Page: {chunk['page_number']}"
                                )

                                st.write(
                                    f"Hybrid Score: {result['hybrid_score']:.6f}"
                                )

                                if result["similarity_score"] is not None:
                                    st.write(
                                        f"FAISS Similarity: "
                                        f"{result['similarity_score']:.4f}"
                                    )
                                else:
                                    st.write("FAISS Similarity: Not retrieved")

                                st.write(
                                              f"BM25 Score: {result['bm25_score']:.4f}"
                                        )         

                                
                                st.write(
                                    f"FAISS Rank: {result['vector_rank']}"
                                )

                                st.write(
                                    f"BM25 Rank: {result['bm25_rank']}"
                                ) 
                                st.write(chunk["text"])
                                st.divider()

                except Exception as error:

                    st.error(
                        f"Answer generation failed: {error}"
                    )

    except Exception as error:

        st.error(
            f"Document processing failed: {error}"
        )

else:

    st.info(
        "👆 Upload a PDF document to get started."
    )

    st.markdown(
        """
        ### What you can do with this application

        - Upload and process PDF documents.
        - Extract and clean PDF text.
        - Divide documents into smaller chunks.
        - Generate numerical embeddings.
        - Store vectors using FAISS.
        - Search documents using semantic similarity.
        - Ask questions and generate answers using Groq.
        - View the source pages used for answers.
        """
    )
