
import streamlit as st
import pymupdf as fitz
import re
import tiktoken
import json

from embeddings import (
    load_embedding_model,
    generate_embeddings
)

from vector_store import (
    create_vector_index,
    search_similar_chunks
)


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
    "Upload, process, search and prepare documents for AI."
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
    chunk_size=1000,
    chunk_overlap=50
):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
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
    Generate embeddings and cache them.
    Repeated Streamlit reruns won't need to
    recalculate embeddings for unchanged text.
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

            # Divide extracted text into chunks.
            chunks = create_chunks(
                pages,
                chunk_size=1000,
                chunk_overlap=50
            )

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

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Pages",
            stats["total_pages"]
        )

        col2.metric(
            "Words",
            f"{stats['total_words']:,}"
        )

        col3.metric(
            "Characters",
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
            "Download Extracted Text",
            data=stats["full_text"],
            file_name="extracted_text.txt",
            mime="text/plain"
        )

        # ==================================
        # 12. CHUNK VISUALIZATION
        # ==================================

        st.divider()

        st.subheader("Document Chunks")

        st.write(
            "Your document has been divided into "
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
            "Download Document Chunks",
            data=chunks_json,
            file_name="document_chunks.json",
            mime="application/json"
        )

        # ==================================
        # 14. ORIGINAL PAGE CONTENT
        # ==================================

        st.divider()

        st.subheader("Original PDF Pages")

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

        st.subheader("Document Embeddings")

        with st.spinner(
            "Generating embeddings for document chunks..."
        ):

            # Extract text from each chunk.
            chunk_texts = [
                chunk["text"]
                for chunk in chunks
            ]

            # Convert chunks into numerical vectors.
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

        with st.spinner("Creating FAISS vector index..."):

            index = create_vector_index(embeddings)

        st.success("FAISS vector index created successfully!")

        st.write(
            f"Total vectors stored in FAISS: {index.ntotal}"
        )

        # ==================================
        # 17. SEMANTIC SEARCH INTERFACE
        # ==================================

        st.divider()

        st.header("🔎 Ask Questions About Your PDF")

        st.write(
            "Ask a question and the application will "
            "retrieve the most relevant sections from your document."
        )

        query = st.text_input(
            "Enter your question",
            placeholder="What is the main topic of this document?"
        )

        top_k = st.slider(
            "Number of relevant chunks to retrieve",
            min_value=1,
            max_value=min(10, len(chunks)),
            value=min(3, len(chunks))
        )

        if st.button(
            "Search Document",
            type="primary"
        ):

            if query.strip():

                with st.spinner("Searching document..."):

                    model = get_embedding_model()

                    results = search_similar_chunks(
                        query=query,
                        model=model,
                        index=index,
                        chunks=chunks,
                        top_k=top_k
                    )

                st.subheader("Relevant Document Sections")

                for rank, result in enumerate(
                    results,
                    start=1
                ):

                    chunk = result["chunk"]

                    with st.expander(
                        f"Result {rank} | "
                        f"Chunk {chunk['chunk_id']} | "
                        f"Page {chunk['page_number']} | "
                        f"Similarity: "
                        f"{result['similarity_score']:.4f}",
                        expanded=(rank == 1)
                    ):

                        st.write(chunk["text"])

            else:

                st.warning(
                    "Please enter a question before searching."
                )

    except Exception as error:

        st.error(
            f"Processing failed: {error}"
        )

else:

    st.info("Upload a PDF to get started.")
