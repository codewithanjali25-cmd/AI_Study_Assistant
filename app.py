
import streamlit as st
import fitz
import re
import tiktoken
import json

# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI Study Assistant")
st.caption("Upload, process, search and prepare documents for AI.")


# ==========================================
# 2. TEXT CLEANING
# ==========================================

def clean_text(text):
    """Clean extracted PDF text."""

    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    text = re.sub(r"[ \t]+", " ", text)

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ==========================================
# 3. PDF TEXT EXTRACTION
# ==========================================

@st.cache_data(show_spinner=False)
def extract_pdf_text(pdf_bytes):

    pdf_document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    try:
        pages = []

        for page_number in range(len(pdf_document)):

            page = pdf_document.load_page(page_number)

            raw_text = page.get_text("text", sort=True)

            cleaned_text = clean_text(raw_text)

            pages.append({
                "page_number": page_number + 1,
                "text": cleaned_text
            })

        return pages

    finally:
        pdf_document.close()


# ==========================================
# 4. DOCUMENT STATISTICS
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
# 5. TOKEN-BASED CHUNKING ENGINE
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

    # Load tokenizer
    encoding = tiktoken.get_encoding("cl100k_base")

    chunks = []

    # Process each PDF page
    for page in pages:

        text = page["text"]

        if not text:
            continue

        # Convert text into tokens
        tokens = encoding.encode(text)

        start = 0

        while start < len(tokens):

            end = min(start + chunk_size, len(tokens))

            # Extract a token window
            chunk_tokens = tokens[start:end]

            # Convert tokens back into readable text
            chunk_text = encoding.decode(chunk_tokens)

            chunks.append({

                "chunk_id": len(chunks) + 1,

                "page_number": page["page_number"],

                "text": chunk_text,

                "token_count": len(chunk_tokens)

            })

            # Move forward while retaining overlap
            if end == len(tokens):
                break

            start = end - chunk_overlap

    return chunks


# ==========================================
# 6. PDF UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)


# ==========================================
# 7. DOCUMENT PROCESSING
# ==========================================

if uploaded_file is not None:

    try:

        pdf_bytes = uploaded_file.getvalue()

        with st.spinner("Processing your PDF..."):

            pages = extract_pdf_text(pdf_bytes)

            stats = calculate_statistics(pages)

            chunks = create_chunks(
                pages,
                chunk_size=1000,
                chunk_overlap=50
            )

        st.success("Document processed successfully!")

        # Document statistics
        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Pages", stats["total_pages"])

        col2.metric("Words", f"{stats['total_words']:,}")

        col3.metric("Characters", f"{stats['total_characters']:,}")

        col4.metric("Total Chunks", len(chunks))

        # Download extracted text
        st.download_button(
            "Download Extracted Text",
            data=stats["full_text"],
            file_name="extracted_text.txt",
            mime="text/plain"
        )

        # ==================================
        # 8. CHUNK VISUALIZATION
        # ==================================

        st.divider()

        st.subheader("Document Chunks")

        st.write(
            "Your document has been divided into smaller "
            "token-based pieces."
        )

        for chunk in chunks:

            with st.expander(
                f"Chunk {chunk['chunk_id']} | "
                f"Page {chunk['page_number']} | "
                f"{chunk['token_count']} tokens"
            ):

                st.write(chunk["text"])

        # ==================================
        # 9. DOWNLOAD CHUNKS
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
        # 10. ORIGINAL PAGE CONTENT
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

    except Exception as error:

        st.error(f"Processing failed: {error}")

else:

    st.info("Upload a PDF to get started.")
