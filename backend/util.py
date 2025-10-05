
from typing import List
from langchain_community.document_loaders import PyPDFLoader, UnstructuredPDFLoader
from pdf2image import convert_from_path
from langchain_core.documents import Document
import pytesseract
from textwrap import shorten
import itertools, time
from langchain_core.retrievers import BaseRetriever
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from pathlib import Path

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system",
         "You are a helpful assistant. Use ONLY the provided context to answer. "
         "If the answer isn't in the context, say you don't know.\n\n"
         "Context:\n{context}\n"),
        ("human", "{question}"),
    ]
)


try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter  # fallback

def split_pdf_preserve_metadata(pdf_path: str, chunk_size: int = 100, chunk_overlap: int = 0):
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()  # list[Document] with .page_content and .metadata["page"]
    if sum(len(d.page_content or "") for d in pages) == 0:
        # 2) Fallback to OCR (slower, but works for scanned PDFs)
        images = convert_from_path(pdf_path, dpi=300)
        pages = []
        for i, img in enumerate(images, start=1):
            text = pytesseract.image_to_string(img)
            pages.append(
                Document(page_content=text, metadata={"source": pdf_path, "page": i})
            )

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(pages)  # list[Document]

def view_chunks(args, chunks):
    for i, d in enumerate(chunks[:args.show], start=1):
        page = d.metadata.get("page", "?")  # PyPDFLoader sets this
        source = d.metadata.get("source", "")
        preview = shorten((d.page_content or "").replace("\n", " "), width=140, placeholder="…")
        print(f"[{i}] source={source} page={page} chars={len(d.page_content)}")
        print(f"  {preview}\n")


def to_record_doc(d, i):
    # Use deterministic IDs if re-ingesting the same doc later (so upsert overwrites)
    page = int(d.metadata.get("page", 0))
    src  = d.metadata.get("source", "")
    return {
        "_id": f"{src}:p{page}:c{i}",
        "chunk_text": d.page_content,       # MUST match the field_map ("chunk_text")
        "source": src,
        "filename": Path(src).name,
        "page": page,
        "seq": i
    }


def chunked(iterable, size):
    it = iter(iterable)
    while True:
        batch = list(itertools.islice(it, size))
        if not batch:
            break
        yield batch


def format_docs(docs: List[Document]) -> str:
    lines = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("filename") or d.metadata.get("source") or "unknown"
        page = d.metadata.get("page")
        score = d.metadata.get("score")
        header = f"[{i}] {src}" + (f" p.{page}" if page is not None else "") + (f" (score={score:.3f})" if score is not None else "")
        lines.append(header + "\n" + d.page_content.strip())
    return "\n\n".join(lines)

def build_rag_chain(
    retriever: BaseRetriever,
    temperature: float = 0.0,
):
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",   # matches the doc
        temperature=temperature,
        api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    )
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain

