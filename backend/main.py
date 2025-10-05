from pinecone import Pinecone, ServerlessSpec
import sys
import argparse
import util,time
from pinecone.exceptions import PineconeApiException
from retriever import PineconeIntegratedRetriever
from dotenv import load_dotenv
from pathlib import Path; 
import os

MAX_BATCH = 96
load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Test PDF splitting with metadata.")
    parser.add_argument("pdf_path", help="Path to the PDF file")
    parser.add_argument("--size", type=int, default=100, help="Chunk size (characters)")
    parser.add_argument("--overlap", type=int, default=0, help="Chunk overlap (characters)")
    parser.add_argument("--show", type=int, default=5, help="How many sample chunks to print")
    args = parser.parse_args()

    # try:
    #     with open(args.pdf_path, "rb"): print("File exists and is readable.")
    #     chunks = util.split_pdf_preserve_metadata(
    #         pdf_path=args.pdf_path,
    #         chunk_size=args.size,
    #         chunk_overlap=args.overlap
    #     )
    # except Exception as e:
    #     print(f"Error while splitting PDF: {e}")
    #     sys.exit(1)

    # print(f"\nSplit complete. Total chunks: {len(chunks)}")
    # print(f"Chunk size={args.size}, overlap={args.overlap}\n")

    # util.view_chunks(args, chunks)

    pc = Pinecone(api_key=os.getenv("PINECONE_KEY"))

    index_name = "ohs-docs-py"
    namespace = "ohs-namespace"

    # if not pc.has_index(index_name):
    #     pc.create_index_for_model(
    #         name=index_name,
    #         cloud="aws",
    #         region="us-east-1",
    #         embed={
    #             "model":"llama-text-embed-v2",
    #             "field_map":{"text": "chunk_text"}
    #         }
    #     )
    # print("chunks:", len(chunks))
    # for d in chunks[:3]:
    #     print("page:", d.metadata.get("page"), "chars:", len((d.page_content or "")))
    #     print((d.page_content or "")[:200].replace("\n"," "), "\n")

    host = pc.describe_index(index_name)["host"]
    index = pc.Index(host=host)

    # records = [util.to_record_doc(d, i) for i, d in enumerate(chunks, 1)]


    # for batch in util.chunked(records, MAX_BATCH):
    # # optional retry on transient errors
    #     for attempt in range(3):
    #         try:
    #             index.upsert_records(namespace=namespace, records=batch)
    #             break
    #         except PineconeApiException as e:
    #             # Backoff on rate limits; re-raise others
    #             if e.status_code in (429, 503) and attempt < 2:
    #                 time.sleep(1.5 * (attempt + 1))
    #                 continue
    #             raise
    #     metadata_filter = None
    metadata_filter = None

# Quick smoke test: direct Pinecone search (text-in)
    # directSearchTest(namespace, index)


    retriever = PineconeIntegratedRetriever(
        pc=pc,
        index_name=index_name,
        namespace=namespace,
        top_k=5,
        metadata_filter=metadata_filter,
    )

    chain= util.build_rag_chain(retriever)

    question = "Is the Crown Forest Sustainabilty Act, 1994 mentioned anywhere?"
    answer = chain.invoke(question)

    print("\n=== ANSWER ===\n")
    print(answer)

def directSearchTest(namespace, index):
    term = "Worker Education"  # pick a common term from the doc
    res = index.search(
        namespace=namespace,
        query={"inputs": {"text": term}, "top_k": 5},
        fields=["chunk_text", "source", "filename", "page", "chunk"]
    )

    hits = res.get("result", {}).get("hits", []) or res.get("matches", [])
    print("\n=== DIRECT SEARCH CHECK ===")
    for i, h in enumerate(hits, 1):
        fld = h.get("fields", {}) 
        score = h.get("_score", h.get("score"))
        print(f"{i}. score={score:.3f} src={fld.get('filename') or fld.get('source')} p={fld.get('page')}")
        snippet = (fld.get("chunk_text","") or "").replace("\n"," ")[:160]
        print("   ", snippet if snippet.strip() else "(EMPTY TEXT)")

#     res = index.search(
#     namespace=namespace,
#     query={"inputs": {"text": "vacation rules for contractors"}, "top_k": 3},
#     fields=["chunk_text", "source", "page"]
# )
#     print("results:",res)
#     for m in res["result"]["hits"]:
#         print(round(m["_score"], 3), f"p.{m['fields']['page']}", m['fields']["source"], m['fields']["chunk_text"][:120].replace("\n", " "))

if __name__ == "__main__":
    main()