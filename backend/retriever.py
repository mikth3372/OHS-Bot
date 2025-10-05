from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pinecone import Pinecone
from pydantic import Field, PrivateAttr

from typing import List, Optional, Dict, Any

class PineconeIntegratedRetriever(BaseRetriever):
    """LangChain retriever that queries a Pinecone integrated-model index with TEXT."""
    pc: Any
    index_name: str
    namespace: str = "docs"
    top_k: int = 5
    fields: List[str] = Field(default_factory=lambda: ["chunk_text", "source", "filename","page","chunk"])
    metadata_filter: Optional[Dict[str, Any]] = None
    _index: Any = PrivateAttr(default=None)
    model_config = {"arbitrary_types_allowed": True}

    def model_post_init(self, __context: Any) -> None:
        host = self.pc.describe_index(self.index_name)["host"]
        self._index = self.pc.Index(host=host)

    
    def _get_relevant_documents(self, query:str) -> List[Document]:
        res = self._index.search(
            namespace = self.namespace,
            query = {"inputs": {"text":query}, "top_k":self.top_k},
            fields = self.fields
        )

        hits = res.get("result", {}).get("hits", []) or res.get("matches", [])
        docs: List[Document] = []
        for h in hits:
            fld = h.get("fields", {}) 
            text = fld.get("chunk_text", "") or ""
            score = h.get("_score", h.get("score"))
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "id": h.get("_id", h.get("id")),
                        "score": score,
                        "source": fld.get("source"),
                        "filename": fld.get("filename"),
                        "page": fld.get("page"),
                        "chunk": fld.get("chunk"),
                    },
                )
            )
        return docs