import chromadb

from app.core.config import settings


client = chromadb.PersistentClient(path=settings.CHROMA_DB_PATH)

collection = client.get_or_create_collection(
    name=settings.CHROMA_COLLECTION_NAME
)


def store_chunks_in_vector_db(
    document_id: str,
    file_name: str,
    embedded_chunks: list
):
    ids = []
    documents = []
    embeddings = []
    metadatas = []

    for chunk in embedded_chunks:
        chunk_id = f"{document_id}_chunk_{chunk['chunk_index']}"

        ids.append(chunk_id)
        documents.append(chunk["chunk_text"])
        embeddings.append(chunk["embedding"])
        metadatas.append({
            "document_id": document_id,
            "file_name": file_name,
            "page_number": chunk["page_number"],
            "chunk_index": chunk["chunk_index"]
        })

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return {
        "document_id": document_id,
        "stored_chunk_count": len(ids),
        "collection_name": settings.CHROMA_COLLECTION_NAME
    }


def search_similar_chunks(question_embedding: list, top_k: int = 3):
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    formatted_results = []

    for document, metadata, distance in zip(documents, metadatas, distances):
        formatted_results.append({
            "chunk_text": document,
            "document_id": metadata.get("document_id"),
            "file_name": metadata["file_name"],
            "page_number": metadata["page_number"],
            "chunk_index": metadata["chunk_index"],
            "distance": round(distance, 4)
        })

    return formatted_results


def get_collection_count():
    return collection.count()


def get_vector_db_stats():
    return {
        "collection_name": settings.CHROMA_COLLECTION_NAME,
        "total_vectors": collection.count(),
        "database_path": settings.CHROMA_DB_PATH
    }