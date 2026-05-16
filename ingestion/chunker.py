import re

class SemanticChunker:

    def __init__(self, max_chunk_sentences: int=6, overlap_sentences: int=2):
        self.max_chunk_sentences = max_chunk_sentences
        self.overlap_sentences = overlap_sentences

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        raw = re.split('(?<=[.!?])\\s+', text)
        sentences = [s.strip() for s in raw if s.strip()]
        return sentences

    def chunk_documents(self, documents: list[dict]) -> list[dict]:
        all_chunks: list[dict] = []
        for doc in documents:
            text = doc['content']
            sentences = self._split_sentences(text)
            parent_id = doc['source']
            if not sentences:
                continue
            doc_chunks: list[dict] = []
            start = 0
            while start < len(sentences):
                end = min(start + self.max_chunk_sentences, len(sentences))
                chunk_text = ' '.join(sentences[start:end])
                chunk_meta = {'id': f'{parent_id}_{len(doc_chunks)}', 'source': doc['source'], 'category': doc['category'], 'content': chunk_text, 'parent_doc_id': parent_id, 'chunk_index': len(doc_chunks), 'sentence_range': (start, end)}
                doc_chunks.append(chunk_meta)
                step = self.max_chunk_sentences - self.overlap_sentences
                if step < 1:
                    step = 1
                start += step
            for (i, chunk) in enumerate(doc_chunks):
                chunk['prev_chunk_id'] = doc_chunks[i - 1]['id'] if i > 0 else None
                chunk['next_chunk_id'] = doc_chunks[i + 1]['id'] if i < len(doc_chunks) - 1 else None
            all_chunks.extend(doc_chunks)
        return all_chunks
