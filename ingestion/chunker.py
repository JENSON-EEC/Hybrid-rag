import re


class RecursiveChunker:

    def __init__(self, chunk_size=500, chunk_overlap=100):

        if chunk_size < 1 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("Chunk size must be positive and overlap must be between zero and chunk size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text):
        if not text:
            return []
        tokens = list(re.finditer(r"\S+", text))
        if not tokens:
            return []

        chunks = []
        start_index = 0
        while start_index < len(tokens):
            start_char = 0 if start_index == 0 else tokens[start_index].start()
            target = start_char + self.chunk_size
            end_index = start_index
            while end_index < len(tokens) and tokens[end_index].end() <= target:
                end_index += 1
            if end_index == start_index:
                # A single unusually long token is kept intact.
                end_index += 1
            end_char = tokens[end_index].start() if end_index < len(tokens) else len(text)
            chunks.append(text[start_char:end_char])
            if end_index >= len(tokens):
                break

            if self.chunk_overlap == 0:
                start_index = end_index
                continue

            overlap_target = end_char - self.chunk_overlap
            candidates = [i for i in range(start_index + 1, end_index)
                          if tokens[i].start() <= overlap_target]
            next_index = candidates[-1] if candidates else end_index
            if next_index <= start_index:
                next_index = end_index
            start_index = next_index

        return chunks

    def split_documents(self, documents):

        all_chunks = []
        next_chunk_id = 0

        for document in documents:

            chunks = self.split_text(document["text"])

            for page_chunk_index, chunk in enumerate(chunks):

                all_chunks.append({
                    "chunk_id": next_chunk_id,
                    "chunk_index": page_chunk_index,
                    "text": chunk,
                    "source": document["source"],
                    "page": document["page"]
                })
                next_chunk_id += 1

        return all_chunks
