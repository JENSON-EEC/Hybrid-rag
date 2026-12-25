from generation.llm import LLMGenerator
import json
import time
import hashlib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class MapReduceSummarizer:
    def _generate_with_retry(self, prompt, attempts=6):
        for attempt in range(attempts):
            try:
                return self.llm.generate(prompt)
            except Exception as exc:
                retryable = isinstance(exc, (TimeoutError, ConnectionError)) or type(exc).__name__ in {
                    "APIConnectionError", "APITimeoutError", "InternalServerError", "RateLimitError"
                }
                if not retryable or attempt + 1 == attempts:
                    raise
                delay = min(2 ** (attempt + 1), 30)
                logger.warning("Temporary LLM error; retry in %ss (%s/%s)", delay, attempt + 1, attempts)
                time.sleep(delay)

    @staticmethod
    def _save_json(path, data):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + ".tmp")
        temp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        temp_path.replace(path)

    def reduce_summaries(self, partial_summaries, reduce_batch_size=5, checkpoint_path=None,
                         progress_callback=None):

        if reduce_batch_size < 1:
            raise ValueError("reduce_batch_size must be greater than zero")


        current_summaries = [
            item["summary"]
            for item in partial_summaries
        ]
        if not current_summaries:
            return ""

        digest = hashlib.sha256("\n".join(current_summaries).encode("utf-8")).hexdigest()
        checkpoint = {"input_digest": digest, "levels": {}}
        checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        if checkpoint_path and checkpoint_path.exists():
            try:
                saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                if saved.get("input_digest") == digest and isinstance(saved.get("levels"), dict):
                    checkpoint = saved
            except (OSError, ValueError, AttributeError):
                pass

        level = 1

        while len(current_summaries) > 1:


            reduced_summaries = []
            cached_level = checkpoint["levels"].get(str(level), [])
            expected_groups = (len(current_summaries) + reduce_batch_size - 1) // reduce_batch_size
            if isinstance(cached_level, list):
                reduced_summaries.extend(cached_level[:expected_groups])
            if progress_callback:
                progress_callback(f"reduce level {level}", len(reduced_summaries), expected_groups)

            for i in range(len(reduced_summaries) * reduce_batch_size, len(current_summaries), reduce_batch_size):

                batch = current_summaries[
                    i:i + reduce_batch_size
                ]

                combined_text = "\n\n".join(batch)

                prompt = f"""
    You are an expert document summarization assistant.

    Combine the following partial summaries into one coherent summary.

    Instructions:
    1. Preserve important technical details.
    2. Identify common themes.
    3. Remove duplicate information.
    4. Preserve important findings and conclusions.
    5. Maintain logical structure.
    6. Do not invent information.
    7. Do not omit important information.

    PARTIAL SUMMARIES:

    {combined_text}

    COMBINED SUMMARY:
    """


                summary = self._generate_with_retry(prompt)

                reduced_summaries.append(summary)
                checkpoint["levels"][str(level)] = reduced_summaries
                if checkpoint_path:
                    self._save_json(checkpoint_path, checkpoint)
                if progress_callback:
                    progress_callback(f"reduce level {level}", len(reduced_summaries), expected_groups)

            current_summaries = reduced_summaries

            level += 1


        return current_summaries[0]
    def map_document(self, chunks, checkpoint_path, progress_callback=None):

        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        # Load previously completed summaries
        if checkpoint_path.exists():
            try:
                loaded = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                partial_summaries = loaded if isinstance(loaded, list) else []
                partial_summaries = [item for item in partial_summaries if isinstance(item, dict)
                                     and isinstance(item.get("batch_number"), int)
                                     and isinstance(item.get("summary"), str)]
            except (OSError, ValueError):
                partial_summaries = []

        else:
            partial_summaries = []

        completed_batches = {
            item["batch_number"]
            for item in partial_summaries
        }

        batches = self.create_batches(chunks)
        logger.info("Map summary: %s chunks across %s batches; %s batches cached",
                    len(chunks), len(batches), len(completed_batches))


        for index, batch in enumerate(batches, start=1):

            # Skip completed batches
            if index in completed_batches:
                if progress_callback:
                    progress_callback("map", index, len(batches))
                continue


            # Retry when Groq rate limit is reached
            summary = self.summarize_batch(batch, batch_number=index)

            # Store completed summary
            partial_summaries.append({

                "batch_number": index,
                "start_page": batch[0].payload.get("page"),
                "end_page": batch[-1].payload.get("page"),
                "summary": summary

            })

            # Keep summaries in batch order
            partial_summaries.sort(
                key=lambda item: item["batch_number"]
            )

            # Save immediately after each successful batch
            self._save_json(checkpoint_path, partial_summaries)
            if progress_callback:
                progress_callback("map", index, len(batches))

        if progress_callback:
            progress_callback("map", len(batches), len(batches))
        return partial_summaries


    def __init__(self, batch_size=20):

        self.llm = LLMGenerator()
        self.batch_size = batch_size

    def create_batches(self, chunks):

        batches = []

        for i in range(0, len(chunks), self.batch_size):

            batch = chunks[i:i + self.batch_size]

            batches.append(batch)

        return batches

    def summarize_batch(self, batch, batch_number):

        content = []

        for chunk in batch:

            page = chunk.payload.get("page", "Unknown")
            text = chunk.payload.get("text", "")

            content.append(
                f"Page {page}:\n{text}"
            )

        combined_text = "\n\n".join(content)

        prompt = f"""
You are an expert document summarization assistant.

Summarize the following document sections.

Instructions:
1. Identify the main topics.
2. Preserve important technical information.
3. Include important methods, components and findings.
4. Remove unnecessary repetition.
5. Do not invent information.
6. Maintain the original meaning.
7. Write a structured summary.

DOCUMENT CONTENT:

{combined_text}

SUMMARY:
"""


        summary = self._generate_with_retry(prompt)

        return summary
