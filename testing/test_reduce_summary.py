import json
from pathlib import Path

from generation.document_summarizer import MapReduceSummarizer


document_id = input("Document UUID: ").strip()

input_file = Path(
    f"data/summaries/{document_id}_partial_summaries.json"
)

# Load partial summaries
with open(input_file, "r", encoding="utf-8") as file:
    partial_summaries = json.load(file)

print("Partial summaries loaded:", len(partial_summaries))

# Initialize summarizer
summarizer = MapReduceSummarizer()

# Reduce summaries
final_summary = summarizer.reduce_summaries(
    partial_summaries,
    reduce_batch_size=5
)

# Save final summary
output_file = Path(
    f"data/summaries/{document_id}_final_summary.txt"
)

with open(output_file, "w", encoding="utf-8") as file:
    file.write(final_summary)

print("\n========== FINAL DOCUMENT SUMMARY ==========")
print(final_summary)

print("\nSaved to:", output_file)