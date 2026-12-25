from generation.citation_validator import CitationValidator


validator = CitationValidator()

answer = """
CNN extracts spatial features from network traffic. [S1]

LSTM identifies temporal patterns. [S2]

Autoencoders detect anomalies. [S5]

The models work together to improve intrusion detection. [S10]
"""

sources = [
    {"citation_id": "S1", "source": "report.pdf", "page": 10},
    {"citation_id": "S2", "source": "report.pdf", "page": 15},
    {"citation_id": "S3", "source": "report.pdf", "page": 20}
]

result = validator.validate(answer, sources)

print("\nFinal Validation Result:")
print(result)