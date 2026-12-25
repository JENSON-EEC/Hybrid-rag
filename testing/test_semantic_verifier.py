from generation.semantic_verifier import SemanticCitationVerifier


verifier = SemanticCitationVerifier()


# Sample generated answer
answer = """
CNN extracts spatial features from network traffic. [S1]

LSTM identifies temporal patterns in network traffic. [S2]

Autoencoders detect anomalies using reconstruction error. [S3]

CNN uses blockchain technology for encryption. [S4]
"""


# Sample retrieved context
context = """
[S1]
Source: report.pdf
Page: 10
Content:
CNN is used for efficient spatial feature extraction
from network traffic.

[S2]
Source: report.pdf
Page: 15
Content:
LSTM networks help identify temporal patterns
in sequential network traffic.

[S3]
Source: report.pdf
Page: 20
Content:
Autoencoders detect anomalies by evaluating
reconstruction error.

[S4]
Source: report.pdf
Page: 25
Content:
The system uses an autoencoder for anomaly detection.
"""


# Run semantic verification
result = verifier.verify(
    answer=answer,
    context=context
)


print("\n========== FINAL RESULT ==========")

print(result)