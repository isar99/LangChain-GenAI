from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
Cricket is a popular sport played between two teams.
Each team has eleven players.

A cricket match can have different formats:
Test cricket, One Day International, and T20.

The objective is to score more runs than the opponent.
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=0
)

result = splitter.split_text(text)

print(len(result))
print(result)