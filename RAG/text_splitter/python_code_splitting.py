from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

text = """
class Solution:
    def isAnagram(self, s: str, t: str) -> bool:
        if len(s) != len(t):
            return False

        count = [0] * 26
        for i in range(len(s)):
            count[ord(s[i]) - ord('a')] += 1
            count[ord(t[i]) - ord('a')] -= 1

        for val in count:
            if val >= 1:
                return False
        return True


if __name__ == "__main__":
    s = "ahdjdhcc"
    t = "chcjdhad"
    sol = Solution()
    print(sol.isAnagram(s,t))
"""

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=400,
    chunk_overlap=0
)

chunks = splitter.split_text(text)
print(len(chunks))
print(chunks[0])
