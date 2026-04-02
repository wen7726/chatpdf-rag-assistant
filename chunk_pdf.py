from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 读取PDF
pdf_path = "data/sample.pdf"
reader = PdfReader(pdf_path)

text = ""
for page in reader.pages:
    text += page.extract_text() + "\n"

# 切分文本
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_text(text)

# 打印结果
print("Total chunks:", len(chunks))
print("First chunk:\n", chunks[0])
