from pypdf import PdfReader
import pymupdf
import pikepdf
import os
import io
from llm_content_call import contents
import chromadb 
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document



BOOK_NAME="MIT_Technology_Review_11_12_2024_freemagazines_top.pdf"
FILE_Name="E:\\Books\\{}".format(BOOK_NAME)


buffer = io.BytesIO()

def bookmark_to_dict(reader_toc, bookmarks): 
    d1=dict()
    for j in range(len(bookmarks)-1):
        lvl1,title1,page_num1,dest1=bookmarks[j]
        lvl2,title2,page_num2,dest2=bookmarks[j+1]

        pstart=reader_toc[page_num1-1]
        y_start=(dest1["to"]*pstart.transformation_matrix).y if "to" in dest1 else 0

        pend=reader_toc[page_num2-1]
        y_end=(dest2["to"]*pend.transformation_matrix).y if "to" in dest2 else pend.rect.height

        if page_num1==page_num2:
            clip_rect=pymupdf.Rect(0,max(0,y_start-5), pstart.rect.width, y_end)
            text=pstart.get_text("text", clip=clip_rect)
            d1[title1]=text
        
        else:
            chunks=[]
            clip_first = pymupdf.Rect(0, max(0, y_start - 5), pstart.rect.width, pstart.rect.height)
            chunks.append(pstart.get_text("text", clip=clip_first))

            for i in range(page_num1, page_num2 - 1):
                chunks.append(reader_toc[i].get_text("text"))

            clip_last = pymupdf.Rect(0, 0, pend.rect.width, y_end)
            chunks.append(pend.get_text("text", clip=clip_last))

            d1[title1]="".join(chunks)
    return(d1)
            
def extract_text_by_toc_list(pdf_path, op):
    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    
    # 1. Flatten the list of dicts into a list of (title, start_page) tuples
    entries = []
    for item in op:
        for title, page in item.items():
            clean_title = " ".join(title.split())  # removes \n and extra spaces
            entries.append((clean_title, int(page)))
    
    # 2. Slice the PDF between each starting page and the next starting page
    chapter_dict = {}
    for i, (title, start_page) in enumerate(entries):
        # End page is right before the next topic starts (or end of PDF for the last topic)
        end_page = entries[i + 1][1] - 1 if i + 1 < len(entries) else total_pages
        
        # Convert 1-indexed page numbers to 0-indexed for PyMuPDF
        start_idx = max(0, start_page - 1)
        end_idx = min(total_pages, end_page)  # range() stops before end_idx, so page N is at index N-1
        
        text = ""
        for p in range(start_idx, end_idx):
            text += doc[p].get_text() + "\n"
            
        chapter_dict[title] = text.strip()
        
    doc.close()
    print(f"Extracted text for {len(chapter_dict)} chapters.")
    return chapter_dict
     

def get_toc_from_gemini(reader, file_path):
    d2=dict()
    for i in range(0,10):
        page=reader.pages[i]
        text=page.extract_text()
        d2[i]=text
    llm_output=contents(d2)
    d1=extract_text_by_toc_list(file_path, llm_output)
    return(d1)


def add_dict_to_chromadb(chapter_dict, persist_dir="E:\\P2\\Python\\RAG_Model\\chroma_db"):
    """
    Takes a dictionary of {title: content}, chunks the text,
    tags each chunk with its title metadata, and saves it to ChromaDB.
    """
    client = chromadb.PersistentClient(path=persist_dir)
    
    try:
        client.delete_collection("pdf_topics")
        print("Existing collection 'pdf_topics' deleted.")
    except Exception:
        pass  # it didn't exist yet

    collection = client.get_or_create_collection("pdf_topics")

    # 1. Initialize local embeddings 
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 2. Configure chunker for long sections
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    documents_to_embed = []

    # 3. Loop through the dictionary and tag each chunk with its title
    for title, content in chapter_dict.items():
        if not content or not content.strip():
            continue

        chunks = text_splitter.split_text(content)
        for chunk in chunks:
            documents_to_embed.append(
                Document(
                    page_content=chunk,
                    metadata={"topic": title.strip()}
                )
            )

    # 4. Embed and persist to ChromaDB
    vector_store = Chroma.from_documents(
        documents=documents_to_embed,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="pdf_topics"
    )

    return vector_store


if __name__ == "__main__":
    # Open and load the PDF
    
    with pikepdf.open(FILE_Name) as pdf:
        pdf.save(buffer, encryption=False, fix_metadata_version=False)
    

    try:
        reader_toc=pymupdf.open(stream=buffer.getvalue(), filetype="pdf")
        bookmarks = reader_toc.get_toc(simple=False)  # Get bookmarks as a list of tuples
    except Exception as e:
        print(f"Error occurred while reading the PDF: {e}")
        exit(1)    

    if bookmarks:
        print("Bookmarks:")
        d1=bookmark_to_dict(reader_toc,bookmarks)
        print(d1)
        
 
    else:
        try:
            reader = PdfReader(buffer)
            print(f"Total pages: {len(reader.pages)}")
            d1=get_toc_from_gemini(reader, FILE_Name)
        except Exception as e:
            print(f"Error occurred while reading the PDF: {e}")
            exit(1)


    topics_menu=list(d1.keys())
    vector_store = add_dict_to_chromadb(d1)

   
    

    print("ChromaDB path:", os.path.abspath("./chroma_db"))

    

    

