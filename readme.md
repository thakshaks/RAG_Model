This projects aims to create a RAG model that can extract topics from books and get topic wise summary from the uploaded book. 

Steps:
a)	A user can upload a file (typically a pdf file).
b)	The tool extracts various topics from the uploaded file.
c)	It displays a list of all the topics.
d)	A user can either select a topic and ask for information about that topic or can ask a question related any of the topics through a chat-box.

API endpoint:
/upload: For uploading the document, text extraction, store embeddings in ChromaDB.
/ask: For asking details. 


Containerization:
Dockerfile to build images can be found in the same folder

Document can be found here:
https://github.com/thakshaks/RAG_Model/blob/main/Report.docx
