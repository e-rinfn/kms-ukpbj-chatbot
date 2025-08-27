from flask import Flask, request, jsonify
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from pypdf import PdfReader
import os
import re
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Tambahkan ini

# Inisialisasi model Llama 2
llm = Llama(
    model_path="llama-2-7b-chat.Q4_K_M.gguf",
    # n_ctx=2048,
    # n_threads=4

    n_ctx=1024,  # Kurangi context length
    n_threads=4,
    n_gpu_layers=0  # Gunakan CPU saja jika GPU terbatas
)

# Model untuk embeddings
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Variabel untuk menyimpan data PDF
pdf_texts = []
pdf_embeddings = None
pdf_index = None

def preprocess_text(text):
    text = re.sub(r'\s+', ' ', text)  # Ganti multiple whitespace dengan single space
    return text.strip()

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return preprocess_text(text)

def create_vector_index(text_chunks):
    embeddings = embedding_model.encode(text_chunks)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index, embeddings

def get_relevant_context(query, index, texts, embeddings, k=3):
    query_embedding = embedding_model.encode([query])
    distances, indices = index.search(query_embedding, k)
    relevant_texts = [texts[i] for i in indices[0]]
    return "\n\n".join(relevant_texts)

@app.route('/load_pdf', methods=['POST'])
def load_pdf():
    global pdf_texts, pdf_embeddings, pdf_index
    
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    if file and file.filename.endswith('.pdf'):
        temp_path = "temp.pdf"
        file.save(temp_path)
        
        # Ekstrak teks dari PDF
        full_text = extract_text_from_pdf(temp_path)
        
        # Bagi teks menjadi chunk
        chunk_size = 500
        pdf_texts = [full_text[i:i+chunk_size] for i in range(0, len(full_text), chunk_size)]
        
        # Buat vector index
        pdf_index, pdf_embeddings = create_vector_index(pdf_texts)
        
        os.remove(temp_path)
        return jsonify({"message": "PDF loaded successfully", "chunks": len(pdf_texts)})
    else:
        return jsonify({"error": "Invalid file type"}), 400

@app.route('/chat', methods=['POST'])
def chat():
    global pdf_texts, pdf_embeddings, pdf_index
    
    data = request.json
    query = data.get('query')
    
    if not query:
        return jsonify({"error": "No query provided"}), 400
    
    if not pdf_index:
        return jsonify({"error": "No PDF loaded"}), 400
    
    # Dapatkan konteks yang relevan
    context = get_relevant_context(query, pdf_index, pdf_texts, pdf_embeddings)
    
    # Format prompt untuk Llama 2
    prompt = f"""<s>[INST] <<SYS>>
    Anda adalah asisten yang membantu menjawab pertanyaan berdasarkan dokumen PDF.
    Gunakan informasi berikut untuk menjawab pertanyaan. Jika tidak tahu, katakan tidak tahu.
    <</SYS>>

    Konteks: {context}

    Pertanyaan: {query} [/INST]"""
    
    # Generate jawaban
    output = llm(prompt, max_tokens=512, stop=["</s>"], echo=False)
    
    return jsonify({
        "answer": output['choices'][0]['text'].strip(),
        "context": context
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)