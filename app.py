import os
import torch
import langchain
from langchain_community.cache import SQLiteCache
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
import gradio as gr

# === 1. Activăm cache-ul persistent pentru LLM ===
langchain.llm_cache = SQLiteCache(database_path=".langchain.db")
print("✅ Cache-ul persistent SQLite activat.")

def load_rag_chain():
    """
    Încarcă documentele, modelul și creează lanțul RAG cu suport pentru conversație.
    """
    print("Încep încărcarea modelului și a documentelor...")

    try:
        script_dir = os.path.dirname(__file__)
    except NameError:
        script_dir = os.getcwd()

    txt_file_path = os.path.join(script_dir, "documents", "bns_test.txt")
    pdf_file_path = os.path.join(script_dir, "documents", "Populatia.pdf")

    # --- Încărcăm documentele ---
    txt_loader = TextLoader(txt_file_path, encoding="utf-8")
    pdf_loader = PyPDFLoader(pdf_file_path)
    txt_docs = txt_loader.load()
    pdf_docs = pdf_loader.load()
    all_docs = txt_docs + pdf_docs
    print(f"Am încărcat {len(all_docs)} documente/pagini.")

    # --- Creăm/încărcăm indexul FAISS ---
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    index_path = os.path.join(script_dir, "faiss_index")

    if os.path.exists(index_path):
        print("🔄 Încărcăm indexul FAISS existent...")
        db = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    else:
        print("⚙️ Construim indexul FAISS pentru prima dată...")
        db = FAISS.from_documents(all_docs, embeddings)
        db.save_local(index_path)
        print("💾 Index FAISS salvat pentru utilizări viitoare.")

    retriever = db.as_retriever(search_kwargs={"k": 4})

    # --- Încărcăm modelul Qwen cu quantization dacă este posibil ---
    model_name = "Qwen/Qwen2.5-14B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=True)

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            load_in_4bit=True,  # Quantization pentru performanță mai bună
            device_map="auto",
            trust_remote_code=True
        )
    except Exception:
        print("⚠️ Quantization 4-bit indisponibil. Folosim FP16.")
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    gen_pipe = pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=128,
        do_sample=True,
        temperature=0.1,
        top_p=0.95,
        eos_token_id=im_end_id,
        pad_token_id=tokenizer.eos_token_id,
        return_full_text=False
    )
    llm = HuggingFacePipeline(pipeline=gen_pipe)

    # --- Adăugăm memorie conversațională ---
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    # --- Construim lanțul RAG conversațional ---
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=False,
        combine_docs_chain_kwargs={"prompt": None}  # putem pune prompt personalizat dacă vrei
    )

    print("🚀 Modelul și lanțul RAG au fost încărcate cu succes!")
    return chain

# === 2. Încărcăm modelul și lanțul RAG o singură dată ===
rag_chain = load_rag_chain()

# === 3. Funcția de chat pentru Gradio ===
def chat_response(message, history):
    print(f"Întrebare primită: {message}")
    result = rag_chain({"question": message})
    response = result["answer"]
    print(f"Răspuns generat: {response}")
    return response

# === 4. Interfața Gradio ===
iface = gr.ChatInterface(
    fn=chat_response,
    title="Asistent AI - Statistica.gov.md (Optimizat)",
    description="Pune o întrebare despre documentele încărcate (BNS și populație).",
    examples=[["Care este scopul BNS?"], ["Ce implică recensământul populației?"]],
    theme="soft"
)

if __name__ == "__main__":
    iface.launch()
