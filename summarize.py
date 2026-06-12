import argparse
import os
import time
from datetime import datetime
from pathlib import Path

import pdfplumber
import ollama
from tqdm import tqdm

def setup_argparse():
    parser = argparse.ArgumentParser(description="Summarize a large PDF book locally using Ollama.")
    parser.add_argument("--pdf", type=str, help="Path to the PDF file.")
    parser.add_argument("--chunk-size", type=int, default=15, help="Number of pages per chunk.")
    parser.add_argument("--model", type=str, default="llama3.1", help="Ollama model to use.")
    return parser.parse_args()

def extract_chunks(pdf_path, chunk_size):
    chunks = []
    current_chunk_text = ""
    current_chunk_start_page = 1
    current_chunk_page_count = 0
    total_chunks = 0
    
    print(f"Extracting text from {pdf_path}...")
    try:
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            for i, page in enumerate(tqdm(pdf.pages, desc="Extracting pages")):
                page_num = i + 1
                try:
                    text = page.extract_text()
                except Exception as e:
                    print(f"Warning: Failed to extract text from page {page_num}: {e}")
                    text = None
                    
                if not text or not text.strip():
                    continue
                    
                current_chunk_text += f"\n\n--- Page {page_num} ---\n\n{text.strip()}"
                current_chunk_page_count += 1
                
                if current_chunk_page_count >= chunk_size:
                    header = f"[Pages {current_chunk_start_page}-{page_num}]"
                    chunks.append((header, current_chunk_text.strip()))
                    current_chunk_text = ""
                    current_chunk_page_count = 0
                    current_chunk_start_page = page_num + 1
                    
            if current_chunk_text.strip():
                header = f"[Pages {current_chunk_start_page}-{total_pages}]"
                chunks.append((header, current_chunk_text.strip()))
                
    except Exception as e:
        print(f"Error opening PDF {pdf_path}: {e}")
        return [], 0
        
    return chunks, total_pages

def call_ollama_with_retry(system_prompt, user_prompt, model):
    max_retries = 3
    base_delay = 2
    
    for attempt in range(max_retries + 1):
        try:
            response = ollama.chat(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                options={"num_ctx": 16384}
            )
            return response['message']['content']
        except Exception as e:
            if attempt < max_retries:
                delay = base_delay * (2 ** attempt)
                print(f"\nOllama error encountered. Retrying in {delay} seconds... ({e})")
                time.sleep(delay)
            else:
                print(f"\nFailed after {max_retries} retries: {e}")
                raise

def summarize_chunk(chunk_header, chunk_text, model):
    system_prompt = """You are a meticulous AI engineering writer. Your job is to output PERFECT, valid Markdown that is highly structured, visually immaculate, and very neat.
You MUST strictly follow the fill-in-the-blank template provided by the user. Do not deviate from the structure or change the headers.
Ensure all tables are perfectly formatted Markdown tables.
Ensure all Mermaid diagrams use the ```mermaid tag and contain valid syntax (e.g., graph TD)."""
    
    user_prompt = f"""Analyze the following section of the provided document.

Your output MUST be structured EXACTLY like this template. Do not add conversational text outside of this template.

### 📖 Core Concepts
[Write 2-3 clear, well-spaced paragraphs explaining the main ideas in a professional tone. Use **bold text** for key terms.]

### 🏗️ Architecture & Workflows
[If the text discusses a process, system, or flow, you MUST create a valid Mermaid flowchart. 
CRITICAL MERMAID RULES TO AVOID SYNTAX ERRORS:
1. You MUST wrap all node labels in double quotes! Example: A["User Input (Text)"] --> B["Model Processing"]
2. Do NOT use HTML tags or unescaped quotes inside the labels.

Example format:
```mermaid
graph TD
    A["Start Process"] --> B["Next Step"]
```
If there is genuinely no process or architecture, simply write: *No specific workflow in this section.*]

### 📊 Technical Tools & Parameters
[If the text compares tools, algorithms, or concepts, you MUST create a clean, aligned Markdown table. Example format:
| Concept/Tool | Description | Key Feature |
|--------------|-------------|-------------|
| Example A    | Details     | Feature     |
If no comparisons exist, write: *No technical comparisons in this section.*]

### 💻 Code Patterns
[If code is mentioned, extract it using standard ```python or ```bash code blocks and explain it briefly. If no code exists, write: *No code snippets in this section.*]

### 💡 Key Insights
- [Bullet point 1 detailing a highly valuable insight]
- [Bullet point 2]
- [Bullet point 3]

Chunk Context: {chunk_header}

Text:
{chunk_text}
"""
    return call_ollama_with_retry(system_prompt, user_prompt, model)

def generate_final_summary(chunk_summaries, model):
    system_prompt = "You are an expert AI author. Provide exactly the requested markdown format and nothing else. No conversational filler."
    
    # We only use the first 5 chunks to build the Executive overview, avoiding context overload on local models
    intro_chunks = chunk_summaries[:5]
    combined_text = "\n\n".join([f"### {header}\n{summary}" for header, summary in intro_chunks])
    
    user_prompt = f"""Based on the following initial chapters of the provided document, write an engaging **EXECUTIVE OVERVIEW** (4 paragraphs) and the **TOP 5 PRACTICAL TAKEAWAYS**.

Initial Chapter Summaries:
{combined_text}

Format your output exactly like this template:
# 📖 Executive Overview
[Write your 4 professional paragraphs here, summarizing the high-level intent of the book]

# 🏆 Top 5 Practical Takeaways
- **[Takeaway 1 Theme]**: [Detailed explanation]
- **[Takeaway 2 Theme]**: [Detailed explanation]
- **[Takeaway 3 Theme]**: [Detailed explanation]
- **[Takeaway 4 Theme]**: [Detailed explanation]
- **[Takeaway 5 Theme]**: [Detailed explanation]
"""
    return call_ollama_with_retry(system_prompt, user_prompt, model)

def main():
    args = setup_argparse()
    
    if args.pdf is None:
        print("Error: PDF file not found. Please provide it via the --pdf argument.")
        return
        
    pdf_path = str(args.pdf)
    if not os.path.exists(pdf_path):
        print(f"Error: The file '{pdf_path}' does not exist.")
        return
        
    chunk_size = args.chunk_size
    model = args.model
    
    print(f"Starting LOCAL summarization process for '{pdf_path}'")
    
    chunks, total_pages = extract_chunks(pdf_path, chunk_size)
    if not chunks:
        print("No extractable text found in the PDF. Exiting.")
        return
        
    total_chunks = len(chunks)
    print(f"Extraction complete. Grouped into {total_chunks} chunks out of {total_pages} total pages.")
    
    print("\n--- Pass 1: Chunk Summarization with Strict Visual Templates (Local) ---")
    chunk_summaries = []
    for header, text in tqdm(chunks, desc="Summarizing & Generating Layouts locally"):
        summary = summarize_chunk(header, text, model)
        chunk_summaries.append((header, summary))
        
    print("\n--- Pass 2: Final Meta-Summarization (Local) ---")
    final_summary_content = generate_final_summary(chunk_summaries, model)
    
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / "summary.md"
    
    date_processed = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    file_name = Path(pdf_path).name
    
    metadata = f"""---
title: "Visual Summary: {file_name}"
total_pages: {total_pages}
total_chunks: {total_chunks}
model_used: {model} (Ollama)
date_processed: {date_processed}
---\n\n"""
    
    # Adding line breaks and strict thematic dividers for visual clarity
    final_markdown = metadata + final_summary_content + "\n\n<br>\n\n# 🔍 Detailed Section-by-Section Breakdown\n\n---\n\n"
    
    for header, summary in chunk_summaries:
        final_markdown += f"## {header}\n\n{summary}\n\n---\n\n<br>\n\n"
        
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(final_markdown)
        
    print(f"\nSuccess! Final visually-structured summary saved to '{output_file}'")

if __name__ == "__main__":
    main()
