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
    parser.add_argument("--chunk-size", type=int, default=5, help="Number of pages per chunk.")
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
    system_prompt = """You are a meticulous analyst and educator. Your job is to output PERFECT, valid Markdown that is highly structured, visually immaculate, very neat, and EXTREMELY DETAILED.
You MUST strictly follow the fill-in-the-blank template provided by the user. Do not deviate from the structure or change the headers.
Ensure all tables are perfectly formatted Markdown tables.
Ensure all Mermaid diagrams use the ```mermaid tag and contain valid syntax (e.g., graph TD)."""
    
    user_prompt = f"""Analyze the following section of the provided document thoroughly. DO NOT generalize. Be extremely specific, citing examples, rules, and page details where possible.

Your output MUST be structured EXACTLY like this template. Do not add conversational text outside of this template.

### 📖 Detailed Breakdown (Page-by-Page)
[Write an extensive, detailed breakdown of the concepts discussed in this chunk. Break it down chronologically or by sub-topic. Use bullet points or bold text to highlight specific rules, theories, or arguments mentioned in the text. Do not just skim; extract the meat of the content.]

### 🎯 Actionable Outputs & Expected Results
[Extract what the reader is supposed to DO with this information. What is the practical application? What is the expected outcome or impact of applying these rules/concepts? Provide actionable steps.]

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

### 📊 Technical Data & Rules
[Create a clean, aligned Markdown table to summarize strict rules, grammar structures, tool comparisons, or parameters discussed. Example format:
| Rule / Concept | Description | Example / Key Feature |
|----------------|-------------|-----------------------|
If no structured data exists, write: *No technical comparisons in this section.*]

### 💻 Examples & Snippets
[Extract the most impactful examples, sentences, or code snippets provided in the text. Use standard markdown quotes or code blocks and explain them briefly. If no examples exist, write: *No specific examples in this section.*]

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

def generate_html_summary(md_content, file_name, output_html_path):
    import re
    # Strip out the YAML frontmatter for the HTML parsing
    md_content_clean = re.sub(r'---[\s\S]*?---', '', md_content, count=1).strip()
    
    html_template = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Visual Summary: TITLE_PLACEHOLDER</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/marked/9.1.6/marked.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github-dark.min.css">
<script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
<style>
  :root {
    --bg: #0e0e12; --surface: #16161e; --surface2: #1e1e2e; --border: #2a2a3d;
    --accent: #7c6af5; --accent2: #a78bfa; --text: #cdd6f4; --muted: #7f849c;
    --heading: #cba6f7; --green: #a6e3a1; --yellow: #f9e2af; --red: #f38ba8; --blue: #89b4fa; --teal: #94e2d5;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif; font-size: 15px; line-height: 1.7; display: flex; min-height: 100vh; }
  #sidebar { width: 240px; min-width: 240px; background: var(--surface); border-right: 1px solid var(--border); position: fixed; top: 0; left: 0; height: 100vh; overflow-y: auto; padding: 20px 0; z-index: 100; }
  #sidebar h3 { color: var(--accent2); font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase; padding: 0 20px 10px; border-bottom: 1px solid var(--border); margin-bottom: 10px; }
  #sidebar ul { list-style: none; }
  #sidebar li a { display: block; padding: 6px 20px; color: var(--muted); text-decoration: none; font-size: 12.5px; transition: all 0.15s; border-left: 2px solid transparent; }
  #sidebar li a:hover { color: var(--text); background: var(--surface2); border-left-color: var(--accent); }
  #sidebar li a.active { color: var(--accent2); border-left-color: var(--accent); background: rgba(124,106,245,0.08); }
  #main { margin-left: 240px; flex: 1; padding: 40px 56px 80px; max-width: 980px; }
  h1 { color: var(--heading); font-size: 2rem; font-weight: 700; margin-bottom: 20px; line-height: 1.3; }
  h2 { color: var(--accent2); font-size: 1.3rem; font-weight: 700; margin: 48px 0 16px; padding-bottom: 8px; border-bottom: 1px solid var(--border); scroll-margin-top: 24px; }
  h3 { color: var(--blue); font-size: 1.05rem; font-weight: 600; margin: 28px 0 12px; }
  p { margin-bottom: 14px; }
  strong { color: var(--yellow); }
  ul, ol { padding-left: 22px; margin-bottom: 14px; }
  li { margin-bottom: 6px; }
  #exec ul li { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; margin-bottom: 8px; list-style: none; }
  table { width: 100%; border-collapse: collapse; margin: 16px 0 20px; font-size: 13.5px; }
  th { background: var(--surface2); color: var(--accent2); font-weight: 600; padding: 9px 14px; text-align: left; border: 1px solid var(--border); }
  td { padding: 8px 14px; border: 1px solid var(--border); color: var(--text); vertical-align: top; }
  tr:nth-child(even) td { background: rgba(30,30,46,0.4); }
  pre { margin: 16px 0 20px; border-radius: 8px; border: 1px solid var(--border); overflow-x: auto; }
  pre code { font-size: 13px; padding: 16px 18px !important; display: block; background: var(--surface) !important; }
  .mermaid-wrap { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 20px; margin: 16px 0 20px; overflow-x: auto; text-align: center; }
  .section-card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 28px 32px; margin-bottom: 32px; }
  hr { border: none; border-top: 1px solid var(--border); margin: 32px 0; }
  @media (max-width: 900px) { #sidebar { display: none; } #main { margin-left: 0; padding: 24px 20px; } }
</style>
</head>
<body>

<nav id="sidebar">
  <h3>📖 Sections</h3>
  <ul id="toc">
    <li><a href="#exec">Executive Overview</a></li>
  </ul>
</nav>

<main id="main">
  <div id="rendered-content"></div>
</main>

<textarea id="raw-md" style="display:none;">
__REPLACE_MD__
</textarea>

<script>
const rawMd = document.getElementById('raw-md').value;
const mdContent = rawMd;

const parts = mdContent.split(/(?=## \\[Pages )/g);
const execPart = parts[0];
const chunks = parts.slice(1);

let finalHtml = `<div id="exec">${marked.parse(execPart)}</div>`;
chunks.forEach(chunk => {
  finalHtml += `<div class="section-card">${marked.parse(chunk)}</div>`;
});

finalHtml = finalHtml.replace(/<pre><code class="language-mermaid">([\\s\\S]*?)<\\/code><\\/pre>/g, (match, p1) => {
  const unescaped = p1.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
  return `<div class="mermaid-wrap"><div class="mermaid">${unescaped}</div></div>`;
});

document.getElementById('rendered-content').innerHTML = finalHtml;

document.querySelectorAll('pre code').forEach(el => {
  if (!el.parentElement.classList.contains('mermaid')) { hljs.highlightElement(el); }
});

const tocUl = document.getElementById('toc');
document.querySelectorAll('.section-card h2').forEach(h2 => {
  const text = h2.textContent.replace(/[\\[\\]]/g, '');
  const id = text.toLowerCase().replace(/\\s+/g, '-');
  h2.id = id;
  const li = document.createElement('li');
  li.innerHTML = `<a href="#${id}">${text}</a>`;
  tocUl.appendChild(li);
});

mermaid.initialize({
  startOnLoad: false, theme: 'base',
  themeVariables: { darkMode: true, background: '#16161e', primaryColor: '#7c6af5', primaryBorderColor: '#a78bfa', lineColor: '#7f849c', textColor: '#cdd6f4' },
  flowchart: { curve: 'basis', padding: 14 }
});
mermaid.run({ querySelector: '.mermaid' });

const observer = new IntersectionObserver(entries => {
  entries.forEach(e => {
    if (e.isIntersecting) {
      document.querySelectorAll('#toc a').forEach(a => a.classList.remove('active'));
      const link = document.querySelector(`#toc a[href="#${e.target.id}"]`);
      if (link) link.classList.add('active');
    }
  });
}, { threshold: 0.2, rootMargin: '-80px 0px -60% 0px' });
document.querySelectorAll('#exec, .section-card h2').forEach(el => observer.observe(el));
</script>
</body>
</html>
"""
    final_html = html_template.replace("TITLE_PLACEHOLDER", file_name).replace("__REPLACE_MD__", md_content_clean)
    with open(output_html_path, "w", encoding="utf-8") as f:
        f.write(final_html)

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
    
    # Auto-generate Interactive HTML
    output_html_file = output_dir / f"{file_name}_Summary.html"
    generate_html_summary(final_markdown, file_name, output_html_file)
    print(f"Success! Interactive HTML summary saved to '{output_html_file}'")

if __name__ == "__main__":
    main()
