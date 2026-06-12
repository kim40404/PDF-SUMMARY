# 📚 AI PDF Summarizer (Local AI Powered)

This project is an automation tool designed to parse, extract, and summarize large PDF books or documents automatically into a comprehensive, structured, and highly visual markdown summary (complete with Mermaid.js charts and tables).

What makes this project special is that **the entire AI process runs 100% locally and free of charge** on your machine, without requiring internet access, subscriptions, or paid APIs (like OpenAI or Anthropic).

## 🛠️ Technologies Used
- **Ollama**: The core engine used to run the AI model offline on your local computer.
- **Llama 3.1 8B (Meta)**: A highly capable open-source AI model responsible for reading long contexts, generating intelligent outputs, and strictly adhering to formatting instructions.
- **Python**: The primary programming language powering the workflow.
- **PDFPlumber**: A robust extractor used to pull text from PDF pages with high accuracy (ignoring blank or purely image-based pages).
- **Mermaid.js & Markdown**: Syntaxes generated dynamically by the AI to render neat architectural flowcharts and comparison tables.

## 🚀 Key Features
1. **Auto-Chunking**: Intelligently splits thick books (e.g., 384 pages) into smaller chunks (default is 15 pages per chunk). This ensures the local AI does not run out of context memory and can analyze every detail without missing anything.
2. **Strict Visual Templating**: The AI is strictly prompted to always produce a uniform output format for each chapter, which includes:
   - 📖 **Core Concepts**: Narrative explanations of main ideas.
   - 🏗️ **Architecture & Workflows**: Generation of Mermaid.js flowchart codes with solid syntax.
   - 📊 **Technical Tools**: Creation of Markdown-style technical comparison tables.
   - 💻 **Code Patterns**: Extraction of relevant code blocks.
   - 💡 **Key Insights**: Bullet points of crucial conclusions.
3. **Meta-Summarization (Two-Pass System)**: The script processes the document twice. After detailing each chapter section (Pass 1), the AI reviews these summaries (Pass 2) to generate an **Executive Overview** and the **Top 5 Takeaways** for the cover page of the final document.

## 📄 PDF File Requirements
To ensure the summarizer works perfectly, your PDF file must meet the following criteria:
- **Text-Based (Not Scanned Images)**: The PDF must contain selectable/highlightable text. If your PDF is a scanned book or purely images without an OCR (Optical Character Recognition) text layer, the `pdfplumber` library will not be able to read the text.
- **No Password Protection**: The PDF file must be unlocked and not require a password to open.
- **Language**: The tool can process PDFs in any language understood by Llama 3.1 (English, Indonesian, etc.), though the generated template headers (e.g., "Core Concepts") will remain in English to maintain structural consistency.

## ⚙️ Prerequisites & Installation

### 1. Local AI Setup
1. Download and install **[Ollama](https://ollama.com/)** on your PC/Laptop.
2. Open your terminal (Command Prompt/PowerShell) and download the LLM model:
   ```bash
   ollama pull llama3.1
   ```
   *(Ensure the Ollama application is running in the background before proceeding).*

### 2. Python Environment Setup
Ensure your terminal is located inside this project directory (`pdf-summarizer`), then install all required Python libraries:
```bash
pip install -r requirements.txt
```

## 💻 How to Use
**Step 1: Place Your PDF File**
You can place the PDF file you want to summarize directly inside this project folder (`pdf-summarizer`), or anywhere on your computer as long as you know the full path.

**Step 2: Run the Script**
Run the script directly in your terminal by pointing it to your PDF file:

```bash
# If the PDF is in the same folder:
python summarize.py --pdf "your_book_name.pdf" --chunk-size 15 --model "llama3.1"

# If the PDF is in another folder (use full path):
python summarize.py --pdf "C:\path\to\your\document.pdf" --chunk-size 15 --model "llama3.1"
```
*(You can adjust `--chunk-size` depending on your PC's RAM/VRAM capacity. 15 pages is the safe default for an 8B model).*

Once the process is complete, the final result will be neatly saved into the `output/summary.md` file. You can preview this file using any Markdown Viewer (like VS Code or GitHub) to see the interactive charts and tables.

---
*Created to make it easier for AI Engineers and researchers to dissect complex technical literature for free, privately, and visually.*
