# LRP Agent

**Learn - Review - Practice**

A command-line study companion that turns your own documents — PDFs, Word docs, PowerPoint slides, or plain text — into an interactive tutor. Drop in your lecture notes or textbook chapter, pick a mode, and start learning.

[Report a bug or request a feature](https://github.com/rishdass6/LRP-Agent/issues)

---

## Highlights

- 📚 **Works with what you already have** — PDF, DOCX, PPTX, and TXT, no reformatting needed
- 🧠 **Three modes for three moments** — *Learn* when you're new to it, *Review* when you just need a refresher, *Practice* when you want to test yourself
- 🔍 **Actually grounded in your document** — answers are pulled from your file via retrieval search, not guessed from thin air
- 🌐 **Knows when to check the real world** — can search the web to verify or update anything that's outdated
- ⚡ **Free to run** — built on the free tier of the Gemini API, no subscription required
- 💻 **Lives in your terminal** — lightweight, scriptable, no bloated app to install

## Overview

LRP Agent is a CLI tool that reads a document you give it, breaks it into meaningful chunks, and uses that content to power an AI tutor. Under the hood, it extracts and cleans text from your file, groups it into a topic map, and stores it in a local vector database so the tutor can pull up exactly the right passage when it needs to answer a question or explain a concept — instead of relying purely on memory.

You interact with it through three modes. **Learn** mode teaches concepts from scratch, defining terms and walking through examples, and occasionally checks your understanding with recall questions. **Review** mode assumes you already know the material and moves fast, hitting the key points without over-explaining. **Practice** mode generates and grades questions at a difficulty you choose, then gives you clear, evidence-based feedback on what you got right or wrong. Everything runs locally except the LLM calls themselves, which use a free Gemini API key you provide.

## Is this for you?

- **Does this solve my problem?** If you're a student (or just a curious learner) who has course material — slides, a textbook chapter, notes — and wants an interactive way to study it instead of just re-reading it, yes.
- **Can I use this code?** Yes — clone it, run it, modify it. See [Usage](#usage) below to get started in a few minutes.
- **How can I learn more?** Keep reading, or open an issue on GitHub with questions.

## Usage

### 1. Prerequisites

You'll need **Python** installed, and a terminal to run commands in — your regular terminal (Terminal.app, PowerShell, bash, etc.) works fine, no special IDE required, though any IDE with an integrated terminal (VS Code, PyCharm) works just as well.

### 2. Get the code

Create a folder for the project wherever you'd like it on your computer, then clone the repo into it:

```bash
git clone https://github.com/rishdass6/LRP-Agent.git
cd LRP-Agent
```

### 3. (Recommended) Create a virtual environment

Not required, but keeps this project's packages separate from the rest of your system.

```bash
python -m venv venv
```

Activate it:

```bash
# macOS / Linux
source venv/bin/activate

# Windows (PowerShell)
venv\Scripts\Activate.ps1
```

### 4. Add your Gemini API key

LRP Agent uses Google's Gemini API on the **free tier**. Open the `.env` file in the project root and add your key:

```
GEMINI_API_KEY=your-key-here
```

> Don't have a key yet? [Get one free from Google AI Studio](https://aistudio.google.com/apikey) — takes under a minute.

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

This will take a few minutes the first time. After that, startup is fast (well under 10 seconds) on every future run.

### 6. Download the NLTK sentence tokenizer

LRP Agent uses NLTK to split document text into sentences, which requires a one-time data download:

```bash
# macOS / Linux
python -m nltk.downloader punkt_tab

# Windows (PowerShell)
python -m nltk.downloader punkt_tab
```

### 7. Add your documents

Drop any file you want to study into the `documents/` folder in the project root. Keeping everything there gives you one clean, organized place to pick from when you launch the tool.

### 8. Run it

From the project root:

```bash
python main/main.py
```

The CLI will boot up and walk you through picking a file and a mode. From there, just start typing.

**Prefer to skip the picker?** Pass the file and mode directly:

```bash
python main/main.py --file documents/my_notes.pdf --mode Learn
```

### Running tests

```bash
python -m pytest tests/[name_of_test_file].py -v
```

## Author

Built by **Rish Dass**.

I made this tool for students who are struggling to learn material on their own, or who just want to study smarter and step up their game. LRP Agent is my attempt at solving both — a study partner that actually knows your material and adapts to how you want to use it.

Questions, ideas, or feedback? [Open an issue](https://github.com/rishdass6/LRP-Agent/issues) — I'd love to hear it.