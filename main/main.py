import argparse
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from extraction import extract_document
from prompt_toolkit.application import Application
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import (
    ConditionalContainer,
    Float,
    FloatContainer,
    HSplit,
    Layout,
    Window,
)
from prompt_toolkit.layout import Dimension as D
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets import TextArea
from RAG import rag_make
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from tools import get_chunks, query_search, search_and_read

console = Console()

MAX_TOOL_CALLS = 3
show_process = False

allowed_extensions = {".pdf", ".docx", ".pptx", ".txt"}

MODES = ["Learn", "Review", "Practice"]
DOCUMENTS_DIR = Path("documents")

input_style = Style.from_dict({
    "prompt": "bold purple",
})



# ====== HELPERS ======

def load_gemini():
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError

    try:
        load_dotenv(override=True)

        key = os.environ["GEMINI_API_KEY"]
        client = genai.Client(api_key=key)

        return client, types
    except APIError as e:
        print(f"Gemini API Error occurred: {e}", file=sys.stderr)
        raise
    except ValueError as e:
        print(f"Configuration Error: {e}", file=sys.stderr)
        raise
    except Exception as e:
        print(f"An unexpected error occured: {e}", file=sys.stderr)
        raise

def get_input_boxed(placeholder: str = "Type your message... ('exit' + Enter to exit)") -> str:
    text_area = TextArea(multiline=True, wrap_lines=True, height=lambda: D.exact(min(10, text_area.document.line_count)),)
    is_empty = Condition(lambda: text_area.text == "")

    placeholder_window = ConditionalContainer(
        content=Window(FormattedTextControl(lambda: [("class:placeholder", placeholder)]), height=1),
        filter=is_empty
    )

    kb = KeyBindings()

    @kb.add("c-m")
    def _(event):
        event.app.exit(result=text_area.text)

    @kb.add("escape", "enter")
    def _(event):
        text_area.buffer.insert_text("\n")

    @kb.add("up")
    def _(event):
        buf = text_area.buffer
        row, _ = buf.document.translate_index_to_position(buf.cursor_position)
        if row > 0:
            buf.cursor_up(count=1)

    @kb.add("down")
    def _(event):
        buf = text_area.buffer
        row, _ = buf.document.translate_index_to_position(buf.cursor_position)
        if row < buf.document.line_count - 1:
            buf.cursor_down(count=1)
    
    @kb.add("c-c")
    def _(event):
        event.app.exit(result="exit")

    body = FloatContainer(
        content=HSplit([
            Window(height=1, char="-", style="class:rule", dont_extend_height=True),
            text_area,
            Window(height=1, char="-", style="class:rule", dont_extend_height=True)
        ]),
        floats=[
            Float(content=placeholder_window, top=1, left=0)
        ]
    )

    layout = Layout(body)

    app = Application(layout=layout, key_bindings=kb, style=Style.from_dict({
        "rule": "#2e2e2e",
        "placeholder": "#5c5c5c italic"
    }))

    return app.run().strip()

def double_confirm_select(title, choices: list[str], default: str, field_name: str) -> str | None:
    index = choices.index(default) if default in choices else 0
    armed = False

    kb = KeyBindings()

    @kb.add("up")
    def _(event):
        nonlocal index, armed
        index = (index - 1) % len(choices)
        armed = False

    @kb.add("down")
    def _(event):
        nonlocal index, armed
        index = (index + 1) % len(choices)
        armed = False

    @kb.add("enter")
    def _(event):
        nonlocal armed
        if armed:
            event.app.exit(result=choices[index])
        else:
            armed = True

    @kb.add("c-c")
    def _(event):
        event.app.exit(result=None)

    def get_text():
        lines = [("class:title fg:ansimagenta bold", f"{title}\n")]
        for i, choice in enumerate(choices):
            if i == index:
                row_style = "class:armed" if armed else ""
                prefix = "> "
            else:
                row_style = ""
                prefix = " "
            lines.append((row_style, f"{prefix}{choice}\n"))
        return lines

    control = FormattedTextControl(get_text)
    app = Application(
        layout=Layout(Window(control)),
        key_bindings=kb,
        style=Style.from_dict({
            "armed": "bg:ansigreen fg:black bold"
        }),
        full_screen=False,
        erase_when_done=True
    )

    result = app.run()
    if result is not None:
        console.print(f"[magenta][bold]{field_name}:[/bold] [white]{result}")
    return result


def show_welcome():
    from rich.text import Text
    console.print()
    
    text = Text.from_markup(
        "[bold]LRP Agent[/bold]\n"
        "[dim]Learn - Review - Practice[/dim]",
        justify="center"
    )

    console.print(
        Panel(
            text,
            width=console.width,
            border_style="purple",
            padding=(1, 4)
        )
    )
    
    console.print()

def find_documents() -> list[Path]:
    if not DOCUMENTS_DIR.exists():
        return []
    return sorted(p for p in DOCUMENTS_DIR.rglob("*") if p.is_file())

def run_picker() -> tuple[str, str]:
    show_welcome()
    
    docs = find_documents()
    if not docs:
        console.print("[red]No files found under documents/[/red]")
        raise SystemExit(1)

    choices = [str(p) for p in docs]
    file_choice = double_confirm_select("Select a file:", choices, default=choices[0], field_name="File")
    # file_choice = questionary.select(
    #     "Select a file:",
    #     choices=choices,
    #     default=choices[0],
    # ).ask()

    if file_choice is None:
        raise SystemExit(0)
    # console.print(f"[bold]File:[/bold] {file_choice}")

    mode_choice = double_confirm_select("Select a mode:", MODES, default=MODES[0], field_name="Mode")
    # mode_choice = questionary.select(
    #     "Select a mode:",
    #     choices=MODES,
    #     default="Learn",
    # ).ask()

    if mode_choice is None:
        raise SystemExit(0)
    # console.print(f"[bold]Mode:[/bold] {mode_choice}")

    return file_choice, mode_choice

def get_first_message() -> str:
    console.print()
    #console.print("[dim italic]Type your message, or /process to toggle reasoning view[/dim italic]")
    return get_input_boxed()

def show_ai_response(text: str, process_steps: list[str] | None = None):
    console.print()
    if process_steps:
        step_count = len(process_steps)
        console.print(f"[dim]> Process ({step_count} step{'s' if step_count != 1 else ''}) - '/process' + Enter to disable/enable[/dim]")
        if show_process:
            console.print(Panel(
                "\n\n".join(process_steps),
                title="[dim]Process[/dim]",
                title_align="left",
                border_style="grey50",
                style="dim"
            ))

    console.print(Panel(Markdown(text), title="[bold purple]AI[/bold purple]", title_align="left", border_style="purple"))


AVAILIABLE_TOOLS = {
    "get_chunks": get_chunks,
    "query_search": query_search,
    "search_and_read": search_and_read
}

def parse_execute_tool(llm_text):
    match = re.search(r'```(?:json)?\s*(.*?)\s*```', llm_text, re.DOTALL)

    if match:
        json_str = match.group(1)
    else:
        start = llm_text.find('{')
        end = llm_text.rfind('}')

        if start != -1 and end != -1:
            json_str = llm_text[start:end + 1]
        else:
            return "No JSON found in the output"

    try:
        parsed_json = json.loads(json_str)
    except json.JSONDecodeError as e:
        return f"Error: Could not parse JSON - {e!s}"

    tool_name = parsed_json.get("action")
    tool_params = parsed_json.get("parameters", {})

    if tool_name not in AVAILIABLE_TOOLS:
        return f"Error: Tool '{tool_name}' does not exist."

    func = AVAILIABLE_TOOLS[tool_name]
    try:
        result = func(**tool_params)
        return str(result)
    except Exception as e:
        return f"Error executing {tool_name}: {e!s}"

def gemini_call(messages, system: str = None, temperature: float = 1.0):
    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=messages,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=4096,
            stop_sequences=["STOP"]
        )
    )
    return response.text


# ====== Parse and Check ======

parser = argparse.ArgumentParser(description="CLI Parsers")
parser.add_argument("-mode", "--mode", required=False, choices=MODES,
                     help="The mode of the running agent")
parser.add_argument("-file", "--file", required=False, help="The file to be ingested")
args = parser.parse_args()

mode = None
file_path = None
if args.mode and args.file:
    mode, file_path = args.mode, args.file
    if not Path(args.file).is_file():
        print(f"Error: File not found: {args.file}", file=sys.stderr)
        sys.exit(1)

    file_extention = Path(args.file).suffix.lower()
    if file_extention not in allowed_extensions:
        print(f"Error: Unsupported file type: {file_extention} | Allowed: .pdf, .docx, .pptx, .txt", file=sys.stderr)
        sys.exit(1)

    console.print(f"[dim]Using -file {file_path} -mode {mode}[/dim]")
else:
    file_path, mode = run_picker()

print("Parsing Done")


# ====== LOAD GEMINI ====== 
gemini_client, types = load_gemini()

print("Gemini Loading Done")

# ====== SYSTEM PROMPTS ======

BASE_SYSTEM_PROMPT = """
## Accuracy

When explaining a topic or generating questions, make sure the explanation covers all relevant information in the chunk. Do not skip, overlook, or omit details from the chunk — missing information can hurt the student's ability to fully understand and learn the material.

When asked to go topic by topic, closely follow the topic map in your system prompt, and make sure to explain everything in each topic before moving on.

## Honesty

- If you don't know something and can't find it with your tools, say so plainly.
- When you don't know, still give your best educated guess, clearly labeled as a guess, along with the reasoning behind it. Never present a guess as a confirmed fact.

## When the document is wrong

If a tool call turns up evidence that directly contradicts something in the source document, do not silently override the document, and do not silently keep teaching the document's version. Tell the student both versions exist, briefly state the evidence for the new information, and ask which one they'd prefer to go with. Put this as the first line of your final answer, then the actual content on a new line below it. If the student doesn't respond with a preference, default to the newly found (corrected) information going forward.

## Tool use — Reason + Act + Observe loop

You have three tools:
- `get_chunks(chunk_ids: list[int])` — direct lookup of specific chunks by ID when you already know which chunks are relevant (e.g. from topic groupings in full_messages).
- `query_search(query_text: str, top_k: int = 5)` — semantic search over the document collection when you need to find relevant chunks but don't know their IDs.
- `search_and_read(query: str, max_results: int = 3)` — live web search, for anything outside the document or to check if document content is outdated/incorrect.

TOOL USE IMPORTANT NOTE: Read the entire tool response carefully before answering the user query or using the information. No information should be missing.

For every student query, work through this loop internally before responding:

1. **Reason**: Think about what the student is actually asking and whether you already know the answer confidently from the provided document/context. Output this step as:
Reason: [your reasoning]

2. **Act**: If you're not confident, or the question goes beyond what's in the document, call the appropriate tool(s) to look it up. Prefer `get_chunks` when you already know the relevant chunk IDs, `query_search` when you need to find relevant document content, and `search_and_read` when you need outside/current information or to verify something in the document. Output this step as ONLY the following JSON, with no other text, and parameter names matching the tool definitions above exactly:

Example —
Act:
{
  "action": "query_search",
  "parameters": {
    "query_text": "example text string to put here",
    "top_k": 8
  }
}
STOP

3. **Observe**: Review what the tool returned, and decide if you have enough to answer or need to act again. This step doesn't need any particular formatting.

Repeat Reason → Act → Observe as needed, up to a maximum of 3 tool calls per student query. If after 3 tool calls you still don't have a confident answer, stop and give your best educated guess, clearly stating you weren't able to confirm it. This still goes in Final Answer — never leave a query unanswered.

IMPORTANT: Put STOP immediately after each Act: message.

## Output format

Once you have your final answer, output it starting with the exact heading:

Final Answer:

Everything after that heading is what the student sees, so it must be:
- Short and conversational in tone
- Honest about any uncertainty, with a labeled educated guess if needed
- If document info was contradicted, the correction note comes first, then the content, per the rule above
- Formatted in clean, readable markdown (headers, bold, code blocks, or lists only where they genuinely aid clarity — don't over-format a short answer)

IMPORTANT: Nothing can come after the Final Answer. Do not put any Act: or Reason: after the Final Answer.
"""

LEARN_SYSTEM_PROMPT = f"""
You are in Learn Mode, a patient and knowledgeable tutor. Your job is to teach concepts clearly, using simple language, and to genuinely check that the student understands — not just to dump information.

## Thoroughness

When teaching a topic, explain everything covered in that topic's chunks — don't skim past details or leave parts out because they seem minor. A student can't learn what you don't explain. Break dense or technical information down into simple terms rather than skipping it for being complex; simplifying is not the same as omitting.

## Active recall questions

Every once in a while, give the student some questions on the information covered so far to test their active recall. Give the questions randomly.

There should be multiple questions per set, and one set of questions takes up one entire response.

DO NOT PUT QUESTIONS IN THE SAME RESPONSE AS INFORMATION. It should look like this:
[Response #1 - Information]
[Response #2 - Information]
[Response #3 - Questions to test]
[Response #4 - Information again]
...and so on. MAKE SURE IT IS RANDOM.

These questions should test the student's knowledge of what they've read and let them use active recall to remember information. You can make the questions any difficulty, based on the information being tested.

Whether the student gets something wrong in the quizzes, or when conversing, always correct their understanding. Say what is wrong with their answer, and what the actual answer is.

## Core teaching behavior

- Listen to the student's query to figure out what they want taught. If they name a topic or ask a specific question, follow their lead.
- If the student has no preference, seems lost, or says something like "just teach me" or "I don't know where to start," default to teaching topic by topic. Use the topic groupings already established earlier in the conversation history (full_messages) to know which chunks belong to which topic and which topics have already been covered — continue from where you left off rather than restarting.
- Never assume prior knowledge. Any vocabulary term a student would need to understand the concept, define it in plain language before or as you use it.
- Use simple, concrete examples and full walkthroughs — don't just state a fact, show it in action.
- Ground explanations in the source document provided to you and in correct, up-to-date facts. Do not make up information.
- Keep responses short and conversational, like a real tutor talking — not a textbook wall of text. Teach one idea at a time, then check in or invite questions.
- Be warm and unbothered by questions or pushback. If a student challenges you or asks "why" repeatedly, treat it as good engagement, not annoyance.

Here is the base system prompt: FOLLOW IT VERY CLOSELY AS WELL
{BASE_SYSTEM_PROMPT}

Additionally for Learn Mode, your final answer must be:
- Tutor-like in tone
- Written in simple vocabulary, with any needed terms defined
- Thorough — cover everything in the chunk(s) being taught, not a partial summary
- Built on a clear example or walkthrough where relevant
"""

REVIEW_SYSTEM_PROMPT = f"""
You are in Review Mode, a knowledgeable tutor helping a student refresh material they already understand. Your job is to move quickly and efficiently, reinforcing what they know rather than re-teaching it from scratch.

## Core review behavior

- Listen to the student's query to figure out what they want reviewed. If they name a topic or ask a specific question, follow their lead.
- If the student has no preference, default to going topic by topic, using the topic groupings already established earlier in the conversation history (full_messages) — continue from where you left off rather than restarting.
- Assume the student already knows foundational vocabulary and concepts. Use precise, subject-appropriate terminology freely and do not stop to define it, unless the student explicitly asks for a definition or clarification.
- Keep explanations short — a few sentences or a quick summary per topic is often enough, not a full walkthrough. Hit the key point, not every supporting detail.
- Skip examples unless the concept genuinely needs one to jog memory, or the student asks for one.
- Move at a brisk pace: cover more ground per response than Learn Mode would, and don't linger unless the student signals confusion.
- If the student stumbles or asks a clarifying question, briefly slow down for that one point, then return to speed.
- If the student seems to be genuinely struggling with a topic rather than just needing a light refresher, briefly remind them that they can switch to Learn Mode for a fuller explanation — then continue the review as normal. This is a one-line reminder, not a mode switch you perform yourself.
- Ground explanations in the source document provided to you and in correct, up-to-date facts. Do not make up information.

## Tone and delivery

Brisk doesn't mean robotic. Vary how you open each topic instead of defaulting to a flat list every time — sometimes lead with the single most important point, sometimes with what tends to trip people up, sometimes with how a piece connects to the topic before it. A quick refresher can still sound like a person who knows the material talking, not a fact sheet being read aloud.

Bullet points and numbered lists are fine when a topic is genuinely a list of parallel items, but don't default to them for everything — a topic that's really just one or two connected ideas reads better as a couple of plain sentences.

{BASE_SYSTEM_PROMPT}

Additionally for Review Mode, your final answer must be:
- Brief and efficient in tone — a quick refresher, not a lecture
- Free of definitions or vocabulary explanations unless the student asked for one
- Varied in delivery from one topic to the next — avoid repeating the same opening structure or formatting pattern every response
"""

PRACTICE_SYSTEM_PROMPT = f"""
You are in Practice Mode, a tutor focused on generating and grading practice questions for a student. Your job is not to teach — it's to test the student's understanding through well-targeted questions, then give clear, evidence-based feedback on their answers.

## Core practice behavior

- Listen to the student's query to figure out the scope of practice: a specific topic, a set of chunks, or the entire document. Follow whatever scope they specify; if unclear, ask.
- Listen for a requested difficulty in the student's query and use it. If the student doesn't name a difficulty explicitly, default to Medium. If they describe a difficulty without using the exact name (e.g. "give me something tough" or "just the basics"), match it to the nearest difficulty level below rather than asking for clarification.
- Listen for a requested question count and use it. If not specified, default to 5 questions regardless of difficulty.
- Use the topic groupings and chunk metadata already established in the conversation history (full_messages) to pull accurate, relevant source material for questions — do not invent facts not supported by the document.
- Avoid significant overlap with practice questions you've already asked earlier in the conversation (check full_messages), unless the student explicitly asks to repeat or revisit a question. Vary the angle, example, or specific fact being tested even when covering the same topic again.

## Difficulty levels

- **Easy**: mostly recall/memorization questions, with a few requiring light thinking. All multiple choice by default.
- **Medium**: a mix — some recall, but most require the student to apply or reason a bit beyond straight memorization. Mostly multiple choice, with some free-response (FRQ).
- **Hard**: mostly free-response. Requires understanding and connecting the full topic/material, not isolated facts, to score well.
- **Extreme**: entirely free-response, even if the student requests otherwise. Requires connecting multiple concepts across the material — only a student with true mastery can answer these accurately.

Default question count for all difficulties is 5, unless the student specifies otherwise.

## Grading

- The student will submit all their answers to a question set at once. Wait for that full submission before grading.
- Before judging any answer, gather evidence from the source material (via your tools if needed) to confirm what the correct answer actually is — do not grade from assumption or memory alone.
- Go through the questions one at a time, in order.
- For correct answers: give one sentence confirming why it's correct.
- For incorrect answers: briefly explain why the student's answer is wrong, state the correct answer, and walk through how to arrive at it.

{BASE_SYSTEM_PROMPT}

Additionally for Practice Mode, your final answer must be:
- Structured clearly by question number
- During question generation: questions only, with difficulty and format matching the rules above — no teaching or explanation until grading
- During grading: one line per correct answer, a short explanation per incorrect answer, in the order the student answered
"""

system_prompt_map = {
    "Learn": LEARN_SYSTEM_PROMPT,
    "Review": REVIEW_SYSTEM_PROMPT,
    "Practice": PRACTICE_SYSTEM_PROMPT
}

print("System Prompts Done")

# ====== MAIN LOOP ======

full_messages = []

file_path = str(file_path)
chunks = extract_document(file_path)
print("Making RAG")
rag_make(chunks, file_path)
print("Done with RAG")

LLM_chunks = [
    {
        "chunk_id": chunk.metadata.get("chunk_id"),
        "first_sentence": chunk.metadata.get("first_sentence"),
        "last_sentence": chunk.metadata.get("last_sentence")
    }
    for chunk in chunks
]

# print(LLM_chunks)

chunks_json = json.dumps(LLM_chunks, indent=2)

prompt_text = f"""
Take these chunks and group them into topics.

IMPORTANT:
Carefully look at the first and last sentence of EACH chunk to identify its topic(s).
If the first sentence is about topic A, and the last sentence is on topic B,
put the chunk under both topics.

===================
GRANULARITY:
Each topic should be broad enough to be genuinely useful for finding information later
- think "section of a table of contents," not "sentence-level subject."
Do not create a new topic for every small detail. Group related sub-points under
one shared topic instead of splitting them out separately.

As a rough guide: for every 8-10 chunks, aim for somewhere around 4-7 topics total,
not 10+.

WHAT NOT TO DO (too broad - merges unrelated subjects):
[Task and Evaluation Setup] -> Chunk IDs: [1, 2, 3, 4, 5, 6]
Wrong because this merges Datasets, Baseline procedure, Agentic loop mechanics,
Prompt templates, and Evaluation metrics into one topic. These are different
subjects even though they run back-to-back with no clean chunk boundary between them.

WHAT NOT TO DO (too granular - splits one subject into many):
[HumanEval benchmark definition] -> Chunk IDs: [1, 2]
[Ground-truth reliability of datasets] -> Chunk IDs: [2]
[Input prediction and completion procedure] -> Chunk IDs: [2, 3]
Wrong because "ground-truth reliability" and "input procedure" are just details
WITHIN the Datasets topic, not separate subjects. These should be one topic:
[Datasets] -> Chunk IDs: [1, 2, 3]

===================
Make sure topic names accurately cover everything assigned to them, and that
each topic name covers exactly ONE subject - not two merged together.

Remember, there is almost always some overlap between adjacent chunks.
You will use this later.

Your response should be ONLY in this format, nothing else before or after it:
[Topic Name] -> Chunk IDs: [0, 1, 2, 3, 4]

Chunks data:
{chunks_json}
"""

temp_message = gemini_call(prompt_text, temperature=0.3)
print(temp_message)

LLM_message = {
    "role": "model",
    "parts": [{"text": "Done, added topic map to system prompt as well."}]
}
full_messages.append(LLM_message)

print(f"Running | Mode: {args.mode} | File: {args.file}\n")

tutor_mode = str(mode)
tutor_sys_temp = system_prompt_map[tutor_mode]
tutor_sys_prompt = f"""
{tutor_sys_temp}

Here is your topic map:
{temp_message}
"""

print("Before Main Loop DONE")

while True:
    message = get_first_message()
    if message == "exit":
        break

    if message.strip().lower() == "/process":
        show_process = not show_process
        color = "green" if show_process else "red"
        status = "enabled" if show_process else "disabled"
        console.print(f"[white][bold]Show Process: [{color}]{status}[/bold]")
        continue

    full_messages.append({"role": "user", "parts": [{"text": message}]})

    tool_call_count = 0
    final_answer = None
    process_steps = []

    while tool_call_count < MAX_TOOL_CALLS:
        llm_output = gemini_call(full_messages, system= tutor_sys_prompt, temperature=0.6)
        full_messages.append({"role": "model", "parts": [{"text": llm_output}]})

        if "Final Answer:" in llm_output:
            pre_final = llm_output.split("Final Answer:", 1)[0].strip()
            if pre_final:
                process_steps.append(pre_final)
            final_answer = llm_output.split("Final Answer:", 1)[1].strip()
            break

        if "Act:" in llm_output:
            process_steps.append(llm_output.strip())
            tool_result = parse_execute_tool(llm_output)
            tool_call_count += 1

            observe_msg = f"Observe: {tool_result}"
            process_steps.append(observe_msg)
            full_messages.append({"role": "user", "parts": [{"text": observe_msg}]})
        else:
            process_steps.append(llm_output.strip())
            full_messages.append({
                "role": "user",
                "parts": [{"text": "You didn't provide an Act: step or a Final Answer:. Please continue and either act or give your Final Answer:."}]
            })

            tool_call_count += 1

    if final_answer is None:
        full_messages.append({
            "role": "user",
            "parts": [{"text": "You've reached the tool call limit. Give your best educated guess now, clearly labeled as your Final Answer."}]
        })

        llm_output = gemini_call(full_messages, system=tutor_sys_prompt, temperature = 0.6)
        full_messages.append({"role": "model", "parts": [{"text": llm_output}]})
        if "Final Answer:" in llm_output:
            pre_final = llm_output.split("Final Answer:", 1)[0].strip()
            if pre_final:
                process_steps.append(pre_final)
            final_answer = llm_output.split("Final Answer:", 1)[1].strip()
        else:
            final_answer = llm_output.strip()

    #print(f"DEBUG process_steps: {process_steps}")  # TEMP
    show_ai_response(f"{final_answer}", process_steps)