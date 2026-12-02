from io import BytesIO
from pathlib import Path
from gtts import gTTS
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="Human Voice Assistant", layout="centered")

# Read API key from Streamlit Secrets (.streamlit/secrets.toml locally, or Cloud Secrets)
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

BASE_DIR = Path(__file__).parent
ASSETS = {
    "idle": BASE_DIR / "assets" / "idle.png",
    "listening": BASE_DIR / "assets" / "listening.png",
    "working": BASE_DIR / "assets" / "working.png",
    "speaking": BASE_DIR / "assets" / "speaking.png",
}

# ==========================================
# 1. ACTION TOOLS ("DO WHATEVER YOU WANT")
# Add your own Python functions here and register them in TOOL_MAP + tools=[...]
# ==========================================
def add_task(task: str, priority: str = "normal") -> str:
    """Add a new task or reminder to the user's task list."""
    st.session_state.tasks.append({"task": task, "priority": priority})
    return f"Added task '{task}' with {priority} priority."

def list_tasks() -> str:
    """List all tasks currently saved for the user."""
    if not st.session_state.tasks:
        return "There are no tasks in the list."
    return "; ".join(
        f"{i + 1}: {item['task']} ({item['priority']})"
        for i, item in enumerate(st.session_state.tasks)
    )

def remove_task(task_number: int) -> str:
    """Remove a task by its 1-based number."""
    idx = task_number - 1
    if 0 <= idx < len(st.session_state.tasks):
        removed = st.session_state.tasks.pop(idx)
        return f"Removed task {task_number}: '{removed['task']}'."
    return f"Task number {task_number} was not found."

TOOL_MAP = {
    "add_task": add_task,
    "list_tasks": list_tasks,
    "remove_task": remove_task,
}
TOOLS_LIST = [add_task, list_tasks, remove_task]

SYSTEM_INSTRUCTION = """
You are a warm, natural, human-like personal assistant speaking face-to-face.
Listen to the user's voice command (and optional camera image).
If the user asks to add, view, or remove tasks, call the matching tool.
Keep your final reply conversational, natural, and concise—suitable for being spoken aloud.
Avoid markdown symbols, bullet points, or emojis in your spoken reply.
"""

def text_to_mp3(text: str) -> bytes:
    """Convert short assistant reply into MP3 audio bytes."""
    buf = BytesIO()
    gTTS(text=text[:600], lang="en").write_to_fp(buf)
    buf.seek(0)
    return buf.read()

# ==========================================
# 2. SESSION STATE
# ==========================================
st.session_state.setdefault("messages", [])
st.session_state.setdefault("tasks", [])
st.session_state.setdefault("avatar_state", "idle")
st.session_state.setdefault("last_input_sig", None)
st.session_state.setdefault("last_reply_mp3", None)

# ==========================================
# 3. SIDEBAR CONTROLS & LIVE STATE
# ==========================================
with st.sidebar:
    st.header("Controls")
    enable_voice_reply = st.toggle("Speak replies out loud", value=True)
    enable_camera = st.toggle("Enable camera vision", value=False)

    st.divider()
    st.subheader("Task List")
    if st.session_state.tasks:
        for i, t in enumerate(st.session_state.tasks, start=1):
            st.write(f"**{i}.** {t['task']} — *{t['priority']}*")
    else:
        st.caption("No tasks yet. Try saying: 'Add buy groceries high priority.'")

    if st.button("Reset to Idle"):
        st.session_state.avatar_state = "idle"
        st.rerun()

# ==========================================
# 4. HUMAN-LIKE VISUAL INTERFACE
# ==========================================
st.title("Your Personal Voice Assistant")

col_avatar, col_camera = st.columns(2)

with col_avatar:
    state = st.session_state.avatar_state
    img_file = ASSETS.get(state)
    if img_file and img_file.exists():
        st.image(str(img_file), caption=f"State: {state.upper()}", use_container_width=False)
    else:
        st.info(f"Visual State: **{state.upper()}**\n\nUpload `assets/{state}.png` to show your character.")

with col_camera:
    cam_image = st.camera_input("Show something on camera") if enable_camera else None

# Play spoken audio response
if enable_voice_reply and st.session_state.last_reply_mp3:
    st.audio(st.session_state.last_reply_mp3, format="audio/mp3", autoplay=True)

# ==========================================
# 5. VOICE COMMAND INPUT & TOOL EXECUTION
# ==========================================
voice_cmd = st.audio_input("Record your voice command")

if voice_cmd is not None:
    audio_bytes = voice_cmd.getvalue()
    cam_bytes = cam_image.getvalue() if cam_image is not None else b""
    sig = hash((audio_bytes, cam_bytes))

    if sig != st.session_state.last_input_sig:
        st.session_state.last_input_sig = sig
        st.session_state.avatar_state = "working"

        content_parts = [
            types.Part.from_bytes(
                data=audio_bytes,
                mime_type=voice_cmd.type or "audio/wav",
            ),
            "Understand my voice command, call tools if needed, and reply naturally.",
        ]
        if cam_bytes:
            content_parts.append(
                types.Part.from_bytes(data=cam_bytes, mime_type="image/jpeg")
            )

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=content_parts,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=TOOLS_LIST,
            ),
        )

        if response.function_calls:
            tool_outputs = []
            for call in response.function_calls:
                func = TOOL_MAP.get(call.name)
                if func:
                    args = dict(call.args) if call.args else {}
                    tool_outputs.append(func(**args))
                else:
                    tool_outputs.append(f"Tool {call.name} not found.")

            followup = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    types.Part.from_bytes(
                        data=audio_bytes,
                        mime_type=voice_cmd.type or "audio/wav",
                    ),
                    f"Executed tools: {' | '.join(tool_outputs)}. Confirm naturally in 1-2 short sentences.",
                ],
                config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION),
            )
            reply_text = (followup.text or "Done.").strip()
        else:
            reply_text = (response.text or "I didn't catch that.").strip()

        if enable_voice_reply:
            st.session_state.last_reply_mp3 = text_to_mp3(reply_text)

        st.session_state.avatar_state = "speaking"
        st.session_state.messages.append({"role": "user", "content": "[Voice Command]"})
        st.session_state.messages.append({"role": "assistant", "content": reply_text})
        st.rerun()

# ==========================================
# 6. CONVERSATION TRANSCRIPT
# ==========================================
for msg in st.session_state.messages[-8:]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
