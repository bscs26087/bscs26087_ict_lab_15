const chat = document.getElementById("chat");
const input = document.getElementById("input");
const button = document.getElementById("send");
const suggestions = document.getElementById("suggestions");
const chips = document.querySelectorAll(".chip");

// One id per page load = one chat. Refreshing the page starts a new chat.
const sessionId = crypto.randomUUID();
let isSending = false;

function scrollToBottom() {
  chat.scrollTop = chat.scrollHeight;
}

function createMessageBubble(who) {
  const row = document.createElement("div");
  row.className = "msg-row " + who + "-row";

  if (who === "bot") {
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "🧠";
    row.appendChild(avatar);
  }

  const bubble = document.createElement("div");
  bubble.className = "msg " + who;
  row.appendChild(bubble);

  chat.appendChild(row);
  scrollToBottom();
  return bubble;
}

function addMessage(text, who) {
  const bubble = createMessageBubble(who);
  bubble.textContent = text;
  scrollToBottom();
  return bubble;
}

function addThinkingBubble() {
  const bubble = createMessageBubble("bot");
  bubble.classList.add("thinking");
  bubble.setAttribute("role", "status");
  bubble.setAttribute("aria-label", "NeuroBuddy is thinking");

  for (let i = 0; i < 3; i++) {
    const dot = document.createElement("span");
    dot.className = "dot";
    bubble.appendChild(dot);
  }

  scrollToBottom();
  return bubble;
}

async function send(presetMessage) {
  if (isSending) return;

  const message = (typeof presetMessage === "string" ? presetMessage : input.value).trim();
  if (!message) return;

  if (suggestions) {
    suggestions.hidden = true;
  }

  addMessage(message, "user");
  input.value = "";
  isSending = true;
  button.disabled = true;
  input.disabled = true;

  const reply = addThinkingBubble();

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: message, session_id: sessionId })
    });
    if (!response.ok) throw new Error("Server error " + response.status);
    const data = await response.json();
    reply.classList.remove("thinking");
    reply.removeAttribute("role");
    reply.removeAttribute("aria-label");
    reply.textContent = data.answer;
  } catch (error) {
    reply.classList.remove("thinking");
    reply.classList.add("error");
    reply.removeAttribute("role");
    reply.removeAttribute("aria-label");
    reply.textContent = "Error: " + error.message;
  }

  isSending = false;
  button.disabled = false;
  input.disabled = false;
  scrollToBottom();
  input.focus();
}

button.addEventListener("click", () => send());
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    send();
  }
});

chips.forEach((chip) => {
  chip.addEventListener("click", () => {
    send(chip.textContent.trim());
  });
});
