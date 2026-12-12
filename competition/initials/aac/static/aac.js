(() => {
  const $ = (id) => document.getElementById(id);
  const letters = $("letters");
  const partner = $("partner");
  const draft = $("draft");
  const statusBox = $("status");
  const historyBox = $("history");
  const wordsBox = $("words");
  const memoryList = $("memory-list");
  const choiceRows = Array.from(document.querySelectorAll(".choice-row"));
  let currentState = null;
  let draftVersionRendered = -1;
  let memoryRevisionRendered = -1;
  let lettersTimer = null;
  let draftTimer = null;
  let lastSlateKey = "";

  function timingEvent(kind, details = {}) {
    fetch("/api/timing/event", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({kind, details, client_time: Date.now() / 1000}),
    }).catch(() => {});
  }

  function countWords(text) {
    return text.trim().split(/\s+/).filter(Boolean).length;
  }

  async function post(path, body = {}) {
    const response = await fetch(path, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body),
    });
    const document = await response.json();
    if (document.state) render(document.state);
    if (!response.ok || !document.ok) throw new Error(document.error || "request failed");
    return document;
  }

  async function refresh() {
    try {
      const response = await fetch("/api/state", {cache: "no-store"});
      const document = await response.json();
      if (document.ok) render(document.state);
    } catch (_error) {
      statusBox.textContent = "The local app server is not reachable.";
    }
  }

  function render(state) {
    currentState = state;
    statusBox.textContent = state.status || "";
    const runtime = state.runtime || {};
    $("runtime-note").textContent = runtime.inference ? `${runtime.inference}; ${runtime.network || "loopback only"}` : "Inference mode unavailable";
    if (document.activeElement !== letters && letters.value !== state.letters_input) letters.value = state.letters_input || "";
    renderHistory(state.history || []);
    renderChoices(state.choices || []);
    renderDraft(state.draft || {});
    renderMemory(state.memory || {entries: [], revision: 0});
    $("interrupt").disabled = !state.pending;
    $("expand").disabled = Boolean(state.pending);
    $("deep").disabled = Boolean(state.pending);
  }

  function renderHistory(history) {
    historyBox.replaceChildren();
    for (const turn of history.slice(-6)) {
      const item = document.createElement("li");
      item.textContent = `${turn.speaker === "A" ? "Them" : "Me"}: ${turn.text}`;
      historyBox.appendChild(item);
    }
  }

  function renderChoices(choices) {
    const visible = choices.filter((choice) => choice && choice.text);
    const slateKey = JSON.stringify(visible.map((choice) => choice.text));
    if (visible.length && slateKey !== lastSlateKey) {
      timingEvent("list_shown", {
        choices: visible.length,
        words: visible.reduce((total, choice) => total + countWords(choice.text || ""), 0),
      });
    }
    lastSlateKey = slateKey;
    choiceRows.forEach((row, index) => {
      const choice = choices[index] || {text: "", empty: true};
      const text = choice.text || "No sentence in this slot";
      const textNode = row.querySelector(".choice-text");
      if (textNode.textContent !== text) textNode.textContent = text;
      const empty = Boolean(choice.empty || !choice.text);
      row.querySelector(".select-choice").disabled = empty;
      row.querySelector(".reject-choice").disabled = empty;
    });
  }

  function renderDraft(draftState) {
    const version = Number(draftState.version || 0);
    const serverText = draftState.text || "";
    if (document.activeElement !== draft && draft.value !== serverText) draft.value = serverText;
    if (version !== draftVersionRendered) {
      draftVersionRendered = version;
      wordsBox.replaceChildren();
      const locks = draftState.locked || {};
      (draftState.words || []).forEach((word, index) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "word-lock";
        button.textContent = word;
        button.setAttribute("aria-pressed", locks[String(index)] ? "true" : "false");
        button.title = locks[String(index)] ? `Unlock word ${index + 1}` : `Lock word ${index + 1}`;
        button.addEventListener("click", async () => {
          await syncDraft();
          act("/api/lock", {index});
        });
        wordsBox.appendChild(button);
      });
    }
  }

  function renderMemory(memory) {
    if (memory.revision === memoryRevisionRendered) return;
    memoryRevisionRendered = memory.revision;
    memoryList.replaceChildren();
    for (const entry of memory.entries || []) {
      const item = document.createElement("li");
      const label = document.createElement("span");
      label.textContent = entry.text;
      const meta = document.createElement("span");
      meta.className = "meta";
      meta.textContent = `${entry.kind || "phrase"}${entry.this_turn_only ? ", this turn" : ""}`;
      label.appendChild(meta);
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "Delete";
      remove.addEventListener("click", () => act("/api/memory/delete", {id: entry.id}));
      item.appendChild(label);
      item.appendChild(remove);
      memoryList.appendChild(item);
    }
  }

  function act(path, body = {}) {
    return post(path, body).catch((error) => {
      statusBox.textContent = error.message;
    });
  }

  function scheduleLettersSync() {
    clearTimeout(lettersTimer);
    lettersTimer = setTimeout(() => act("/api/letters", {text: letters.value}), 160);
  }

  async function syncLetters() {
    clearTimeout(lettersTimer);
    await act("/api/letters", {text: letters.value});
  }

  function scheduleDraftSync() {
    clearTimeout(draftTimer);
    draftTimer = setTimeout(() => act("/api/draft", {text: draft.value}), 650);
  }

  async function syncDraft() {
    clearTimeout(draftTimer);
    return act("/api/draft", {text: draft.value});
  }

  async function startExpansion(deep) {
    await syncLetters();
    await act(deep ? "/api/deep" : "/api/expand");
  }

  async function startRepair(deep) {
    await syncDraft();
    await act("/api/repair", {deep});
  }

  async function speak() {
    const synced = await syncDraft();
    if (!synced || synced.ok === false) return;
    try {
      const response = await post("/api/speak");
      const text = response.result || "";
      if (text && response.state.speech.backend === "browser" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
        window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
      }
    } catch (error) {
      statusBox.textContent = error.message;
    }
  }

  letters.addEventListener("input", scheduleLettersSync);
  letters.addEventListener("keydown", (event) => {
    if (event.key.length === 1 || event.key === "Backspace" || event.key === "Enter") timingEvent("key", {field: "letters", key: event.key});
    if (event.key === "Enter") {
      event.preventDefault();
      startExpansion(false);
    }
  });
  partner.addEventListener("keydown", (event) => {
    if (event.key.length === 1 || event.key === "Backspace" || event.key === "Enter") timingEvent("key", {field: "partner", key: event.key});
    if (event.key === "Enter") {
      event.preventDefault();
      const text = partner.value;
      partner.value = "";
      act("/api/partner", {text});
    }
  });
  draft.addEventListener("input", scheduleDraftSync);
  draft.addEventListener("keydown", (event) => {
    if (event.key.length === 1 || event.key === "Backspace" || event.key === "Enter") timingEvent("key", {field: "draft", key: event.key});
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
      event.preventDefault();
      speak();
    }
  });

  $("add-partner").addEventListener("click", () => {
    const text = partner.value;
    partner.value = "";
    act("/api/partner", {text});
  });
  $("expand").addEventListener("click", () => { timingEvent("button", {button: "expand"}); startExpansion(false); });
  $("deep").addEventListener("click", () => { timingEvent("button", {button: "deep"}); startExpansion(true); });
  $("interrupt").addEventListener("click", () => { timingEvent("button", {button: "interrupt"}); act("/api/interrupt"); });
  $("repair").addEventListener("click", () => { timingEvent("button", {button: "repair"}); startRepair(false); });
  $("repair-deep").addEventListener("click", () => { timingEvent("button", {button: "repair_deep"}); startRepair(true); });
  $("speak").addEventListener("click", () => { timingEvent("button", {button: "speak"}); speak(); });
  choiceRows.forEach((row, index) => {
    row.querySelector(".select-choice").addEventListener("click", () => { timingEvent("button", {button: "select", index}); act("/api/select", {index}); });
    row.querySelector(".reject-choice").addEventListener("click", () => { timingEvent("button", {button: "reject", index}); act("/api/reject", {index}); });
  });
  $("memory-save").addEventListener("click", () => {
    const text = $("memory-text").value;
    const kind = $("memory-kind").value;
    const turn = $("memory-turn").checked;
    act("/api/memory/save", {text, kind, this_turn_only: turn}).then((response) => {
      if (response && response.ok) $("memory-text").value = "";
    });
  });

  refresh();
  setInterval(refresh, 350);
})();
