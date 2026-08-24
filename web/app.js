const API_BASE_URL = window.CLAIMS_API_BASE_URL || "";

const shell = document.querySelector(".shell");
const manualForm = document.querySelector("#manual-form");
const batchForm = document.querySelector("#batch-form");
const runSamplesButton = document.querySelector("#run-samples");
const downloadButton = document.querySelector("#download-results");
const guidanceInput = document.querySelector("#guidance-file");
const guidanceStatus = document.querySelector("#guidance-status");
const checkKeyButton = document.querySelector("#check-gemini-key");
const keyStatus = document.querySelector("#gemini-key-status");
const statusElement = document.querySelector("#status");
const resultsElement = document.querySelector("#results");
const resultCountElement = document.querySelector("#result-count");
const resultTemplate = document.querySelector("#result-template");
const overlay = document.querySelector("#loading-overlay");
const overlayCard = document.querySelector("#loading-card");
const overlayMessage = document.querySelector("#loading-message");
const overlayHint = document.querySelector("#loading-hint");

let latestResults = [];
let guidanceReady = true;
// Guards against a slow preparation response overwriting the status of a newer selection.
let guidancePrepareToken = 0;

// Every long operation goes through runExclusive, so exactly one can be in flight.
let operationInFlight = false;
// The controls runExclusive disabled, so restoring re-enables only those and never turns
// an already-disabled control (#download-results with no results) into a live button.
let lockedControls = [];
// The control that started the operation, so focus goes back where the user left it.
let overlayReturnFocus = null;

const LOCKABLE_SELECTOR = "button, input, textarea, select";

// The first triage loads the local embedding model, which is a ~120 MB download.
const FIRST_RUN_HINT =
  "The first triage run downloads and loads the local embedding model (about 120 MB), so it can take several minutes.";

function requestHeaders(includeJson = false) {
  const headers = {};
  const apiKey = document.querySelector("#gemini-key").value.trim();
  if (includeJson) headers["Content-Type"] = "application/json";
  if (apiKey) headers["X-Gemini-API-Key"] = apiKey;
  return headers;
}

function setStatus(message) {
  statusElement.textContent = message;
}

function lockControls() {
  lockedControls = [];
  for (const control of shell.querySelectorAll(LOCKABLE_SELECTOR)) {
    if (control.disabled) continue;
    control.disabled = true;
    lockedControls.push(control);
  }
  // Keyboard focus and assistive-technology navigation stop at the overlay too.
  if ("inert" in shell) shell.inert = true;
}

function unlockControls() {
  for (const control of lockedControls) control.disabled = false;
  lockedControls = [];
  if ("inert" in shell) shell.inert = false;
  // Results may have been replaced while the overlay was up, so this line stays the single
  // authority on the download button and preserves the empty-results behaviour.
  downloadButton.disabled = latestResults.length === 0;
}

function keepOverlayFocus(event) {
  if (!overlay.hidden && !overlay.contains(event.target)) overlayCard.focus();
}

function blockOverlayKeys(event) {
  // These operations cannot be cancelled, so Escape must not dismiss the overlay.
  if (event.key === "Escape") {
    event.preventDefault();
    event.stopPropagation();
    return;
  }
  // Focus stays trapped on the card, which is the only focusable node in the overlay.
  if (event.key === "Tab") {
    event.preventDefault();
    overlayCard.focus();
  }
}

function swallowOverlayPointer(event) {
  event.preventDefault();
}

function setOverlayMessage(message) {
  overlayMessage.textContent = message;
}

function showOverlay(message, hint = "") {
  overlayReturnFocus =
    document.activeElement instanceof HTMLElement ? document.activeElement : null;
  setOverlayMessage(message);
  overlayHint.textContent = hint;
  overlayHint.hidden = !hint;
  if (hint) {
    overlay.setAttribute("aria-describedby", "loading-hint");
  } else {
    overlay.removeAttribute("aria-describedby");
  }
  overlay.hidden = false;
  overlay.setAttribute("aria-busy", "true");
  lockControls();
  document.addEventListener("keydown", blockOverlayKeys, true);
  document.addEventListener("focusin", keepOverlayFocus, true);
  overlay.addEventListener("pointerdown", swallowOverlayPointer);
  overlayCard.focus();
}

function hideOverlay() {
  document.removeEventListener("keydown", blockOverlayKeys, true);
  document.removeEventListener("focusin", keepOverlayFocus, true);
  overlay.removeEventListener("pointerdown", swallowOverlayPointer);
  overlay.setAttribute("aria-busy", "false");
  overlay.hidden = true;
  unlockControls();
  const target = overlayReturnFocus;
  overlayReturnFocus = null;
  if (target && document.contains(target) && !target.disabled) target.focus();
}

/**
 * The one gate every long operation passes through.
 *
 * A second invocation while an operation is in flight returns immediately and queues
 * nothing, and the overlay is hidden in `finally`, so neither a thrown error nor a
 * rejected fetch can leave the UI locked.
 */
async function runExclusive(message, work, hint = "") {
  if (operationInFlight) return;
  operationInFlight = true;
  try {
    // Inside the try as well, so even a failure while showing the overlay is undone.
    showOverlay(message, hint);
    await work();
  } finally {
    hideOverlay();
    operationInFlight = false;
  }
}

async function readError(response) {
  try {
    const body = await response.json();
    return typeof body.detail === "string"
      ? body.detail
      : JSON.stringify(body.detail);
  } catch {
    return `Request failed with status ${response.status}.`;
  }
}

function setGuidanceStatus(state, message) {
  guidanceStatus.dataset.state = state;
  guidanceStatus.textContent = message;
}

function setGuidanceStatusNodes(state, nodes) {
  guidanceStatus.dataset.state = state;
  guidanceStatus.replaceChildren(...nodes);
}

// Every server-provided string (derived classifications, doc_id values, the Gemini model
// name) comes from an uploaded file or from the server, so it is only ever written through
// textContent — never innerHTML.
function codeNode(value) {
  const node = document.createElement("code");
  node.textContent = String(value);
  return node;
}

function guidanceLine(...parts) {
  const line = document.createElement("span");
  line.append(
    ...parts.map((part) =>
      typeof part === "string" ? document.createTextNode(part) : part,
    ),
  );
  return line;
}

function renderGuidancePreparation(report) {
  const step = report.guidance_step || {};
  const classifications = Array.isArray(report.available_classifications)
    ? report.available_classifications
    : [];
  const pairs = Array.isArray(report.near_duplicate_pairs)
    ? report.near_duplicate_pairs
    : [];
  const count = Number.isInteger(step.snippet_count)
    ? step.snippet_count
    : classifications.length - 1;

  const embedding = step.reused
    ? "reused from the embedding cache"
    : `embedded in ${Math.round(step.embedding_ms || 0)} ms`;
  const modelLoad =
    typeof step.model_load_ms === "number"
      ? ` Model load took ${Math.round(step.model_load_ms)} ms.`
      : "";
  const lines = [
    guidanceLine(
      `Ready — ${count} guidance snippet${count === 1 ? "" : "s"} ${embedding}.${modelLoad}`,
    ),
  ];

  const typeParts = [
    `${classifications.length} available classification${classifications.length === 1 ? "" : "s"}: `,
  ];
  for (const [index, slug] of classifications.entries()) {
    if (index > 0) typeParts.push(", ");
    typeParts.push(codeNode(slug));
  }
  lines.push(guidanceLine(...typeParts));

  for (const pair of pairs) {
    lines.push(
      guidanceLine(
        "Near-duplicate guidance — ",
        codeNode(pair.doc_id_a),
        " and ",
        codeNode(pair.doc_id_b),
        ` are ${Math.round((pair.similarity || 0) * 100)}% similar, so claims matching both abstain to unknown. Merge them into one document.`,
      ),
    );
  }

  const nodes = [];
  for (const [index, line] of lines.entries()) {
    if (index > 0) nodes.push(document.createElement("br"));
    nodes.push(line);
  }
  setGuidanceStatusNodes("ready", nodes);
}

async function prepareGuidance(file, token) {
  const formData = new FormData();
  formData.append("guidance_file", file);
  try {
    // No Session_Key header: preparation makes no Gemini call, so the key is not sent.
    const response = await fetch(`${API_BASE_URL}/api/guidance/prepare`, {
      method: "POST",
      body: formData,
    });
    if (token !== guidancePrepareToken) return;
    if (!response.ok) throw new Error(await readError(response));
    renderGuidancePreparation(await response.json());
  } catch (error) {
    if (token !== guidancePrepareToken) return;
    // The file already passed local validation, so triage stays runnable; the server will
    // report the same problem again if the upload is genuinely invalid.
    setGuidanceStatus("error", `Guidance preparation failed — ${error.message}`);
  }
}

async function validateGuidanceFile(file, token) {
  guidanceReady = false;
  setGuidanceStatus("loading", "Validating guidance JSON…");
  try {
    if (!file.name.toLowerCase().endsWith(".json")) {
      throw new Error("Guidance must be a .json file.");
    }
    if (file.size > 1_000_000) {
      throw new Error("Guidance file must be 1 MB or smaller.");
    }

    const guidance = JSON.parse(await file.text());
    if (!Array.isArray(guidance) || guidance.length === 0) {
      throw new Error("Guidance JSON must be a non-empty array.");
    }
    if (guidance.length > 100) {
      throw new Error("Guidance JSON may contain at most 100 snippets.");
    }

    const expectedKeys = ["doc_id", "text", "title"];
    const ids = new Set();
    for (const [index, item] of guidance.entries()) {
      if (!item || typeof item !== "object" || Array.isArray(item)) {
        throw new Error(`Guidance item ${index + 1} must be an object.`);
      }
      const keys = Object.keys(item).sort();
      if (
        keys.length !== expectedKeys.length ||
        !keys.every((key, keyIndex) => key === expectedKeys[keyIndex])
      ) {
        throw new Error(
          `Guidance item ${index + 1} must contain only doc_id, title, and text.`,
        );
      }
      for (const key of expectedKeys) {
        if (typeof item[key] !== "string" || !item[key].trim()) {
          throw new Error(
            `Guidance item ${index + 1} has an empty or invalid ${key}.`,
          );
        }
      }
      if (ids.has(item.doc_id)) {
        throw new Error(`Duplicate guidance doc_id: ${item.doc_id}.`);
      }
      ids.add(item.doc_id);
    }

    guidanceReady = true;
    setGuidanceStatus(
      "loading",
      `Embedding ${guidance.length} guidance snippet${guidance.length === 1 ? "" : "s"} and deriving classifications…`,
    );
    setOverlayMessage("Embedding guidance and deriving classifications…");
  } catch (error) {
    guidanceReady = false;
    setGuidanceStatus("error", `Error — ${error.message}`);
    return;
  }

  // The Guidance_Preparation_Endpoint processes no claims, so the triage response shape
  // is untouched (Requirements 3.10, 8.7).
  await prepareGuidance(file, token);
}

async function handleGuidanceSelection() {
  const file = guidanceInput.files[0];
  // The staleness token is taken at selection time, before the gate, so a response from an
  // earlier selection can never overwrite the status of a newer one.
  const token = (guidancePrepareToken += 1);
  if (!file) {
    guidanceReady = true;
    setGuidanceStatus(
      "default",
      "No custom file selected — sample guidance will be used.",
    );
    return;
  }

  await runExclusive("Validating guidance file…", () =>
    validateGuidanceFile(file, token),
  );
}

function setKeyStatus(state, message) {
  keyStatus.dataset.state = state;
  keyStatus.textContent = message;
}

/**
 * Render one credential-check report.
 *
 * Three outcomes are distinguished, because "no key configured" is a different situation
 * from "the key was rejected": no credential (informational), a working credential, and a
 * failure. The model name is shown on success, so a wrong configured model is obvious. The
 * server-provided `detail` and `model` strings are written through textContent only.
 *
 * The success wording names the structured-output probe rather than "a minimal probe",
 * because the server now checks the same call shape triage makes: a model that answers plain
 * prompts but cannot honour a JSON response schema reports `ok: false` with its own detail.
 */
function renderGeminiCheck(report) {
  const detail = typeof report.detail === "string" ? report.detail : "";
  const model = typeof report.model === "string" ? report.model : "";
  if (!report.configured) {
    setKeyStatus("info", `No credential configured — ${detail}`);
    return;
  }
  if (!report.ok) {
    setKeyStatus("error", `Not working — ${detail}`);
    return;
  }
  // `detail` is not repeated here: the model name plus "answered" already says it.
  keyStatus.dataset.state = "ready";
  keyStatus.replaceChildren(
    document.createTextNode("Working — model "),
    codeNode(model),
    document.createTextNode(" answered the structured classification probe."),
  );
}

async function checkGeminiKey() {
  // Through the same gate as every other operation, so one operation stays in flight at a
  // time and the blocking overlay behaves exactly as it does for triage.
  await runExclusive("Checking the Gemini key…", async () => {
    setKeyStatus("loading", "Checking the Gemini key…");
    try {
      // No claim data and no guidance data: the optional Session_Key header is the whole
      // request, and nothing about the key comes back.
      const response = await fetch(`${API_BASE_URL}/api/gemini/check`, {
        method: "POST",
        headers: requestHeaders(false),
      });
      if (!response.ok) throw new Error(await readError(response));
      renderGeminiCheck((await response.json()) || {});
    } catch (error) {
      setKeyStatus("error", `Check failed — ${error.message}`);
    }
  });
}

function renderResults(items, claims) {
  latestResults = items;
  resultsElement.replaceChildren();
  resultCountElement.textContent = `${items.length} claim${items.length === 1 ? "" : "s"}`;
  downloadButton.disabled = items.length === 0;
  const messagesByClaimId = new Map(
    claims.map((claim) => [claim.claim_id, claim.message]),
  );

  for (const item of items) {
    const fragment = resultTemplate.content.cloneNode(true);
    fragment.querySelector(".claim-id").textContent = item.claim_id;
    const urgency = fragment.querySelector(".urgency");
    urgency.textContent = item.urgency;
    urgency.dataset.level = item.urgency;
    fragment.querySelector(".request-type").textContent = item.request_type
      .split("_")
      .join(" ");
    fragment.querySelector(".claim-message").textContent =
      messagesByClaimId.get(item.claim_id) || "Claim message unavailable.";

    const guidance = fragment.querySelector(".guidance");
    if (item.relevant_guidance.length === 0) {
      guidance.textContent = "No confident guidance match.";
    } else {
      const list = document.createElement("ul");
      for (const entry of item.relevant_guidance) {
        const row = document.createElement("li");
        const id = document.createElement("code");
        id.textContent = entry.doc_id;
        row.append(id, document.createTextNode(` — ${entry.reason}`));
        list.append(row);
      }
      guidance.append(list);
    }

    fragment.querySelector(".next-action").textContent =
      item.recommended_next_action;
    fragment.querySelector(".review-notes").textContent =
      item.human_review_notes;
    fragment.querySelector(".confidence").textContent =
      `${Math.round(item.confidence * 100)}%`;
    resultsElement.append(fragment);
  }
}

async function postJsonClaims(claims) {
  const guidanceFile = guidanceInput.files[0];
  if (guidanceFile && !guidanceReady) {
    throw new Error("Fix the custom guidance file before running triage.");
  }
  if (guidanceFile) {
    const csv = claimsToCsv(claims);
    return postFiles(new File([csv], "claims.csv", { type: "text/csv" }), guidanceFile);
  }

  const response = await fetch(`${API_BASE_URL}/api/triage`, {
    method: "POST",
    headers: requestHeaders(true),
    body: JSON.stringify(claims),
  });
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}

async function postFiles(claimsFile, guidanceFile = null) {
  const formData = new FormData();
  formData.append("claims_file", claimsFile);
  if (guidanceFile) formData.append("guidance_file", guidanceFile);

  const response = await fetch(`${API_BASE_URL}/api/triage/upload`, {
    method: "POST",
    headers: requestHeaders(false),
    body: formData,
  });
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}

function claimsToCsv(claims) {
  const escape = (value) => `"${String(value).replaceAll('"', '""')}"`;
  return [
    "claim_id,message",
    ...claims.map((claim) => `${escape(claim.claim_id)},${escape(claim.message)}`),
  ].join("\r\n");
}

function parseClaimsCsv(text) {
  const rows = [];
  let row = [];
  let value = "";
  let quoted = false;

  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (character === '"') {
      if (quoted && text[index + 1] === '"') {
        value += '"';
        index += 1;
      } else {
        quoted = !quoted;
      }
    } else if (character === "," && !quoted) {
      row.push(value);
      value = "";
    } else if ((character === "\n" || character === "\r") && !quoted) {
      if (character === "\r" && text[index + 1] === "\n") index += 1;
      row.push(value);
      if (row.some((cell) => cell.trim())) rows.push(row);
      row = [];
      value = "";
    } else {
      value += character;
    }
  }
  row.push(value);
  if (row.some((cell) => cell.trim())) rows.push(row);

  if (
    rows.length < 2 ||
    rows[0].length !== 2 ||
    rows[0][0].replace(/^\uFEFF/, "") !== "claim_id" ||
    rows[0][1] !== "message"
  ) {
    throw new Error("Claims CSV must contain claim_id,message headers and at least one row.");
  }
  return rows.slice(1).map((cells) => {
    if (cells.length !== 2 || !cells[0].trim() || !cells[1].trim()) {
      throw new Error("Every CSV row must contain a claim ID and message.");
    }
    return { claim_id: cells[0].trim(), message: cells[1].trim() };
  });
}

async function runManual(event) {
  event.preventDefault();
  const claims = [
    {
      claim_id: document.querySelector("#claim-id").value.trim(),
      message: document.querySelector("#claim-message").value.trim(),
    },
  ];
  if (!claims[0].claim_id || !claims[0].message) {
    setStatus("Claim ID and message are required.");
    return;
  }

  await runExclusive(
    "Triaging claim…",
    async () => {
      setStatus("Triaging claim…");
      try {
        renderResults(await postJsonClaims(claims), claims);
        setStatus("Claim completed.");
      } catch (error) {
        setStatus(error.message);
      }
    },
    FIRST_RUN_HINT,
  );
}

async function runBatch(event) {
  event.preventDefault();
  const claimsFile = document.querySelector("#claims-file").files[0];
  const guidanceFile = guidanceInput.files[0];
  if (!claimsFile) return;
  if (guidanceFile && !guidanceReady) {
    setStatus("Fix the custom guidance file before running triage.");
    return;
  }

  await runExclusive(
    "Validating and triaging CSV claims…",
    async () => {
      setStatus("Validating and triaging CSV claims…");
      try {
        const claims = parseClaimsCsv(await claimsFile.text());
        renderResults(await postFiles(claimsFile, guidanceFile), claims);
        setStatus("CSV batch completed.");
      } catch (error) {
        setStatus(error.message);
      }
    },
    FIRST_RUN_HINT,
  );
}

async function runSamples() {
  await runExclusive(
    "Loading and triaging sample claims…",
    async () => {
      setStatus("Loading and triaging sample claims…");
      try {
        const sampleResponse = await fetch(`${API_BASE_URL}/api/sample-claims`);
        if (!sampleResponse.ok) throw new Error(await readError(sampleResponse));
        const claims = await sampleResponse.json();
        renderResults(await postJsonClaims(claims), claims);
        setStatus("Sample claims completed.");
      } catch (error) {
        setStatus(error.message);
      }
    },
    FIRST_RUN_HINT,
  );
}

function downloadResults() {
  if (latestResults.length === 0) return;
  const blob = new Blob([JSON.stringify(latestResults, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "claim-triage-results.json";
  link.click();
  URL.revokeObjectURL(url);
}

manualForm.addEventListener("submit", runManual);
batchForm.addEventListener("submit", runBatch);
runSamplesButton.addEventListener("click", runSamples);
checkKeyButton.addEventListener("click", checkGeminiKey);
downloadButton.addEventListener("click", downloadResults);
guidanceInput.addEventListener("change", handleGuidanceSelection);
