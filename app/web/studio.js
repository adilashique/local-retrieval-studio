const get = (id) => document.getElementById(id);
const mode = () => document.querySelector('input[name="mode"]:checked').value;
const names = new Map();
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function node(tag, text, className) {
  const result = document.createElement(tag);
  if (text !== undefined) result.textContent = text;
  if (className) result.className = className;
  return result;
}

async function request(url, options) {
  const response = await fetch(url, options);
  if (response.status === 204) return null;
  const result = await response.json();
  if (!response.ok) {
    throw new Error(typeof result.detail === "string" ? result.detail : "Request failed (" + response.status + ")");
  }
  return result;
}

async function refreshCategories() {
  try {
    const categories = await request("/categories");
    const select = get("category-filter");
    const previous = select.value;
    select.replaceChildren(new Option("All categories", ""), ...categories.map((name) => new Option(name, name)));
    if (categories.includes(previous)) select.value = previous;
  } catch {
    // Keep the current filter available if the server is temporarily unavailable.
  }
}

async function track(id, name, status) {
  try {
    for (;;) {
      const job = await request("/ingest/jobs/" + id);
      const message = job.status + (job.error ? " · " + job.error : "");
      if (status.textContent !== message) status.textContent = message;
      if (job.status === "completed") {
        names.set(job.file_id, name);
        void refreshCategories();
        return;
      }
      if (job.status === "failed") {
        status.classList.add("error");
        return;
      }
      if (job.status === "removed") return;
      await pause(600);
    }
  } catch (error) {
    status.textContent = "Status unavailable · " + error.message;
    status.classList.add("error");
  }
}

get("uploads").addEventListener("change", () => {
  const files = get("uploads").files;
  get("selection").textContent = files.length === 1 ? files[0].name :
    files.length ? files.length + " files selected" : "";
});

get("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const files = [...get("uploads").files];
  get("upload-button").disabled = true;
  get("activity-empty").hidden = true;
  try {
    for (const file of files) {
      const job = node("li", undefined, "job");
      const status = node("span", "Uploading");
      job.append(node("strong", file.name), status);
      get("jobs").prepend(job);
      const body = new FormData();
      body.append("upload", file);
      try {
        const {job_id: id} = await request("/ingest/jobs", {method: "POST", body});
        status.textContent = "Queued · Job " + id;
        void track(id, file.name, status);
      } catch (error) {
        status.textContent = error.message;
        status.classList.add("error");
      }
    }
  } finally {
    get("upload-form").reset();
    get("selection").textContent = "";
    get("upload-button").disabled = false;
  }
});

function resultCard(row, searchMode) {
  const card = node("article", undefined, "result");
  const content = node("div", undefined, "result-content");
  const imageMode = searchMode === "images";
  const label = names.get(row.file_id) ?? (imageMode ? "Image #" : "Document #") + row.file_id;
  const source = "/files/" + row.file_id + "/content";
  if (imageMode) {
    const image = node("img");
    image.src = source;
    image.alt = label;
    image.loading = "lazy";
    card.append(image);
  }
  const score = "Similarity " + row.score.toFixed(3);
  const metadata = row.page_number ? "PDF page " + row.page_number + " · " + score : score;
  content.append(node("h3", label), node("span", metadata, "muted"));
  if (row.passage) content.append(node("p", row.passage));
  const link = node("a", row.page_number ? "Open PDF page" : "Open source");
  link.href = row.page_number ? source + "#page=" + row.page_number : source;
  link.target = "_blank";
  link.rel = "noopener";
  const actions = node("div", undefined, "file-actions");
  const replace = node("button", "Replace");
  const remove = node("button", "Delete");
  const input = node("input");
  input.type = "file";
  input.accept = get("uploads").accept;
  input.hidden = true;
  const status = node("span", undefined, "muted");
  status.setAttribute("role", "status");
  replace.addEventListener("click", () => input.click());

  async function mutate(options, replacementName) {
    replace.disabled = remove.disabled = true;
    status.textContent = replacementName ? "Indexing replacement…" : "Deleting…";
    status.classList.remove("error");
    try {
      await request("/files/" + row.file_id, options);
      if (replacementName) names.set(row.file_id, replacementName);
      else names.delete(row.file_id);
      await refreshCategories();
      if (card.isConnected) get("search-form").requestSubmit();
    } catch (error) {
      status.textContent = error.message;
      status.classList.add("error");
    } finally {
      replace.disabled = remove.disabled = false;
      input.value = "";
    }
  }

  input.addEventListener("change", () => {
    const file = input.files[0];
    if (!file) return;
    const body = new FormData();
    body.append("upload", file);
    void mutate({method: "PUT", body}, file.name);
  });
  remove.addEventListener("click", () => {
    if (window.confirm("Delete " + label + " from the library?")) {
      void mutate({method: "DELETE"});
    }
  });
  actions.append(link, replace, remove, input);
  const category = node("button", "Category");
  category.type = "button";
  category.addEventListener("click", async () => {
    try {
      const url = "/files/" + row.file_id + "/category";
      const current = await request(url);
      const selected = window.prompt("Category", current.category ?? current.suggested);
      if (selected === null) return;
      const updated = await request(url, {
        method: "PUT",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({category: selected}),
      });
      category.textContent = updated.category;
      await refreshCategories();
      status.textContent = "";
    } catch (error) {
      status.textContent = error.message;
      status.classList.add("error");
    }
  });
  actions.append(category);
  content.append(actions, status);
  card.append(content);
  return card;
}

let searchGeneration = 0;
document.querySelector(".modalities").addEventListener("change", () => {
  searchGeneration += 1;
  get("results").replaceChildren();
  get("search-button").disabled = false;
  get("search-status").classList.remove("error");
  get("search-status").textContent = "Enter a query to search indexed " + mode() + ".";
  get("query").placeholder = mode() === "images" ? "Describe an image..." : "Search for a passage...";
  get("type-filter").hidden = mode() === "images";
});

get("search-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = get("query").value.trim();
  if (!query) return;
  const generation = ++searchGeneration;
  const searchMode = mode();
  const status = get("search-status");
  const results = get("results");
  status.classList.remove("error");
  status.textContent = "Searching…";
  results.replaceChildren();
  get("search-button").disabled = true;
  try {
    const endpoint = searchMode === "images" ? "/search/images" : "/search";
    const fileType = get("file-type").value;
    const body = {query, top_k: 5};
    if (searchMode === "documents" && fileType) body.file_type = fileType;
    if (get("category-filter").value) body.category = get("category-filter").value;
    const data = await request(endpoint, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body),
    });
    if (generation !== searchGeneration) return;
    results.classList.toggle("images", searchMode === "images");
    results.replaceChildren(...data.results.map((row) => resultCard(row, searchMode)));
    status.textContent = data.results.length ? data.results.length + " matches · " + data.model :
      "No indexed " + searchMode + " found. Import a file and wait for its job to complete.";
  } catch (error) {
    if (generation !== searchGeneration) return;
    status.textContent = error.message;
    status.classList.add("error");
  } finally {
    if (generation === searchGeneration) get("search-button").disabled = false;
  }
});

function findingTable(columns, rows) {
  const wrap = node("div", undefined, "table-scroll");
  const table = node("table");
  const header = table.createTHead().insertRow();
  for (const heading of columns) {
    const cell = node("th", heading);
    cell.scope = "col";
    header.append(cell);
  }
  const body = table.createTBody();
  for (const row of rows) {
    const line = body.insertRow();
    const label = node("th", row[0]);
    label.scope = "row";
    line.append(label);
    for (const value of row.slice(1)) line.insertCell().textContent = value;
  }
  wrap.append(table);
  return wrap;
}

async function showFindings() {
  try {
    const findings = await request("/assets/findings.json");
    get("findings-summary").textContent = findings.summary;
    for (const section of findings.sections) {
      const panel = node("article", undefined, "panel finding");
      panel.append(node("h3", section.title), node("p", section.description, "muted"));
      if (section.columns) panel.append(findingTable(section.columns, section.rows));
      if (section.note) panel.append(node("p", section.note, "note"));
      get("benchmark-results").append(panel);
    }
  } catch {
    get("findings-summary").textContent = "The recorded benchmark summary could not be loaded.";
  }
}

request("/health").then(() => { get("connection").textContent = "Local server online"; })
  .catch(() => { get("connection").textContent = "Server unavailable"; });
void showFindings();
void refreshCategories();
