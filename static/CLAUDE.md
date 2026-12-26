# static (frontend)

Vanilla JS, no build step.
- `script.js` + `stlye.css` (typo is real): chat UI, served by `templates/index.html`
- `markdown.js`: `formatText()`, loaded before `script.js`; no DOM access, so Node can test it
- `dashboard.js` + `dashboard.css`: pipeline dashboard, served by `templates/dashboard.html`

## Chat state (`script.js`)
- `currentConversationId`: null for an unsaved chat, the DB id once saved
- `conversationHistory`: in-memory messages; sent as `history` for unsaved chats
- `currentMode`: normal / concise / logic (response-style prefix)
- `currentModel` / `defaultModelName`: selected registry display name / the local model's name
- `currentSearchMode`: "off" / "auto" / "on"
- `currentThinking`: true / false; the server ignores it for models without `supports_thinking`

## Sending and streaming
`sendMessage()` POSTs `/chat` with `message, mode, search_mode, thinking, model,
conversation_id, history`, then reads the SSE stream (contract in the root CLAUDE.md):
- `searching` / `thinking` → `showStatusIndicator()`; the first `token` removes it
- `search_error` → `showSearchError()`: a note above the reply, which still arrives
- `token` → `appendToStreamingMessage()`; raw text accumulates in `streamingRawText[id]`
- `cloud_error` → `showCloudErrorFallback()`; `error` → `updateStreamingMessage(..., isError)`
After the stream ends it appends both turns to `conversationHistory`. For saved chats it
also persists them via `POST /message`, which can trigger server-side auto-summarisation.

## Key functions
- Model selector: `loadAvailableModels()` (fills the dropdown from `/api/available-models`,
  selects the local model), `setModel()` (client-side only; also dismisses cloud errors),
  `updateCloudIndicator()` (shows the "Cloud" badge for non-local models),
  `updateThinkingToggle()` (shows the Thinking toggle only for models that support it)
- Cloud errors: `showCloudErrorFallback()` replaces the reply with a typed label
  (auth / rate limit / network / unknown), a message suggesting switching to the local
  model or trying again, and a Dismiss button. `dismissCloudError()`, `dismissAllCloudErrors()`
- Toggles: `setMode()`, `setSearchMode()` (Off/Auto/On) and `setThinking()` (Off/On), segmented
  controls in the input footer
- `formatText()` (`markdown.js`): escapes HTML, then renders headings, nested lists, tables,
  code, quotes, rules, bold/italic/strikethrough and `[text](http...)` links. It reruns on
  every token, so half-finished markdown must render too. Tests: `tests/unit/test_markdown_js.py`
- Usage: token speed tracking while streaming; `logTokenUsage()` → `POST /token-usage`
  with `model_name`; `loadUsageStats()` renders totals and per-model cards from `/usage-stats`
- Conversations: `saveChat()` (`/save-chat`), `loadConversation()`, `deleteConversation()`,
  `loadConversationsList()`, `updateMemoryStats()` (`/memory-stats/<id>`)
- Settings: user profile (`/user-profile`), usage section

## Dashboard (`dashboard.js`)
Polls `/api/pipeline-latest`, `/api/pipeline-runs` and `/semantic-memory-stats`
(auto-refresh can be toggled). Renders the 7 stage cards with timing and a
success/error/skipped status, memory strength-tier counts, and a recent-runs table.
Lifecycle buttons POST `/memory-lifecycle`. Run history lives in server memory and
is lost on restart.
