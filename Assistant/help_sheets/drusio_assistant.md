# Drusio AI Assistant — Local Apple Silicon & Free OpenRouter Cloud Models

Drusio is Druse's built-in computational chemistry and DruseScript assistant. Click the floating 3D Drusio mascot in the corner of the main window to open the chat bubble popover, toggle the mascot's visibility from the toolbar ✨ button or `⇧⌘A`, drag it anywhere in the window, or right-click it to customize hints, color tint, quiet/active animation, chime, **Hide Drusio Icon**, or **Open Drusio in Separate Window**. Every generated DruseScript is checked against Druse's real parser and command registry before you click **Run in Terminal**.

## Two Response Engines: Local MLX vs External API

### 1. Local (Apple Silicon MLX) — Offline & Private by Default
- Runs 100% locally on Apple Silicon unified memory via MLX with XGrammar JSON constrained decoding.
- Automatically chooses a hardware-adapted profile (`Drusio Compact` on 8–16 GB Macs, `Drusio Standard` on ≥ 24 GB Pro/Max/Ultra Macs; selectable in **Settings ▸ Drusio**).
- Pairs with the lightweight local `LFM2.5-ColBERT-350M` help index (~380 MB) that retrieves concise passages (~1,400 tokens) from Druse's bundled help sheets to stay fast within local model limits.

### 2. Supercharge Drusio for Free with OpenRouter (No Credit Card Required)
Connecting a free **OpenRouter** API key dramatically improves Drusio's reasoning depth, multi-step DruseScript synthesis, and medicinal-chemistry interpretation — **without paying anything** by using OpenRouter's `:free` models ($0/token).

**How to get a free OpenRouter API key (takes ~1 minute, no credit card needed):**
1. Create a free account at **https://openrouter.ai** (no credit card is required for `:free` models).
2. Open **https://openrouter.ai/keys** and click **Create Key**.
3. Copy the key (`sk-or-v1-…`).
4. In Druse, open **Settings ▸ Drusio**, switch **Response engine** to **External API**, keep **Provider = OpenRouter**, paste your API key, and keep **Automatic free models** enabled.

**How Automatic Free Models & Fallback Work:**
- **Launch-time verification**: When Druse opens, it checks Internet connectivity and queries OpenRouter's live `/api/v1/models` catalog to confirm each candidate is still priced at **$0** (`prompt = 0`, `completion = 0`), then probes availability in priority order:
  1. `z-ai/glm-5.3:free`
  2. `nvidia/nemotron-3.5-lightning:free`
  3. `liquid/lfm-3-1.7b:free`
- **Automatic failover**: Because high-demand free models (such as `z-ai/glm-5.3:free`) can occasionally be overloaded or temporarily down, Drusio automatically skips unavailable models and falls through to the next healthy free model in the chain.
- **Automatic offline / outage fallback**: If you have no Internet connection, or if all free models are temporarily down or no longer priced at `$0`, Drusio falls back seamlessly to your **local Apple Silicon MLX model** so you are never blocked.
- **Full `.md` documentation context**: Unlike local 2B–4B models (which receive short chunk excerpts), external cloud and `:free` models have large context windows (262K–1M tokens) and receive **complete `.md` help sheets in full** (up to 4 full sheets on Hop 1 + 2 additional full sheets on Hop 2 if needed) for much higher command and scientific accuracy.
- **Free tier limits**: OpenRouter's free tier allows ~20 requests/minute and 50 requests/day on a free account (1,000 requests/day if the account has ever added $10 in lifetime credits).

### 3. Custom & Other Providers (Paid or Local Servers)
In **Settings ▸ Drusio ▸ External API**, you can also disable automatic free models and specify any exact model ID on:
- **OpenRouter**: e.g. `anthropic/claude-sonnet-4`, `openai/gpt-4.1-mini`, `google/gemini-2.5-flash`, `deepseek/deepseek-chat-v3-0324`, or `openrouter/free`
- **OpenAI**: e.g. `gpt-4.1-mini`, `gpt-4.1`
- **Mistral**: e.g. `mistral-medium-latest`
- **Groq**: e.g. `llama-3.3-70b-versatile`
- **Custom (OpenAI-compatible)**: any `/v1/chat/completions` endpoint (Ollama, LM Studio, vLLM, Together, Fireworks — API key is optional for local servers).

## Privacy, Storage & Workspace Context
- **API key security**: Stored locally in `~/Library/Application Support/com.druse.app/assistant_api_key` with owner-only `0600` POSIX permissions (never written to `UserDefaults` or logs).
- **Local help index & script check**: Even when using an external API, help-sheet routing (ColBERT) and DruseScript syntax validation run locally inside Druse.
- **Workspace context**: Toggle **Share current workspace state** in **Settings ▸ Drusio** to control whether protein/ligand names, pocket count, and best docking score are included in prompts.
- **Pose Diagnosis**: Click **AI Diagnose** in **Results** to send per-residue energy hotspots, BUPA findings, ΔSASA/shape complementarity, and open 3D exit vectors to Drusio for targeted `leadopt` edit suggestions.
