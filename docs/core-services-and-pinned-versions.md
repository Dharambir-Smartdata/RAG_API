# Liami.AI Core Services and Pinned Versions

This document lists the core and supporting services for **Liami.AI**, why each service is used for Liami.AI's real workflows, its software license, and its pinned version and container image.

All services run inside a private, closed network with no outside internet access so client data never leaves the server.

---

## 1. Pinned Version and Container Image List

> **Note on development testing:** The current local development setup runs LibreChat (`v0.8.9`), local RAG API, MongoDB (`8.0.20`), Meilisearch (`v1.35.1`), `pgvector` (`0.8.0-pg15-trixie`), Ollama, and Hugging Face TEI (`cpu-1.8`). The remaining pinned services and upgraded production tags below still need a full-stack test together on a Docker development host.

| Role | Service | Pinned Version | Container Image / Model | License | Dev Status in Repo |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Chat App** | LibreChat | `v0.8.9` | `registry.librechat.ai/librechat-ai/librechat:v0.8.9` | MIT | In local setup (custom local build) |
| **Model Gateway** | LiteLLM Proxy | `v1.113.5` | `ghcr.io/berriai/litellm:v1.113.5` | MIT (core) | Pending full-stack dev test |
| **AI Model Server (Prod)** | vLLM | `v0.35.0` | `vllm/vllm-openai:v0.35.0` | Apache-2.0 | Pending full-stack dev test |
| **AI Model Server (Pilot)** | Ollama | `0.40.23` | `docker.io/ollama/ollama:0.40.23` | MIT | In local setup (`:latest`) |
| **Document Search Bridge** | LibreChat RAG API | `v0.9.1` | `ghcr.io/librechat-ai/librechat-rag-api-dev-lite:v0.9.1` | MIT | In local setup (custom local build on `python:3.12-slim`) |
| **Embeddings & Reranker** | Hugging Face TEI + `bge-reranker-v2-m3` + `nomic-embed-text-v2-moe` | `cpu-1.10` (`1.10` GPU) | `ghcr.io/huggingface/text-embeddings-inference:cpu-1.10` | Apache-2.0 | In local setup (`cpu-1.8`) |
| **Document Reader** | Docling (`docling-serve`) | `v1.43.0` | `ghcr.io/docling-project/docling-serve-cpu:v1.43.0` | MIT | Pending full-stack dev test |
| **App & Vector Database** | PostgreSQL + pgvector | PG `17` / `0.8.7` | `docker.io/pgvector/pgvector:0.8.7-pg17` | PostgreSQL License | In local setup (`0.8.0-pg15-trixie`) |
| **Chat Database** | MongoDB Community | `8.0.40` | `docker.io/library/mongo:8.0.40` | SSPL v1 | In local setup (`8.0.20`) |
| **Chat Search** | Meilisearch | `v1.60.1` | `docker.io/getmeili/meilisearch:v1.60.1` | MIT (core) | In local setup (`v1.35.1`) |
| **Cache & Rate Limits** | Redis | `8.12.1` | `docker.io/library/redis:8.12.1-alpine` | AGPLv3 / RSALv2 / SSPLv1 | Pending full-stack dev test |
| **AI Safety Filter** | Meta Llama Guard | `Llama-Guard-3-8B` | Served via `vllm/vllm-openai:v0.35.0` (`meta-llama/Llama-Guard-3-8B`) | Llama 3.1 Community License | Pending full-stack dev test |
| **Virus Scanner** | ClamAV | `1.5.5` | `docker.io/clamav/clamav:1.5.5-alpine` | GPLv2 | Pending full-stack dev test |
| **Local Tool Server** | FastMCP | `4.x` (pin exact Python package version) | Built on `python:3.12-slim` | Apache-2.0 | Pending full-stack dev test |
| **Voice to Text** | Speaches + Faster-Whisper | `0.8.3` | `ghcr.io/speaches-ai/speaches:0.8.3-cuda` (or `0.8.3-cpu`) | MIT | Pending full-stack dev test |
| **Web Proxy & HTTPS** | Traefik | `v3.8.2` | `docker.io/library/traefik:v3.8.2` | MIT | Pending full-stack dev test |
| **Metrics & Dashboards** | Prometheus + Grafana | `v3.17.0` / `v13.4.0` | `docker.io/prom/prometheus:v3.17.0` & `docker.io/grafana/grafana:13.4.0` | Apache-2.0 / AGPLv3 | Pending full-stack dev test |

---

## 2. Service Decision Notes

### 1. LibreChat (`v0.8.9`)
* **What it does:** Runs the main Liami.AI chat website, admin settings, user sign-in, two-step verification, and assistant tools.
* **Why it was chosen:** Liami.AI needs a private chat app that each customer (such as a healthcare group) can run in separate facility workspaces with its own logo, local fonts, and no public self-signup. LibreChat supports Liami.AI's ready-made nursing-home assistants (like Policy Writer, Incident Report Summarizer, Family Letters, Medicaid Letters, Shift Handoff, and Staffing Calculator), custom no-code assistants, admin-created accounts with offline 2FA, and local document search.
* **License:** MIT License.

### 2. LiteLLM Proxy (`v1.113.5`)
* **What it does:** Sits between LibreChat and the AI models to send requests to the right model, check API keys, and count token use.
* **Why it was chosen:** Liami.AI turns off outside AI by default and shares local GPU servers across facilities. LiteLLM routes each task to either the main ~30B model or the smaller 4–8B fast model (for quick tasks and chat titles), gives each facility its own API key (counted as 1 license), enforces group model access and token limits, and keeps usage logs local.
* **License:** MIT License for the open-source core (do not enable `enterprise/` features).

### 3. vLLM (`v0.35.0`) and Ollama (`0.40.23` for Pilot)
* **What it does:** Runs local AI language models on the server's GPU and answers requests over a fast local API.
* **Why it was chosen:** Liami.AI V1 includes unlimited normal usage per licensed user, so many staff across different facilities use the same GPU server at once. vLLM handles many simultaneous chats smoothly on 96 GB or dual-GPU servers without slowing down. During early small-scale pilot setups, Ollama runs the local models simply on a single server before switching to vLLM.
* **License:** vLLM is Apache-2.0; Ollama is MIT License (each model's own weights also follow its model license).

### 4. LibreChat RAG API (`v0.9.1`)
* **What it does:** Reads uploaded files, breaks them into smaller text pieces, saves them in the vector database, and fetches matching sections when users ask questions.
* **Why it was chosen:** Liami.AI includes read-only industry knowledge sets (Care, Counsel, Campus, Vault) alongside each facility's own files in English, Spanish, Hebrew, Russian, Yiddish, and Haitian Creole. This service splits long protocols and legal files into child pieces (under 450 tokens with 15% overlap to fit the 512-token embedding limit) while keeping full parent sections as plain text, and filters every search by `facility_id` and `client_id`.
* **License:** MIT License.

### 5. Hugging Face TEI (`cpu-1.10` / `1.10`) with `bge-reranker-v2-m3` and `nomic-embed-text-v2-moe`
* **What it does:** Hosts local AI models that turn document text into search vectors (`nomic-embed-text-v2-moe`) and sort search matches by how well they fit the question (`bge-reranker-v2-m3`).
* **Why it was chosen:** Liami.AI Care, Counsel, Campus, and Vault users search complex medical rules, legal articles, and school plans in up to six languages. `nomic-embed-text-v2-moe` handles multilingual text within a 512-token limit, and `bge-reranker-v2-m3` checks the top matches locally so weak matches are dropped instead of letting the AI guess.
* **License:** Apache-2.0 (for TEI, `bge-reranker-v2-m3`, and `nomic-embed-text-v2-moe`).

### 6. Docling (`v1.43.0`)
* **What it does:** Pulls clean text, headings, and tables out of PDFs, Word documents, and spreadsheets.
* **Why it was chosen:** Liami.AI staff upload CMS survey manuals, treatment guides, contracts, court rules, and Excel sheets. Docling keeps section titles and tables in order locally so each industry pack (Care structural sections, Counsel laws and articles, Campus chapters, Vault Markdown headings) chunks cleanly and cites the exact document and page.
* **License:** MIT License.

### 7. PostgreSQL + pgvector (`0.8.7-pg17`)
* **What it does:** Stores structured app data (clients, facilities, users, license counts, audit records) and AI search vectors in one database.
* **Why it was chosen:** Liami.AI isolates each facility by default and allows clients to share knowledge only across chosen facilities. Keeping vectors and `facility_id` / `client_id` metadata in PostgreSQL lets each facility have its own clean database that can be fully wiped on "Delete Everything", after a 14-day trial ends, or 30 days after access stops. It also stores LiteLLM keys and usage logs.
* **License:** PostgreSQL License.

### 8. MongoDB (`8.0.40`)
* **What it does:** Stores user accounts, chat threads, messages, ready-made and custom assistants, and instance settings.
* **Why it was chosen:** LibreChat uses MongoDB as its main database. Giving each isolated facility (or shared client group) its own MongoDB database ensures chat history, custom prompts, and query logs stay separate between customers.
* **License:** Server Side Public License (SSPL v1).

### 9. Meilisearch (`v1.60.1`)
* **What it does:** Searches past chats and messages quickly, even when words have small spelling errors.
* **Why it was chosen:** Staff need to find old letters, incident summaries, and policy drafts fast. Meilisearch plugs directly into LibreChat, supports keyword matching across Liami.AI's languages (including Hebrew and Yiddish text normalization), and stays separate per facility so it can be erased cleanly when needed.
* **License:** MIT License for Community Edition core (do not enable enterprise BUSL-1.1 features).

### 10. Redis (`8.12.1-alpine`)
* **What it does:** Keeps fast, shared counters and short-lived data in memory.
* **Why it was chosen:** Liami.AI enforces login limits, message rate limits, user and group token quotas in LiteLLM, and safe background task locking across app workers without sending data outside the server.
* **License:** Tri-licensed under AGPLv3, RSALv2, or SSPLv1 (use under AGPLv3 or review terms with legal).

### 11. Meta Llama Guard (`Llama-Guard-3-8B`)
* **What it does:** Checks user messages and AI replies locally to block harmful or banned content before the main AI answers.
* **Why it was chosen:** Liami.AI requires an always-on safety filter that admins cannot turn off (blocking pornography, illegal acts, and harm, plus default blocks on copyright copying and immodest content, and locked pack rules like Care's no-diagnosis and no-dosing rule). Running Llama Guard locally blocks unsafe requests before the main model runs, logs every block for admins, and works offline across languages.
* **License:** Llama 3.1 Community License (free under 700 million monthly active users; must follow Meta's Acceptable Use Policy).

### 12. ClamAV (`1.5.5-alpine`)
* **What it does:** Scans every uploaded file for viruses and malware before Liami.AI opens or indexes it.
* **Why it was chosen:** Users upload PDFs, spreadsheets, and batch data files (CSV, HL7, FHIR) into facility workspaces. ClamAV scans files locally using offline virus database updates so bad files cannot infect the server or enter a facility's knowledge base.
* **License:** GPLv2.

### 13. FastMCP (`4.x`)
* **What it does:** Builds local MCP tool servers so AI assistants can run approved Python code and read internal systems safely.
* **Why it was chosen:** Liami.AI must do exact math and Excel/CSV work by running real Python code (for Staffing Calculator and Spreadsheet Helper) instead of letting the AI guess numbers, and must connect in read-only mode to internal platforms (Onevro, Eligibility Platform, EverLink) over the local network. FastMCP connects these local tools to LibreChat with no internet access.
* **License:** Apache-2.0.

### 14. Speaches with Faster-Whisper (`0.8.3`)
* **What it does:** Converts voice recordings into text on the local server using an OpenAI-style speech API.
* **Why it was chosen:** Liami.AI lets staff dictate notes instead of typing (such as turning spoken nursing-home shift notes into Incident Reports) while keeping all audio on Liami.AI's own server. Speaches runs Faster-Whisper (`large-v3-turbo`) locally for English, Spanish, and Russian, and can host local Hebrew speech models with zero cloud audio uploads.
* **License:** MIT License (for Speaches and Faster-Whisper; extra language speech models carry their own licenses).

### 15. Traefik (`v3.8.2`)
* **What it does:** Directs web traffic to each facility's workspace and handles HTTPS encryption.
* **Why it was chosen:** Liami.AI gives each facility its own private web address (such as `goshen.topaz.liami.ai` or `*.liami.internal`) and blocks public internet certificate services like Let's Encrypt. Traefik routes per-facility traffic, streams live chat replies, and serves Private CA TLS certificates inside the closed network.
* **License:** MIT License.

### 16. Prometheus (`v3.17.0`) and Grafana (`v13.4.0`)
* **What it does:** Prometheus gathers server, container, and GPU metrics; Grafana shows status charts and sends local alerts.
* **Why it was chosen:** Because Liami.AI offers unlimited normal usage per licensed user, operators must watch GPU memory (VRAM), temperature, queue length, facility uptime, and nightly backups so response times stay fast—all inside the private network without outside monitoring tools.
* **License:** Prometheus is Apache-2.0; Grafana is AGPLv3.
