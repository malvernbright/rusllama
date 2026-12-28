# Agent CLI

The `agent` binary is a separate CLI. Run it from any directory after building or installing it; project paths and the RusLlama data directory are resolved at runtime.

## Chat and retrieval

Start the existing local model server with `rusllama serve`, then use:

```sh
agent chat
agent chat --project
agent index ./project
agent search "where is configuration loaded?"
```

`agent chat --project` adds matching chunks from the last local index and relevant saved memory. Indexing supports text/code formats plus PDF, DOCX, ODT, and PPTX text extraction. PDF extraction requires `pdftotext`; office document extraction requires `pandoc`. Scans skip hidden directories, common build/vendor directories, and symlinks, with limits of 2,000 files, 64 MiB total, and 512 KiB per file. Image OCR is not implemented.

## Memory

```sh
agent memory add "Prefer concise Rust examples"
agent memory list
agent memory list --query Rust
agent memory remove 1
```

Memory is stored locally under `$RUSLLAMA_HOME/agent` or `~/.rusllama/agent`. It is not sent anywhere except as relevant context to the configured model endpoint when chatting.

## MCP

Configure a stdio MCP server and interact with it explicitly:

```sh
agent mcp add image-tools npx -y @example/image-mcp
agent mcp tools image-tools
agent mcp call image-tools generate_image '{"prompt":"..."}'
```

MCP server commands run with the current user's permissions. Only add servers you trust. Tools are not automatically invoked by the model.

## Documents

`agent draft docx "Write a project brief" brief.docx` asks the local model for Markdown and converts it with Pandoc. Formats include DOCX, PDF, PPTX, ODT, HTML, CSV, and XLSX. PDF output requires a Pandoc PDF engine such as LaTeX; XLSX output requires LibreOffice and CSV input. Spreadsheet drafts are requested as CSV first. For deterministic conversion, use `agent generate FORMAT input.md output.ext` (or CSV for XLSX).

## Endpoint

Chat defaults to `http://127.0.0.1:8080/v1`. Override with `--endpoint` and optionally `--model` to use another OpenAI-compatible endpoint. The current CLI sends non-streaming requests.