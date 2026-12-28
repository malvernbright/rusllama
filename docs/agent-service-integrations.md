# Agent Service Integrations

This plan keeps the agent usable without third-party accounts while making connected services opt-in.

## Integration boundary

- Keep provider credentials out of project files and MCP arguments. Store OAuth refresh tokens in the operating system credential store; allow environment variables only for headless deployments.
- Give each connector a read-only default scope. Require a separate explicit confirmation for sending email, editing/deleting files, or triggering an automation.
- Route external actions through an auditable tool-call layer. Show the provider, operation, target, and relevant payload summary before writes.
- Keep MCP servers separately configured and explicitly invoked. Do not expose every discovered tool to the model automatically.

## Google Workspace

1. Register a Google Cloud OAuth client and configure the local redirect URI for the running agent.
2. Implement a shared OAuth token manager with PKCE, refresh, revocation, and OS keyring storage.
3. Add Drive search/download with narrow `drive.readonly` scopes and user-selected folders.
4. Add Docs read/export; treat exported text as RAG input with source URL and modification time.
5. Add Docs create/update only after a preview-and-confirm UI/CLI flow exists.
6. Add Gmail search/read with `gmail.readonly`; draft creation and sending are separate scopes and require confirmation.

## Automation

- Support generic webhooks first: named endpoint, method, selected headers from the OS keyring, JSON schema, timeout, and response-size limit.
- Require a per-action allowlist and confirmation for non-idempotent operations.
- Add n8n or similar adapters through MCP where possible, keeping secrets within that server's credential store.

## Delivery order

1. OAuth/keyring foundation and connector permission model.
2. Read-only Drive and Docs ingestion into the local index.
3. Gmail read/search and explicit draft creation.
4. Confirmed document writes and webhook automation.
5. Broader automation integrations after audit logging and cancellation are in place.

## Current scope

The current CLI provides local document indexing, memory notes, explicit MCP stdio tool calls, and model-assisted document drafting. It does not yet authenticate to Google services or execute MCP tools autonomously.