import fs from 'node:fs';
import path from 'node:path';
import { ContentTypes } from 'librechat-data-provider';
import { logger as defaultLogger } from '@librechat/data-schemas';

export interface RagLoggerLike {
  info?: (message: string, meta?: Record<string, unknown>) => void;
  debug?: (message: string, meta?: Record<string, unknown>) => void;
}

type AttachmentSummary = {
  file_id?: string;
  filename?: string;
};

function getPreviewLimit(): number {
  const raw = process.env.RAG_LOG_PREVIEW_CHARS?.trim();
  if (!raw) {
    return 300;
  }
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) ? parsed : 300;
}

function resolveRagLogDir(): string | undefined {
  if (process.env.RAG_LOG_TO_FILE?.trim().toLowerCase() === 'false') {
    return undefined;
  }
  const explicit = process.env.RAG_LOG_DIR?.trim();
  if (explicit) {
    return explicit;
  }
  if (process.env.NODE_ENV === 'test' || process.env.JEST_WORKER_ID !== undefined) {
    return undefined;
  }
  const librechatDir = process.env.LIBRECHAT_LOG_DIR?.trim();
  if (librechatDir) {
    return librechatDir;
  }
  if (fs.existsSync('/app/logs')) {
    return '/app/logs';
  }
  return undefined;
}

/** Appends one human-readable RAG pipeline stage record to `rag-pipeline-YYYY-MM-DD.log`. */
export function writeRagPipelineFileLog(stage: string, details: Record<string, unknown>): void {
  const logDir = resolveRagLogDir();
  if (!logDir) {
    return;
  }
  try {
    fs.mkdirSync(logDir, { recursive: true });
    const now = new Date();
    const dateStamp = now.toISOString().slice(0, 10);
    const logPath = path.join(logDir, `rag-pipeline-${dateStamp}.log`);
    const body = JSON.stringify(details, null, 2);
    const entry = `\n=== [${now.toISOString()}] [LIBRECHAT] [${stage}] ===\n${body}\n`;
    fs.appendFileSync(logPath, entry, 'utf8');
  } catch {
    // Never break chat or RAG requests if the log directory is read-only.
  }
}

/** Normalizes whitespace and bounds text length for readable RAG pipeline logs. */
export function previewRagText(value: unknown, maxChars?: number): string {
  if (typeof value !== 'string') {
    return '';
  }
  const compact = value.replace(/\s+/g, ' ').trim();
  if (!compact) {
    return '';
  }
  const limit = maxChars ?? getPreviewLimit();
  if (limit <= 0 || compact.length <= limit) {
    return compact;
  }
  return `${compact.slice(0, limit)}...(+${compact.length - limit} chars)`;
}

/** Emits a structured RAG log using `.info` when available, falling back to `.debug`, and writes the file log. */
export function logRagInfo(
  target: RagLoggerLike | undefined,
  message: string,
  meta?: Record<string, unknown>,
  fileStage?: string,
): void {
  const logFn = target?.info ?? target?.debug;
  if (typeof logFn === 'function') {
    if (meta !== undefined) {
      logFn.call(target, message, meta);
    } else {
      logFn.call(target, message);
    }
  }
  if (fileStage && meta) {
    writeRagPipelineFileLog(fileStage, meta);
  }
}

function summarizeContent(content: unknown): {
  text: string;
  toolCalls: Array<{ name?: string; outputPreview?: string }>;
} {
  if (typeof content === 'string') {
    return { text: content, toolCalls: [] };
  }
  if (!Array.isArray(content)) {
    return { text: '', toolCalls: [] };
  }

  const textParts: string[] = [];
  const toolCalls: Array<{ name?: string; outputPreview?: string }> = [];

  for (const part of content) {
    if (!part || typeof part !== 'object') {
      continue;
    }
    const record = part as Record<string, unknown>;
    if (record.type === ContentTypes.TEXT && typeof record.text === 'string') {
      textParts.push(record.text);
      continue;
    }
    if (record.type === ContentTypes.TEXT && record.text && typeof record.text === 'object') {
      const nested = (record.text as { value?: unknown }).value;
      if (typeof nested === 'string') {
        textParts.push(nested);
      }
      continue;
    }
    if (record.type === ContentTypes.TOOL_CALL && record.tool_call && typeof record.tool_call === 'object') {
      const tc = record.tool_call as { name?: unknown; output?: unknown };
      toolCalls.push({
        ...(typeof tc.name === 'string' && { name: tc.name }),
        ...(typeof tc.output === 'string' && { outputPreview: previewRagText(tc.output, 200) }),
      });
    }
  }

  return { text: textParts.join('\n').trim(), toolCalls };
}

/** Logs the incoming user query before LLM/agent execution. */
export function logRagUserQuery({
  conversationId,
  messageId,
  userId,
  endpoint,
  model,
  query,
  attachments,
  promptTokens,
  logger = defaultLogger,
}: {
  conversationId?: string;
  messageId?: string;
  userId?: string;
  endpoint?: string;
  model?: string;
  query?: unknown;
  attachments?: readonly AttachmentSummary[];
  promptTokens?: number;
  logger?: RagLoggerLike;
}): void {
  const queryText = typeof query === 'string' ? query : '';
  const files = (attachments ?? []).map((file) => ({
    fileId: file.file_id,
    filename: file.filename,
  }));

  const meta: Record<string, unknown> = {
    conversationId,
    messageId,
    userId,
    endpoint,
    model,
    promptTokens,
    attachmentCount: files.length,
    ...(files.length > 0 && { files }),
    queryChars: queryText.length,
    query: previewRagText(queryText),
  };

  logRagInfo(logger, '[RAG Pipeline] User query', meta);
  writeRagPipelineFileLog('USER_QUERY', {
    ...meta,
    userQuestion: previewRagText(queryText, 0),
  });
}

/** Logs the completed LLM response and any tool-call summaries (e.g. `file_search`). */
export function logRagLlmResponse({
  conversationId,
  messageId,
  parentMessageId,
  endpoint,
  model,
  text,
  content,
  promptTokens,
  completionTokens,
  elapsedMs,
  logger = defaultLogger,
}: {
  conversationId?: string;
  messageId?: string;
  parentMessageId?: string;
  endpoint?: string;
  model?: string;
  text?: string;
  content?: unknown;
  promptTokens?: number;
  completionTokens?: number;
  elapsedMs?: number;
  logger?: RagLoggerLike;
}): void {
  const summarized = summarizeContent(content);
  const resolvedText =
    typeof text === 'string' && text.trim().length > 0 ? text : summarized.text;

  const meta: Record<string, unknown> = {
    conversationId,
    messageId,
    parentMessageId,
    endpoint,
    model,
    promptTokens,
    completionTokens,
    ...(elapsedMs !== undefined && { elapsedMs }),
    ...(summarized.toolCalls.length > 0 && { toolCalls: summarized.toolCalls }),
    responseChars: resolvedText.length,
    response: previewRagText(resolvedText),
  };

  logRagInfo(logger, '[RAG Pipeline] LLM response', meta);
  writeRagPipelineFileLog('LLM_RESPONSE', {
    ...meta,
    fullResponse: previewRagText(resolvedText, 2000),
  });
}
