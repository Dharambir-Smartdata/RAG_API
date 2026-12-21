import os from 'node:os';
import fs from 'node:fs';
import path from 'node:path';
import { ContentTypes } from 'librechat-data-provider';
import {
  logRagInfo,
  logRagLlmResponse,
  logRagUserQuery,
  previewRagText,
  writeRagPipelineFileLog,
} from './log';

describe('RAG pipeline logging helpers', () => {
  const originalPreview = process.env.RAG_LOG_PREVIEW_CHARS;
  const originalLogDir = process.env.RAG_LOG_DIR;

  afterEach(() => {
    if (originalPreview === undefined) {
      delete process.env.RAG_LOG_PREVIEW_CHARS;
    } else {
      process.env.RAG_LOG_PREVIEW_CHARS = originalPreview;
    }
    if (originalLogDir === undefined) {
      delete process.env.RAG_LOG_DIR;
    } else {
      process.env.RAG_LOG_DIR = originalLogDir;
    }
  });

  it('normalizes whitespace and truncates previews to the configured limit', () => {
    expect(previewRagText('  hello   world  ')).toBe('hello world');
    expect(previewRagText('a'.repeat(20), 10)).toBe('aaaaaaaaaa...(+10 chars)');
    expect(previewRagText('a'.repeat(20), 0)).toBe('a'.repeat(20));
  });

  it('falls back from info to debug for partial logger mocks', () => {
    const debug = jest.fn();
    logRagInfo({ debug }, 'test message', { count: 2 });
    expect(debug).toHaveBeenCalledWith('test message', { count: 2 });

    const info = jest.fn();
    logRagInfo({ info, debug }, 'info message', { count: 3 });
    expect(info).toHaveBeenCalledWith('info message', { count: 3 });
  });

  it('logs user query with attachment metadata', () => {
    const info = jest.fn();
    logRagUserQuery({
      conversationId: 'conv-1',
      messageId: 'msg-1',
      userId: 'user-1',
      endpoint: 'agents',
      model: 'gemini-2.5-flash',
      query: 'What is the metformin dosage?',
      attachments: [{ file_id: 'file-1', filename: 'metformin.pdf' }],
      promptTokens: 42,
      logger: { info },
    });

    expect(info).toHaveBeenCalledWith('[RAG Pipeline] User query', {
      conversationId: 'conv-1',
      messageId: 'msg-1',
      userId: 'user-1',
      endpoint: 'agents',
      model: 'gemini-2.5-flash',
      promptTokens: 42,
      attachmentCount: 1,
      files: [{ fileId: 'file-1', filename: 'metformin.pdf' }],
      queryChars: 28,
      query: 'What is the metformin dosage?',
    });
  });

  it('logs LLM response text and tool-call summaries from agent content parts', () => {
    const info = jest.fn();
    logRagLlmResponse({
      conversationId: 'conv-1',
      messageId: 'msg-2',
      parentMessageId: 'msg-1',
      endpoint: 'agents',
      model: 'gemini-2.5-flash',
      content: [
        {
          type: ContentTypes.TOOL_CALL,
          tool_call: { name: 'file_search', output: 'File: metformin.pdf\nRelevance: 0.91' },
        },
        {
          type: ContentTypes.TEXT,
          text: 'The standard starting dose is 500 mg.',
        },
      ],
      promptTokens: 120,
      completionTokens: 15,
      elapsedMs: 412,
      logger: { info },
    });

    expect(info).toHaveBeenCalledWith('[RAG Pipeline] LLM response', {
      conversationId: 'conv-1',
      messageId: 'msg-2',
      parentMessageId: 'msg-1',
      endpoint: 'agents',
      model: 'gemini-2.5-flash',
      promptTokens: 120,
      completionTokens: 15,
      elapsedMs: 412,
      toolCalls: [
        {
          name: 'file_search',
          outputPreview: 'File: metformin.pdf Relevance: 0.91',
        },
      ],
      responseChars: 37,
      response: 'The standard starting dose is 500 mg.',
    });
  });

  it('appends human-readable stage records to rag-pipeline-YYYY-MM-DD.log when RAG_LOG_DIR is set', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'rag-log-test-'));
    try {
      process.env.RAG_LOG_DIR = tmpDir;
      writeRagPipelineFileLog('RERANKING', {
        rerankedIndexOrder: [2, 0, 1],
        acceptedIndexes: [2, 0],
        droppedIndexes: [1],
      });
      const files = fs.readdirSync(tmpDir);
      expect(files).toHaveLength(1);
      expect(files[0]).toMatch(/^rag-pipeline-\d{4}-\d{2}-\d{2}\.log$/);
      const content = fs.readFileSync(path.join(tmpDir, files[0]), 'utf8');
      expect(content).toContain('[LIBRECHAT] [RERANKING]');
      expect(content).toContain('"rerankedIndexOrder"');
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
