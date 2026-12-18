import { createRagContextHandlers } from './context';

const req: { user: { id: string }; config?: { timeouts?: { ragMs?: number } } } = {
  user: { id: 'user-1' },
};
const files = ['a.pdf', 'b.pdf', 'c.pdf'].map((filename, index) => ({
  file_id: `file-${index}`,
  filename,
  type: 'application/pdf',
  embedded: true,
}));

function setup(
  userMessageContent?: string,
  fullContextSetting?: string,
  ragApiUrl = 'http://rag',
  request = req,
) {
  const httpClient = {
    get: jest.fn().mockResolvedValue({ data: 'whole document' }),
    post: jest.fn().mockResolvedValue({ data: [[{ page_content: 'Relevant excerpt' }, 0.1]] }),
  };
  const generateShortLivedToken = jest.fn(() => 'signed-token');
  const isEnabled = jest.fn((setting?: string | boolean | null) => setting === 'true');
  const logAxiosError = jest.fn(() => 'logged');
  const handlers = createRagContextHandlers({
    req: request,
    userMessageContent,
    ragApiUrl,
    fullContextSetting,
    httpClient,
    generateShortLivedToken,
    isEnabled,
    logAxiosError,
  });
  return { handlers, httpClient, generateShortLivedToken, isEnabled, logAxiosError };
}

describe('legacy RAG context', () => {
  it.each(['', ' ', '\t\n ', undefined])(
    'skips searches for a blank message (%j), even across several files',
    async (text) => {
      const { handlers, httpClient } = setup(text);
      for (const file of files) {
        await handlers?.processFile(file);
      }
      expect(await handlers?.createContext()).toBe('');
      expect(httpClient.post).not.toHaveBeenCalled();
      expect(httpClient.get).not.toHaveBeenCalled();
    },
  );

  it('retains the original query and formats valid search results', async () => {
    const { handlers, httpClient } = setup('  what is the deadline?  ');
    await handlers?.processFile(files[0]);
    await handlers?.processFile(files[0]);
    expect(await handlers?.createContext()).toContain('Relevant excerpt');
    expect(httpClient.post).toHaveBeenCalledTimes(1);
    expect(httpClient.post).toHaveBeenCalledWith(
      'http://rag/query',
      { file_id: 'file-0', query: '  what is the deadline?  ', k: 4 },
      {
        headers: { Authorization: 'Bearer signed-token', 'Content-Type': 'application/json' },
        timeout: 30_000,
        signal: expect.any(AbortSignal),
        timeoutErrorMessage: expect.any(String),
      },
    );
  });

  it('bounds RAG queries by the configured timeout', async () => {
    const { handlers, httpClient } = setup('deadline?', undefined, 'http://rag', {
      ...req,
      config: { timeouts: { ragMs: 5_000 } },
    });
    await handlers?.processFile(files[0]);
    await handlers?.createContext();
    expect(httpClient.post.mock.calls[0][2]).toMatchObject({ timeout: 5_000 });
  });

  it('continues to fetch the full document for a blank message in full-context mode', async () => {
    const { handlers, httpClient } = setup('', 'true');
    await handlers?.processFile(files[0]);
    expect(await handlers?.createContext()).toContain('whole document');
    expect(httpClient.post).not.toHaveBeenCalled();
    expect(httpClient.get).toHaveBeenCalledWith('http://rag/documents/file-0/context', {
      headers: { Authorization: 'Bearer signed-token' },
      timeout: 30_000,
      signal: expect.any(AbortSignal),
      timeoutErrorMessage: expect.any(String),
    });
  });

  it('does nothing when RAG is disabled, without looking at the request', () => {
    const { handlers, generateShortLivedToken, isEnabled } = setup('', 'true', '');
    expect(handlers).toBeUndefined();
    expect(generateShortLivedToken).not.toHaveBeenCalled();
    expect(isEnabled).not.toHaveBeenCalled();
  });

  it('preserves failed-request behavior for a nonblank query', async () => {
    const { handlers, httpClient, logAxiosError } = setup('question');
    const failure = new Error('backend unavailable');
    httpClient.post.mockRejectedValueOnce(failure);
    await handlers?.processFile(files[0]);
    await expect(handlers?.createContext()).rejects.toBe(failure);
    expect(logAxiosError).toHaveBeenCalledWith({
      message: 'Error creating context',
      error: failure,
    });
  });

  it('reranks retrieved chunks when rerank config is provided', async () => {
    const httpClient = {
      get: jest.fn(),
      post: jest.fn((url: string) => {
        if (url === 'http://rerank:80/rerank') {
          return Promise.resolve({
            data: [
              { index: 1, score: 0.99 },
              { index: 0, score: 0.1 },
            ],
          });
        }
        return Promise.resolve({
          data: [
            [{ page_content: 'First vector hit' }, 0.1],
            [{ page_content: 'Second vector hit' }, 0.2],
          ],
        });
      }),
    };
    const handlers = createRagContextHandlers({
      req,
      userMessageContent: 'deadline?',
      ragApiUrl: 'http://rag',
      rerank: {
        url: 'http://rerank:80',
        model: 'BAAI/bge-reranker-v2-m3',
        topK: 10,
        topN: 1,
      },
      httpClient,
      generateShortLivedToken: () => 'signed-token',
      isEnabled: (value) => value === 'true',
      logAxiosError: jest.fn(),
    });

    await handlers?.processFile(files[0]);
    const context = await handlers?.createContext();

    expect(httpClient.post).toHaveBeenCalledWith(
      'http://rag/query',
      { file_id: 'file-0', query: 'deadline?', k: 10 },
      expect.any(Object),
    );
    expect(context).toContain('Second vector hit');
    expect(context).not.toContain('First vector hit');
  });

  it('returns no-match message rather than weak fallback when minScore rejects all chunks', async () => {
    const httpClient = {
      get: jest.fn(),
      post: jest.fn((url: string) => {
        if (url === 'http://rerank:80/rerank') {
          return Promise.resolve({ data: [{ index: 0, score: 0.25 }] });
        }
        return Promise.resolve({
          data: [[{ page_content: 'Weak unrelated match' }, 0.3]],
        });
      }),
    };
    const handlers = createRagContextHandlers({
      req,
      userMessageContent: 'contraindications for metformin',
      ragApiUrl: 'http://rag',
      rerank: {
        url: 'http://rerank:80',
        model: 'BAAI/bge-reranker-v2-m3',
        minScore: 0.75,
      },
      filters: { language: 'en', section_type: 'contraindications', access_group: 'care-team' },
      httpClient,
      generateShortLivedToken: () => 'signed-token',
      isEnabled: (value) => value === 'true',
      logAxiosError: jest.fn(),
    });

    await handlers?.processFile(files[0]);
    const context = await handlers?.createContext();

    expect(httpClient.post).toHaveBeenCalledWith(
      'http://rag/query',
      {
        file_id: 'file-0',
        query: 'contraindications for metformin',
        k: 15,
        filters: { language: 'en', section_type: 'contraindications', access_group: 'care-team' },
      },
      expect.any(Object),
    );
    expect(context).toContain('No results met the clinical reranker confidence threshold');
    expect(context).not.toContain('Weak unrelated match');
  });
});
