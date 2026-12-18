import {
  DEFAULT_RAG_RERANK_MODEL,
  rerankDocuments,
  resolveRagRerankConfig,
} from './rerank';

describe('resolveRagRerankConfig', () => {
  it('returns undefined when RAG_RERANK_URL is missing or blank', () => {
    expect(resolveRagRerankConfig({})).toBeUndefined();
    expect(resolveRagRerankConfig({ RAG_RERANK_URL: '   ' })).toBeUndefined();
  });

  it('defaults model to BAAI/bge-reranker-v2-m3 and parses optional fields', () => {
    expect(
      resolveRagRerankConfig({
        RAG_RERANK_URL: ' http://host.docker.internal:8081 ',
        RAG_RERANK_API_KEY: ' secret ',
        RAG_RERANK_TOP_K: '20',
        RAG_RERANK_TOP_N: '6',
        RAG_RERANK_MIN_SCORE: '0.75',
      }),
    ).toEqual({
      url: 'http://host.docker.internal:8081',
      model: DEFAULT_RAG_RERANK_MODEL,
      apiKey: 'secret',
      topK: 20,
      topN: 6,
      minScore: 0.75,
    });
  });

  it('ignores non-positive or non-numeric topK and topN values', () => {
    expect(
      resolveRagRerankConfig({
        RAG_RERANK_URL: 'http://rerank:80',
        RERANKER_MODEL: 'custom/reranker',
        RAG_RERANK_TOP_K: '0',
        RAG_RERANK_TOP_N: 'abc',
      }),
    ).toEqual({
      url: 'http://rerank:80',
      model: 'custom/reranker',
      apiKey: undefined,
      topK: undefined,
      topN: undefined,
    });
  });
});

describe('rerankDocuments', () => {
  it('skips the HTTP call when disabled or given fewer than two candidates', async () => {
    const post = jest.fn();
    const logAxiosError = jest.fn();

    expect(
      await rerankDocuments({
        query: 'q',
        items: ['a', 'b'],
        getText: (item) => item,
        config: undefined,
        timeoutMs: 5_000,
        httpClient: { post } as never,
        logAxiosError,
      }),
    ).toBeNull();

    expect(
      await rerankDocuments({
        query: 'q',
        items: ['only one'],
        getText: (item) => item,
        config: { url: 'http://rerank:80', model: DEFAULT_RAG_RERANK_MODEL },
        timeoutMs: 5_000,
        httpClient: { post } as never,
        logAxiosError,
      }),
    ).toBeNull();

    expect(post).not.toHaveBeenCalled();
  });

  it('posts to /rerank, attaches optional bearer auth, and returns items sorted by score', async () => {
    const post = jest.fn().mockResolvedValue({
      data: [
        { index: 1, score: 0.92 },
        { index: 0, score: 0.14 },
        { index: 1, score: 0.5 },
      ],
    });
    const logAxiosError = jest.fn();

    const result = await rerankDocuments({
      query: 'refund policy',
      items: [{ text: 'shipping info' }, { text: '30 day full refund' }],
      getText: (item) => item.text,
      config: {
        url: 'http://rerank:80/',
        model: DEFAULT_RAG_RERANK_MODEL,
        apiKey: 'tok',
      },
      timeoutMs: 5_000,
      httpClient: { post } as never,
      logAxiosError,
    });

    expect(post).toHaveBeenCalledWith(
      'http://rerank:80/rerank',
      {
        query: 'refund policy',
        texts: ['shipping info', '30 day full refund'],
        truncate: true,
      },
      expect.objectContaining({
        headers: {
          'Content-Type': 'application/json',
          Accept: 'application/json',
          Authorization: 'Bearer tok',
        },
        timeout: 5_000,
      }),
    );
    expect(result).toEqual([
      { item: { text: '30 day full refund' }, score: 0.92 },
      { item: { text: 'shipping info' }, score: 0.14 },
    ]);
  });

  it('does not double-append /rerank when already present in the URL', async () => {
    const post = jest.fn().mockResolvedValue({
      data: [
        { index: 0, score: 0.8 },
        { index: 1, score: 0.2 },
      ],
    });

    await rerankDocuments({
      query: 'q',
      items: ['a', 'b'],
      getText: (item) => item,
      config: { url: 'http://rerank:80/rerank', model: DEFAULT_RAG_RERANK_MODEL },
      timeoutMs: 5_000,
      httpClient: { post } as never,
      logAxiosError: jest.fn(),
    });

    expect(post.mock.calls[0][0]).toBe('http://rerank:80/rerank');
  });

  it('returns null and logs when the reranker fails or returns malformed data', async () => {
    const failure = new Error('connection refused');
    const post = jest.fn().mockRejectedValueOnce(failure);
    const logAxiosError = jest.fn();

    expect(
      await rerankDocuments({
        query: 'q',
        items: ['a', 'b'],
        getText: (item) => item,
        config: { url: 'http://rerank:80', model: DEFAULT_RAG_RERANK_MODEL },
        timeoutMs: 5_000,
        httpClient: { post } as never,
        logAxiosError,
      }),
    ).toBeNull();
    expect(logAxiosError).toHaveBeenCalledWith({
      message: `Error encountered while reranking RAG results with ${DEFAULT_RAG_RERANK_MODEL}`,
      error: failure,
    });

    post.mockResolvedValueOnce({ data: [{ index: 99, score: 0.9 }] });
    expect(
      await rerankDocuments({
        query: 'q',
        items: ['a', 'b'],
        getText: (item) => item,
        config: { url: 'http://rerank:80', model: DEFAULT_RAG_RERANK_MODEL },
        timeoutMs: 5_000,
        httpClient: { post } as never,
        logAxiosError,
      }),
    ).toBeNull();
  });

  it('scores single items and returns empty array when nothing clears minScore', async () => {
    const post = jest.fn().mockResolvedValueOnce({ data: [{ index: 0, score: 0.42 }] });

    const result = await rerankDocuments({
      query: 'amoxicillin pediatric dosage',
      items: ['unrelated billing note'],
      getText: (item) => item,
      config: { url: 'http://rerank:80', model: DEFAULT_RAG_RERANK_MODEL, minScore: 0.7 },
      timeoutMs: 5_000,
      httpClient: { post } as never,
      logAxiosError: jest.fn(),
    });

    expect(post).toHaveBeenCalledTimes(1);
    expect(result).toEqual([]);
  });
});
