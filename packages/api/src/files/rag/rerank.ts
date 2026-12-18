import type axios from 'axios';
import type { logAxiosError } from '~/utils/axios';
import { outboundRequestBudget } from '~/utils/timeouts';

export const DEFAULT_RAG_RERANK_MODEL = 'BAAI/bge-reranker-v2-m3';
export const DEFAULT_RAG_RERANK_TOP_K = 15;
export const NO_CONFIDENT_RAG_MATCH_MESSAGE =
  'No results met the clinical reranker confidence threshold. Return no answer rather than guessing from a weak match.';

export interface RagRerankConfig {
  url: string;
  model: string;
  apiKey?: string;
  topK?: number;
  topN?: number;
  minScore?: number;
}

export interface RerankEntry {
  index: number;
  score: number;
}

export interface RerankedItem<T> {
  item: T;
  score: number;
}

function parsePositiveInt(value: string | undefined): number | undefined {
  if (!value) {
    return undefined;
  }
  const parsed = Number.parseInt(value, 10);
  if (!Number.isInteger(parsed) || parsed <= 0) {
    return undefined;
  }
  return parsed;
}

function parseMinScore(value: string | undefined): number | undefined {
  if (!value) {
    return undefined;
  }
  const parsed = Number(value.trim());
  if (!Number.isFinite(parsed) || parsed <= 0 || parsed > 1) {
    return undefined;
  }
  return parsed;
}

function buildRerankEndpoint(baseUrl: string): string {
  const trimmed = baseUrl.trim().replace(/\/+$/, '');
  return trimmed.endsWith('/rerank') ? trimmed : `${trimmed}/rerank`;
}

/** Resolves optional RAG reranker settings from environment variables. */
export function resolveRagRerankConfig(
  env: Record<string, string | undefined>,
): RagRerankConfig | undefined {
  const url = env.RAG_RERANK_URL?.trim();
  if (!url) {
    return undefined;
  }
  const model = env.RERANKER_MODEL?.trim() || DEFAULT_RAG_RERANK_MODEL;
  const apiKey = env.RAG_RERANK_API_KEY?.trim() || undefined;
  const minScore = parseMinScore(env.RAG_RERANK_MIN_SCORE);
  return {
    url,
    model,
    apiKey,
    topK: parsePositiveInt(env.RAG_RERANK_TOP_K),
    topN: parsePositiveInt(env.RAG_RERANK_TOP_N),
    ...(minScore !== undefined && { minScore }),
  };
}

function parseRerankResponse(data: unknown, length: number): RerankEntry[] | null {
  if (!Array.isArray(data)) {
    return null;
  }
  const entries: RerankEntry[] = [];
  const seen = new Set<number>();
  for (const raw of data) {
    if (raw == null || typeof raw !== 'object') {
      return null;
    }
    const { index, score } = raw as { index?: unknown; score?: unknown };
    if (
      typeof index !== 'number' ||
      !Number.isInteger(index) ||
      index < 0 ||
      index >= length ||
      typeof score !== 'number' ||
      !Number.isFinite(score)
    ) {
      return null;
    }
    if (seen.has(index)) {
      continue;
    }
    seen.add(index);
    entries.push({ index, score });
  }
  return entries.sort((a, b) => b.score - a.score);
}

/**
 * Reranks candidate passages against `query` using a Hugging Face TEI `/rerank` endpoint
 * (for example, `BAAI/bge-reranker-v2-m3`).
 * Returns `null` when reranking is disabled, skipped, or fails so callers can preserve
 * their original vector-distance ordering.
 */
export async function rerankDocuments<T>({
  query,
  items,
  getText,
  config,
  timeoutMs,
  httpClient,
  logAxiosError,
}: {
  query: string;
  items: readonly T[];
  getText: (item: T) => string;
  config?: RagRerankConfig;
  timeoutMs: number;
  httpClient: Pick<typeof axios, 'post'>;
  logAxiosError: typeof logAxiosError;
}): Promise<RerankedItem<T>[] | null> {
  const hasMinScore = config?.minScore !== undefined;
  const minItems = hasMinScore ? 1 : 2;
  if (!config?.url?.trim() || items.length < minItems) {
    return null;
  }
  const texts = items.map(getText);
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    Accept: 'application/json',
  };
  if (config.apiKey) {
    headers.Authorization = `Bearer ${config.apiKey}`;
  }
  try {
    const response = await httpClient.post<unknown>(
      buildRerankEndpoint(config.url),
      { query, texts, truncate: true },
      {
        headers,
        ...outboundRequestBudget(timeoutMs, 'ragMs'),
      },
    );
    const ranked = parseRerankResponse(response.data, items.length);
    if (!ranked || ranked.length === 0) {
      return null;
    }
    const filtered =
      config.minScore !== undefined
        ? ranked.filter(({ score }) => score >= config.minScore!)
        : ranked;
    return filtered.map(({ index, score }) => ({ item: items[index], score }));
  } catch (error) {
    logAxiosError({
      message: `Error encountered while reranking RAG results with ${config.model}`,
      error,
    });
    return null;
  }
}
