import { EModelEndpoint, Tools } from 'librechat-data-provider';
import type { logger } from '@librechat/data-schemas';
import type axios from 'axios';
import type { FileCitationSelectionConfig, selectFileCitationSources } from '../citations';
import type { logAxiosError } from '~/utils/axios';
import type { ClinicalChunkMetadata, RagQueryFilters } from './clinical';
import type { RagRerankConfig } from './rerank';
import { getOutboundTimeoutMs, outboundRequestBudget } from '~/utils/timeouts';
import { formatClinicalPassage, selectRerankedItems } from './clinical';
import { logRagInfo, previewRagText } from './log';
import {
  DEFAULT_RAG_RERANK_TOP_K,
  NO_CONFIDENT_RAG_MATCH_MESSAGE,
  rerankDocuments,
} from './rerank';

type SearchFile = { file_id: string; filename?: string; fromAgent?: boolean };
type FileSearchResult = [
  string,
  { file_search: { sources: FileSearchSource[]; fileCitations: boolean } } | undefined,
];

type FileSearchSource = {
  type: string;
  fileId: string;
  content: string;
  fileName?: string;
  relevance: number;
  pages: number[];
  pageRelevance: { [page: number]: number };
};

interface SearchHit {
  page_content: string;
  metadata: ClinicalChunkMetadata & { source: string; page?: number | string | null };
}

type SearchResults = [SearchHit, number][];

interface SearchOptions {
  query?: string;
  userId: string;
  files: readonly SearchFile[];
  entity_id?: string;
  fileCitations: boolean;
  appConfig?: {
    endpoints?: Partial<Record<EModelEndpoint, FileCitationSelectionConfig>>;
    timeouts?: { ragMs?: number };
  };
  ragApiUrl?: string;
  rerank?: RagRerankConfig;
  filters?: RagQueryFilters;
  httpClient: Pick<typeof axios, 'post'>;
  generateShortLivedToken: (userId: string) => string;
  logAxiosError: typeof logAxiosError;
  selectFileCitationSources: typeof selectFileCitationSources;
  logger: Pick<typeof logger, 'debug'> & Partial<Pick<typeof logger, 'info'>>;
}

/** Mirrors the client's attachment matching, which links a source to a file by this key. */
const nameKey = (name: string) => name.toLowerCase().replace(/[^a-z0-9.]/g, '');

/**
 * Names each searched file after its record. RAG's `source` is the path the file was embedded
 * from, which for a provisioned file is a temp copy, so it stays only as the fallback for a file
 * without a name or one whose name another searched file shares.
 */
function resolveNames(files: readonly SearchFile[]): Map<string, string> {
  const owners = new Map<string, Set<string>>();
  for (const file of files) {
    if (!file.filename) {
      continue;
    }
    const key = nameKey(file.filename);
    owners.set(key, (owners.get(key) ?? new Set()).add(file.file_id));
  }
  const names = new Map<string, string>();
  for (const file of files) {
    if (file.filename && owners.get(nameKey(file.filename))?.size === 1) {
      names.set(file.file_id, file.filename);
    }
  }
  return names;
}

/** Executes a file-search tool call without sending malformed queries to RAG API. */
export async function executeFileSearchQuery({
  query,
  userId,
  files,
  entity_id,
  fileCitations,
  appConfig,
  ragApiUrl,
  rerank,
  filters,
  httpClient,
  generateShortLivedToken,
  logAxiosError,
  selectFileCitationSources,
  logger,
}: SearchOptions): Promise<FileSearchResult> {
  if (files.length === 0) {
    return ['No files to search. Instruct the user to add files for the search.', undefined];
  }
  if (typeof query !== 'string' || query.trim().length === 0) {
    return ['A non-empty query is required to search the files.', undefined];
  }
  const jwtToken = generateShortLivedToken(userId);
  if (!jwtToken) {
    return ['There was an error authenticating the file search request.', undefined];
  }

  const startedAt = Date.now();
  const queryK = rerank?.url?.trim() ? (rerank.topK ?? DEFAULT_RAG_RERANK_TOP_K) : 5;
  logRagInfo(logger, '[RAG Pipeline] File search query started', {
    userId,
    ...(entity_id && { entityId: entity_id }),
    query: previewRagText(query),
    fileCount: files.length,
    files: files.map((file) => ({
      fileId: file.file_id,
      filename: file.filename,
      fromAgent: Boolean(file.fromAgent),
    })),
    queryK,
    ...(filters && { filters }),
    rerankEnabled: Boolean(rerank?.url?.trim()),
  });

  const createQueryBody = (file: SearchFile) => {
    const body: {
      file_id: string;
      query: string;
      k: number;
      entity_id?: string;
      filters?: RagQueryFilters;
    } = {
      file_id: file.file_id,
      query,
      k: queryK,
      ...(filters && { filters }),
    };
    // Only agent knowledge-base files carry entity_id. User attachments must stay user-scoped.
    if (!entity_id || file.fromAgent !== true) {
      return body;
    }
    body.entity_id = entity_id;
    logger.debug(`[${Tools.file_search}] RAG API /query body`, body);
    return body;
  };

  const timeout = getOutboundTimeoutMs(appConfig, 'ragMs');
  const queryPromises = files.map((file) =>
    httpClient
      .post<SearchResults>(`${ragApiUrl}/query`, createQueryBody(file), {
        headers: {
          Authorization: `Bearer ${jwtToken}`,
          'Content-Type': 'application/json',
        },
        ...outboundRequestBudget(timeout, 'ragMs'),
      })
      .then((result) => ({ data: result.data, file_id: file.file_id }))
      .catch((error) => {
        logAxiosError({
          message: 'Error encountered in `file_search` while querying file',
          error,
        });
        return null;
      }),
  );

  const results = await Promise.all(queryPromises);
  const validResults = results.filter((result) => result !== null);

  if (validResults.length === 0) {
    logRagInfo(logger, '[RAG Pipeline] File search returned no valid RAG responses', {
      query: previewRagText(query),
      elapsedMs: Date.now() - startedAt,
    });
    return ['No results found or errors occurred while searching the files.', undefined];
  }

  const names = resolveNames(files);
  const rawHitCount = validResults.reduce((sum, result) => sum + result.data.length, 0);
  /* RAG returns a passage once for every stored copy of its file the query may read: the
   * requesting user's own copy beside the agent's, a second copy an earlier version embedded
   * under the same namespace, or one file searched twice. The copies hold the same text, so
   * the closest stands for the passage and the cap counts distinct passages. */
  const seen = new Set<string>();
  const dedupedResults = validResults
    .flatMap((result) =>
      result.data.map(([docInfo, distance]) => ({
        filename: names.get(result.file_id) ?? docInfo.metadata.source.split('/').pop(),
        content: formatClinicalPassage(docInfo.page_content, docInfo.metadata),
        distance,
        relevance: 1.0 - distance,
        file_id: result.file_id,
        page:
          typeof docInfo.metadata.page === 'number' &&
          Number.isInteger(docInfo.metadata.page) &&
          docInfo.metadata.page >= 0
            ? docInfo.metadata.page + 1
            : null,
      })),
    )
    .sort((a, b) => a.distance - b.distance)
    .filter((result) => {
      const key = JSON.stringify([result.file_id, result.page, result.content]);
      if (seen.has(key)) {
        return false;
      }
      seen.add(key);
      return true;
    });

  logRagInfo(
    logger,
    '[RAG Pipeline] Retrieved chunks from RAG API',
    {
      query: previewRagText(query, 0),
      validFilesCount: validResults.length,
      rawHitCount,
      dedupedCount: dedupedResults.length,
      chunks: dedupedResults.map((result, index) => ({
        preRerankIndex: index,
        rank: index + 1,
        fileId: result.file_id,
        filename: result.filename,
        page: result.page,
        distance: Number(result.distance.toFixed(4)),
        relevance: Number(result.relevance.toFixed(4)),
        preview: previewRagText(result.content, 200),
      })),
    },
    'RETRIEVED_CHUNKS_FOR_FILE_SEARCH',
  );

  const reranked = await rerankDocuments({
    query,
    items: dedupedResults,
    getText: (item) => item.content,
    config: rerank,
    timeoutMs: timeout,
    httpClient,
    logAxiosError,
    logger,
  });

  const maxResults = rerank?.topN ?? 10;
  const { confident, items: selected } = selectRerankedItems({
    reranked,
    fallback: dedupedResults,
    rerank,
    maxItems: maxResults,
    mapFallback: (item) => ({ item, score: item.relevance }),
  });

  if (!confident) {
    logRagInfo(logger, '[RAG Pipeline] File search rejected by reranker confidence threshold', {
      query: previewRagText(query),
      minScore: rerank?.minScore,
      elapsedMs: Date.now() - startedAt,
    });
    return [NO_CONFIDENT_RAG_MATCH_MESSAGE, undefined];
  }

  const formattedResults = selected.map(({ item, score }) => ({
    ...item,
    relevance: score,
  }));

  if (formattedResults.length === 0) {
    logRagInfo(logger, '[RAG Pipeline] File search returned 0 selected chunks', {
      query: previewRagText(query),
      elapsedMs: Date.now() - startedAt,
    });
    return [
      'No content found in the files. The files may not have been processed correctly or you may need to refine your query.',
      undefined,
    ];
  }

  const sources = formattedResults.map((result) => ({
    type: 'file',
    fileId: result.file_id,
    content: result.content,
    fileName: result.filename,
    relevance: result.relevance,
    pages: result.page ? [result.page] : [],
    pageRelevance: result.page ? { [result.page]: result.relevance } : {},
  }));

  const citationConfig = appConfig?.endpoints?.[EModelEndpoint.agents];
  const citationSources = fileCitations ? selectFileCitationSources(sources, citationConfig) : [];
  const formattedString = formattedResults
    .map((result, index) => {
      const citationIndex = citationSources.indexOf(sources[index]);
      return `File: ${result.filename}${
        citationIndex >= 0 ? `\nAnchor: \\ue202turn0file${citationIndex} (${result.filename})` : ''
      }\nRelevance: ${result.relevance.toFixed(4)}\nContent: ${result.content}\n`;
    })
    .join('\n---\n');

  logRagInfo(
    logger,
    '[RAG Pipeline] File search completed',
    {
      query: previewRagText(query, 0),
      selectedCount: formattedResults.length,
      citationCount: citationSources.length,
      outputChars: formattedString.length,
      elapsedMs: Date.now() - startedAt,
      selectedChunks: formattedResults.map((result, index) => ({
        rank: index + 1,
        fileId: result.file_id,
        filename: result.filename,
        page: result.page,
        score: Number(result.relevance.toFixed(4)),
        preview: previewRagText(result.content, 200),
      })),
    },
    'FINAL_CHUNKS_TO_LLM',
  );

  return [formattedString, { [Tools.file_search]: { sources, fileCitations } }];
}
