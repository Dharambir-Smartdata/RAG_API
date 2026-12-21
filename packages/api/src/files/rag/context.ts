import { logger as defaultLogger } from '@librechat/data-schemas';
import type { AxiosResponse } from 'axios';
import type axios from 'axios';
import type { ClinicalChunkMetadata, RagQueryFilters } from './clinical';
import type { logAxiosError } from '~/utils/axios';
import type { RagRerankConfig } from './rerank';
import type { isEnabled } from '~/utils/common';
import type { RagLoggerLike } from './log';
import { getOutboundTimeoutMs, outboundRequestBudget } from '~/utils/timeouts';
import { formatClinicalPassage, selectRerankedItems } from './clinical';
import { logRagInfo, previewRagText } from './log';
import {
  DEFAULT_RAG_RERANK_TOP_K,
  NO_CONFIDENT_RAG_MATCH_MESSAGE,
  rerankDocuments,
} from './rerank';

interface ContextFile {
  embedded?: boolean;
  file_id: string;
  filename: string;
  type?: string;
}

interface SearchHit {
  page_content?: string;
  metadata?: ClinicalChunkMetadata;
}

type SearchResults = [SearchHit, number][];
type ContextResponse = AxiosResponse<string | SearchResults>;

interface RagContextOptions {
  req: { user: { id: string }; config?: { timeouts?: { ragMs?: number } } };
  userMessageContent?: string;
  ragApiUrl?: string;
  rerank?: RagRerankConfig;
  filters?: RagQueryFilters;
  fullContextSetting?: string;
  httpClient: Pick<typeof axios, 'get' | 'post'>;
  generateShortLivedToken: (userId: string) => string;
  isEnabled: typeof isEnabled;
  logAxiosError: typeof logAxiosError;
  logger?: RagLoggerLike;
}

const footer = `Use the context as your learned knowledge to better answer the user.

In your response, remember to follow these guidelines:
- If you don't know the answer, simply say that you don't know.
- If you are unsure how to answer, ask for clarification.
- Avoid mentioning that you obtained the information from the context.
`;

/** Builds legacy RAG context for non-agents endpoints (including Bedrock). */
export function createRagContextHandlers({
  req,
  userMessageContent,
  ragApiUrl,
  rerank,
  filters,
  fullContextSetting,
  httpClient,
  generateShortLivedToken,
  isEnabled,
  logAxiosError,
  logger = defaultLogger,
}: RagContextOptions):
  | {
      processFile: (file: ContextFile) => Promise<void>;
      createContext: () => Promise<string>;
    }
  | undefined {
  if (!ragApiUrl) {
    return undefined;
  }

  const queryPromises: Array<Promise<ContextResponse>> = [];
  const processedFiles: ContextFile[] = [];
  const processedIds = new Set<string>();
  const jwtToken = generateShortLivedToken(req.user.id);
  const useFullContext = isEnabled(fullContextSetting);
  const canSemanticSearch =
    typeof userMessageContent === 'string' && userMessageContent.trim().length > 0;

  const timeout = getOutboundTimeoutMs(req.config, 'ragMs');
  const queryK = rerank?.url?.trim() ? (rerank.topK ?? DEFAULT_RAG_RERANK_TOP_K) : 4;
  const maxContextItems = rerank?.topN ?? 4;

  const query = async (file: ContextFile): Promise<ContextResponse> => {
    if (useFullContext) {
      return httpClient.get<string>(`${ragApiUrl}/documents/${file.file_id}/context`, {
        headers: {
          Authorization: `Bearer ${jwtToken}`,
        },
        ...outboundRequestBudget(timeout, 'ragMs'),
      });
    }

    return httpClient.post<SearchResults>(
      `${ragApiUrl}/query`,
      {
        file_id: file.file_id,
        query: userMessageContent,
        k: queryK,
        ...(filters && { filters }),
      },
      {
        headers: {
          Authorization: `Bearer ${jwtToken}`,
          'Content-Type': 'application/json',
        },
        ...outboundRequestBudget(timeout, 'ragMs'),
      },
    );
  };

  const processFile = async (file: ContextFile): Promise<void> => {
    if (!useFullContext && !canSemanticSearch) {
      return;
    }
    if (file.embedded && !processedIds.has(file.file_id)) {
      try {
        logRagInfo(logger, '[RAG Pipeline] Queued file for context retrieval', {
          fileId: file.file_id,
          filename: file.filename,
          useFullContext,
          userId: req.user.id,
        });
        const promise = query(file);
        queryPromises.push(promise);
        processedFiles.push(file);
        processedIds.add(file.file_id);
      } catch (error) {
        logAxiosError({ message: `Error processing file ${file.filename}`, error });
      }
    }
  };

  const createContext = async (): Promise<string> => {
    const startedAt = Date.now();
    try {
      if (!queryPromises.length || !processedFiles.length) {
        return '';
      }

      logRagInfo(logger, '[RAG Pipeline] Context retrieval started', {
        userId: req.user.id,
        fileCount: processedFiles.length,
        files: processedFiles.map((file) => ({
          fileId: file.file_id,
          filename: file.filename,
        })),
        useFullContext,
        queryK,
        ...(filters && { filters }),
        rerankEnabled: Boolean(rerank?.url?.trim()),
        query: previewRagText(userMessageContent),
      });

      const oneFile = processedFiles.length === 1;
      const header = `The user has attached ${oneFile ? 'a' : processedFiles.length} file${
        !oneFile ? 's' : ''
      } to the conversation:`;

      const files = `${
        oneFile
          ? ''
          : `
      <files>`
      }${processedFiles
        .map(
          (file) => `
              <file>
                <filename>${file.filename}</filename>
                <type>${file.type}</type>
              </file>`,
        )
        .join('')}${
        oneFile
          ? ''
          : `
        </files>`
      }`;

      const resolvedQueries = await Promise.all(queryPromises);

      const contextParts = await Promise.all(
        resolvedQueries.map(async (queryResult, index) => {
          const file = processedFiles[index];
          const contextItems = queryResult.data;

          const generateContext = (currentContext: string): string => `
          <file>
            <filename>${file.filename}</filename>
            <context>${currentContext}
            </context>
          </file>`;

          if (useFullContext) {
            const fullText = typeof contextItems === 'string' ? contextItems : String(contextItems ?? '');
            logRagInfo(logger, '[RAG Pipeline] Retrieved full document context', {
              fileId: file.file_id,
              filename: file.filename,
              chars: fullText.length,
              preview: previewRagText(fullText),
            });
            return generateContext(`\n${contextItems}`);
          }

          if (!Array.isArray(contextItems)) {
            throw new TypeError('Unexpected RAG query response');
          }

          logRagInfo(
            logger,
            '[RAG Pipeline] Retrieved chunks for file context',
            {
              fileId: file.file_id,
              filename: file.filename,
              hitCount: contextItems.length,
              chunks: contextItems.map((item, hitIndex) => ({
                preRerankIndex: hitIndex,
                rank: hitIndex + 1,
                distance: Number(item[1].toFixed(4)),
                page: item[0].metadata?.page,
                section: item[0].metadata?.section_header,
                preview: previewRagText(item[0].page_content ?? '', 200),
              })),
            },
            'RETRIEVED_CHUNKS_FOR_CONTEXT',
          );

          const reranked =
            rerank?.url?.trim() && typeof userMessageContent === 'string'
              ? await rerankDocuments({
                  query: userMessageContent,
                  items: contextItems,
                  getText: (item) => formatClinicalPassage(item[0].page_content ?? '', item[0].metadata),
                  config: rerank,
                  timeoutMs: timeout,
                  httpClient,
                  logAxiosError,
                  logger,
                })
              : null;

          const { confident, items: selectedReranked } = selectRerankedItems({
            reranked,
            fallback: contextItems,
            rerank,
            maxItems: maxContextItems,
            mapFallback: (item) => ({ item, score: 0 }),
          });

          if (!confident) {
            logRagInfo(logger, '[RAG Pipeline] Context rejected by reranker confidence threshold', {
              fileId: file.file_id,
              filename: file.filename,
              minScore: rerank?.minScore,
            });
            return generateContext(`\n            <contextItem>\n              <![CDATA[${NO_CONFIDENT_RAG_MATCH_MESSAGE}]]>\n            </contextItem>`);
          }

          logRagInfo(
            logger,
            '[RAG Pipeline] Selected chunks for file context',
            {
              fileId: file.file_id,
              filename: file.filename,
              selectedCount: selectedReranked.length,
              selectedChunks: selectedReranked.map(({ item, score }, idx) => ({
                rank: idx + 1,
                score: Number(score.toFixed(4)),
                distance: Number(item[1].toFixed(4)),
                preview: previewRagText(item[0].page_content ?? '', 200),
              })),
            },
            'FINAL_CHUNKS_TO_LLM',
          );

          return generateContext(
            selectedReranked
              .map(({ item }) => {
                const formatted = formatClinicalPassage(
                  item[0].page_content ?? '',
                  item[0].metadata,
                );
                return `
            <contextItem>
              <![CDATA[${formatted}]]>
            </contextItem>`;
              })
              .join(''),
          );
        }),
      );

      const context =
        resolvedQueries.length === 0
          ? '\n\tThe semantic search did not return any results.'
          : contextParts.join('');

      if (useFullContext) {
        const prompt = `${header}
          ${context}
          ${footer}`;

        logRagInfo(logger, '[RAG Pipeline] Full-context prompt assembled', {
          fileCount: processedFiles.length,
          promptChars: prompt.length,
          elapsedMs: Date.now() - startedAt,
        });
        return prompt;
      }

      const prompt = `${header}
        ${files}

        A semantic search was executed with the user's message as the query, retrieving the following context inside <context></context> XML tags.

        <context>${context}
        </context>

        ${footer}`;

      logRagInfo(logger, '[RAG Pipeline] Context prompt assembled', {
        fileCount: processedFiles.length,
        promptChars: prompt.length,
        elapsedMs: Date.now() - startedAt,
      });
      return prompt;
    } catch (error) {
      logAxiosError({ message: 'Error creating context', error });
      throw error;
    }
  };

  return { processFile, createContext };
}
