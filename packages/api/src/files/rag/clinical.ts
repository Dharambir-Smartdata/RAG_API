import type { RagRerankConfig, RerankedItem } from './rerank';

export interface RagQueryFilters {
  language?: string;
  section_type?: string;
  drug_name?: string;
  access_group?: string;
}

export interface ClinicalChunkMetadata {
  source?: string;
  page?: number | string | null;
  language?: string;
  section_type?: string;
  section_header?: string;
  parent_title?: string;
  drug_name?: string;
  access_group?: string;
  diagnosis_codes?: string[];
  safety_warnings?: string[];
  has_negation?: boolean;
  dosage_conditions?: string[];
}

/** Resolves optional pre-vector metadata filters from environment or caller overrides. */
export function resolveRagQueryFilters(
  env: Record<string, string | undefined>,
  overrides?: RagQueryFilters,
): RagQueryFilters | undefined {
  const filters: RagQueryFilters = {
    language: overrides?.language?.trim() || env.RAG_DEFAULT_LANGUAGE?.trim() || undefined,
    section_type:
      overrides?.section_type?.trim() || env.RAG_DEFAULT_SECTION_TYPE?.trim() || undefined,
    drug_name: overrides?.drug_name?.trim() || env.RAG_DEFAULT_DRUG_NAME?.trim() || undefined,
    access_group:
      overrides?.access_group?.trim() || env.RAG_ACCESS_GROUP?.trim() || undefined,
  };

  const entries = Object.entries(filters).filter(([, value]) => value !== undefined);
  return entries.length > 0 ? (Object.fromEntries(entries) as RagQueryFilters) : undefined;
}

/** Formats clinical metadata and safety warnings around a retrieved passage without dropping negations. */
export function formatClinicalPassage(
  content: string,
  metadata?: ClinicalChunkMetadata,
): string {
  const trimmed = content.trim();
  if (!metadata) {
    return trimmed;
  }

  const lines: string[] = [];
  if (metadata.parent_title) {
    lines.push(`Protocol: ${metadata.parent_title}`);
  }
  if (metadata.section_header || metadata.section_type) {
    const label = [metadata.section_header, metadata.section_type].filter(Boolean).join(' — ');
    lines.push(`Section: ${label}`);
  }
  if (metadata.drug_name) {
    lines.push(`Drug: ${metadata.drug_name}`);
  }
  if (metadata.diagnosis_codes?.length) {
    lines.push(`Diagnosis Codes: ${metadata.diagnosis_codes.join(', ')}`);
  }
  if (metadata.dosage_conditions?.length) {
    lines.push(`Dosage Conditions: ${metadata.dosage_conditions.join('; ')}`);
  }
  if (metadata.safety_warnings?.length) {
    lines.push(`Safety Warnings & Contraindications: ${metadata.safety_warnings.join(' | ')}`);
  }

  if (lines.length === 0) {
    return trimmed;
  }
  return `${lines.join('\n')}\n\n${trimmed}`;
}

/**
 * Selects reranked results while enforcing `minScore` strictly when configured.
 * When `minScore` is set and no result clears it (or reranking fails), returns `confident: false`
 * instead of falling back to weak dense matches.
 */
export function selectRerankedItems<T>({
  reranked,
  fallback,
  rerank,
  maxItems,
  mapFallback,
}: {
  reranked: RerankedItem<T>[] | null;
  fallback: readonly T[];
  rerank?: RagRerankConfig;
  maxItems: number;
  mapFallback: (item: T) => RerankedItem<T>;
}): { confident: boolean; items: RerankedItem<T>[] } {
  const strictThreshold = rerank?.minScore !== undefined;
  if (strictThreshold) {
    if (!reranked || reranked.length === 0) {
      return { confident: false, items: [] };
    }
    return { confident: true, items: reranked.slice(0, maxItems) };
  }

  const selected = reranked ?? fallback.map(mapFallback);
  return { confident: true, items: selected.slice(0, maxItems) };
}
