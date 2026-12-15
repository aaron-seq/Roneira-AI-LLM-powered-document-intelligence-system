export interface PiiSummary {
    found: number;
    confident: number;
    by_type: Record<string, number>;
}

export function formatComparisonPageLabel(
    leftPage?: number | null,
    rightPage?: number | null,
): string {
    const hasLeft = typeof leftPage === 'number' && leftPage > 0;
    const hasRight = typeof rightPage === 'number' && rightPage > 0;

    if (hasLeft && hasRight) {
        return leftPage === rightPage
            ? ` — page ${leftPage}`
            : ` — left p. ${leftPage}, right p. ${rightPage}`;
    }
    if (hasLeft) return ` — left p. ${leftPage}`;
    if (hasRight) return ` — right p. ${rightPage}`;
    return '';
}

export function getPiiNoticeState(pii?: PiiSummary | null): {
    kind: 'none' | 'warning' | 'info';
    message: string;
} {
    if (!pii || pii.found <= 0) {
        return { kind: 'none', message: '' };
    }

    const breakdown = Object.entries(pii.by_type ?? {})
        .map(([type, count]) => `${count} x ${type.toLowerCase().replace(/_/g, ' ')}`)
        .join(', ');
    const breakdownText = breakdown ? ` (${breakdown})` : '';

    if (pii.confident > 0) {
        return {
            kind: 'warning',
            message:
                `Possible personal data found (${pii.confident} high-confidence of ${pii.found} total)${breakdownText}. ` +
                'Detected by pattern matching — extracted text and the search index are not redacted.',
        };
    }

    return {
        kind: 'info',
        message:
            `${pii.found} low-confidence pattern match${pii.found === 1 ? '' : 'es'} detected${breakdownText}. ` +
            'No high-confidence personal data was confirmed; extracted text and the search index are not redacted.',
    };
}

export function buildDocumentChatPayload(opts: {
    question: string;
    documentId: string;
    ragTopK?: number;
}) {
    return {
        message: opts.question,
        session_id: `doc-${opts.documentId}`,
        use_rag: true,
        rag_top_k: opts.ragTopK ?? 3,
        document_id: opts.documentId,
    };
}
