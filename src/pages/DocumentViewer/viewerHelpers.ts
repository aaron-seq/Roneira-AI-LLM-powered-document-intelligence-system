import { LEFT_EARLY } from '../AIChat/chatHelpers.ts';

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

interface ConversationEntry {
    role: 'user' | 'assistant';
    content: string;
    error?: string;
}

/**
 * Put the server's history in front of what was asked here while it loaded.
 *
 * The server may already have stored those same turns, so any overlap is shown
 * once. The server finishes an answer after its reader has left, so a history
 * that ends with a question is worth another look later.
 */
export function withStoredHistory<T extends ConversationEntry>(
    stored: Array<{ role: string; content: string }>,
    askedHere: T[],
): Array<T | ConversationEntry> {
    const history = stored.flatMap(({ role, content }): ConversationEntry[] =>
        role === 'user' || role === 'assistant' ? [{ role, content }] : [],
    );
    const isShownHere = (from: number) =>
        history
            .slice(from)
            .every(
                (entry, i) =>
                    entry.role === askedHere[i]?.role && entry.content === askedHere[i].content,
            );
    let end = 0;
    while (!isShownHere(end)) end += 1;

    const earlier = history.slice(0, end);
    if (earlier.at(-1)?.role === 'user') {
        const note = `${LEFT_EARLY} Reload the page to check for it, or ask again.`;
        earlier.push({ role: 'assistant', content: note, error: note });
    }
    return [...earlier, ...askedHere];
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
