import type { DocumentStatus } from '../../utils/documentStatus.ts';
import { LEFT_EARLY } from '../AIChat/chatHelpers.ts';

export interface PiiSummary {
    found: number;
    confident: number;
    by_type: Record<string, number>;
    /** Only the start of a long text was checked. */
    truncated?: boolean;
}

/** Until a document is finished it has no index, so it cannot have a lesser one. */
export function isKeywordOnly(document: {
    status: DocumentStatus;
    embeddings_are_real?: boolean;
}): boolean {
    return document.status === 'completed' && document.embeddings_are_real === false;
}

/** "page 3" or "pages 1–4, 7", from page numbers in order. */
function formatPages(pages: number[]): string {
    const runs: Array<{ from: number; to: number }> = [];
    for (const page of pages) {
        const last = runs.at(-1);
        if (last && page === last.to + 1) last.to = page;
        else runs.push({ from: page, to: page });
    }
    const list = runs.map(({ from, to }) => (from === to ? from : `${from}–${to}`)).join(', ');
    return `${pages.length === 1 ? 'page' : 'pages'} ${list}`;
}

const formatCharacters = (count: number) => `${count} character${count === 1 ? '' : 's'}`;

/** What the text of a document lacks, one line for each kind. */
export function unreadNotices(document?: {
    ocr_skipped_pages?: number[];
    unreadable_characters?: number;
} | null): string[] {
    const { ocr_skipped_pages: pages = [], unreadable_characters: count = 0 } = document ?? {};
    return [
        ...(pages.length > 0
            ? [`${formatPages(pages).replace(/^p/, 'P')} could not be read`]
            : []),
        ...(count > 0
            ? [`${formatCharacters(count)} could not be read, shown as \uFFFD`]
            : []),
    ];
}

export interface ComparisonOutcome {
    changes: unknown[];
    similarity: number;
    left_unread_pages?: number[];
    right_unread_pages?: number[];
    left_unreadable_characters?: number;
    right_unreadable_characters?: number;
}

/** What a comparison may claim. What nobody could read may differ. */
export function describeComparison(comparison: ComparisonOutcome): {
    unchangedLabel: string;
    noChanges: string | null;
    unread: string | null;
} {
    const unread = [
        {
            pages: comparison.left_unread_pages ?? [],
            characters: comparison.left_unreadable_characters ?? 0,
            owner: 'this document',
        },
        {
            pages: comparison.right_unread_pages ?? [],
            characters: comparison.right_unreadable_characters ?? 0,
            owner: 'the other document',
        },
    ]
        .flatMap(({ pages, characters, owner }) => [
            ...(pages.length > 0 ? [`${formatPages(pages)} of ${owner}`] : []),
            ...(characters > 0 ? [`${formatCharacters(characters)} of ${owner}`] : []),
        ])
        .join(' and ');
    const isUnchanged = comparison.changes.length === 0;
    // Rounded down and held below 100, so one small change still shows. 1e-9 makes
    // up for fractions such as 0.57, which multiply to just under 57.
    const percent = Math.min(
        Math.floor(comparison.similarity * 100 + 1e-9),
        isUnchanged ? 100 : 99,
    );
    const noChanges = unread
        ? 'There are no differences in the text that could be read.'
        : 'These documents are identical, paragraph for paragraph.';

    return {
        unchangedLabel: `${percent}%${unread ? ' of the readable text' : ''} unchanged`,
        noChanges: isUnchanged ? noChanges : null,
        unread: unread
            ? `Not compared, because the text could not be read: ${unread}.`
            : null,
    };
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
        return pii?.truncated
            ? {
                  kind: 'info',
                  message:
                      'No personal data was found, but only the first part of the text was checked.',
              }
            : { kind: 'none', message: '' };
    }
    const partly = pii.truncated ? ' Only the first part of the text was checked.' : '';

    const breakdown = Object.entries(pii.by_type ?? {})
        .map(([type, count]) => `${count} x ${type.toLowerCase().replace(/_/g, ' ')}`)
        .join(', ');
    const breakdownText = breakdown ? ` (${breakdown})` : '';

    if (pii.confident > 0) {
        return {
            kind: 'warning',
            message:
                `Possible personal data found (${pii.confident} high-confidence of ${pii.found} total)${breakdownText}. ` +
                `Detected by pattern matching — extracted text and the search index are not redacted.${partly}`,
        };
    }

    return {
        kind: 'info',
        message:
            `${pii.found} low-confidence pattern match${pii.found === 1 ? '' : 'es'} detected${breakdownText}. ` +
            `No high-confidence personal data was confirmed; extracted text and the search index are not redacted.${partly}`,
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
