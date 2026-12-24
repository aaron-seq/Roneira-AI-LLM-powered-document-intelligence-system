import assert from 'node:assert/strict';
import { test } from 'vitest';
import {
    buildDocumentChatPayload,
    describeComparison,
    formatComparisonPageLabel,
    getPiiNoticeState,
    isKeywordOnly,
    unreadNotices,
    withStoredHistory,
} from '../../src/pages/DocumentViewer/viewerHelpers.ts';

test('formatComparisonPageLabel displays both left_page and right_page cleanly', () => {
    assert.equal(formatComparisonPageLabel(2, 4), ' — left p. 2, right p. 4');
    assert.equal(formatComparisonPageLabel(3, 3), ' — page 3');
    assert.equal(formatComparisonPageLabel(null, 5), ' — right p. 5');
    assert.equal(formatComparisonPageLabel(2, null), ' — left p. 2');
    assert.equal(formatComparisonPageLabel(null, null), '');
});

test('getPiiNoticeState gates warning on confident > 0 and shows info for low-confidence hits', () => {
    assert.deepEqual(getPiiNoticeState(null), { kind: 'none', message: '' });
    assert.deepEqual(getPiiNoticeState({ found: 0, confident: 0, by_type: {} }), {
        kind: 'none',
        message: '',
    });

    const lowConfidence = getPiiNoticeState({
        found: 2,
        confident: 0,
        by_type: { SSN: 2 },
    });
    assert.equal(lowConfidence.kind, 'info');
    assert.match(lowConfidence.message, /not redacted/i);

    const highConfidence = getPiiNoticeState({
        found: 3,
        confident: 2,
        by_type: { EMAIL: 2, SSN: 1 },
    });
    assert.equal(highConfidence.kind, 'warning');
    assert.match(highConfidence.message, /2 x email/i);
    assert.match(highConfidence.message, /not redacted/i);
});

test('getPiiNoticeState says when only the first part of the text was checked', () => {
    const clean = getPiiNoticeState({ found: 0, confident: 0, by_type: {}, truncated: true });
    assert.equal(clean.kind, 'info');
    assert.match(clean.message, /only the first part of the text was checked/i);
    assert.match(clean.message, /no personal data/i);

    const found = getPiiNoticeState({ found: 3, confident: 2, by_type: {}, truncated: true });
    assert.equal(found.kind, 'warning');
    assert.match(found.message, /only the first part of the text was checked/i);
});

test('an index is called keyword-only once there is an index', () => {
    const lexical = (status) => isKeywordOnly({ status, embeddings_are_real: false });
    assert.equal(lexical('completed'), true);
    for (const status of ['queued', 'processing', 'failed']) assert.equal(lexical(status), false);
    assert.equal(isKeywordOnly({ status: 'completed', embeddings_are_real: true }), false);
    assert.equal(isKeywordOnly({ status: 'completed' }), false);
});

test('pages that could not be read are named, and an older server names none', () => {
    const pages = (list) => unreadNotices({ ocr_skipped_pages: list });
    assert.deepEqual(pages([2]), ['Page 2 could not be read']);
    assert.deepEqual(pages([2, 5]), ['Pages 2, 5 could not be read']);
    const wholeScan = Array.from({ length: 200 }, (_, i) => i + 1);
    assert.deepEqual(pages([...wholeScan, 203]), ['Pages 1–200, 203 could not be read']);
    assert.deepEqual(pages([]), []);
    assert.deepEqual(unreadNotices(undefined), []);
    assert.deepEqual(unreadNotices({ ocr_skipped_pages: [2], unreadable_characters: 1 }), [
        'Page 2 could not be read',
        '1 character could not be read, shown as \uFFFD',
    ]);
});

test('documents are called identical only when every page of both was read', () => {
    const same = { changes: [], similarity: 1 };
    assert.deepEqual(describeComparison(same), {
        unchangedLabel: '100% unchanged',
        noChanges: 'These documents are identical, paragraph for paragraph.',
        unread: null,
    });
    assert.deepEqual(describeComparison({ ...same, left_unread_pages: [], right_unread_pages: [] }), {
        ...describeComparison(same),
    });

    const partial = describeComparison({ ...same, left_unread_pages: [3], right_unread_pages: [1, 2] });
    assert.doesNotMatch(JSON.stringify(partial), /identical/i);
    assert.equal(partial.unchangedLabel, '100% of the readable text unchanged');
    assert.match(partial.noChanges, /no differences in the text that could be read/i);
    assert.equal(
        partial.unread,
        'Not compared, because the text could not be read: page 3 of this document and pages 1–2 of the other document.',
    );

    const changed = describeComparison({
        changes: [{}],
        similarity: 0.5,
        right_unread_pages: [4],
    });
    assert.equal(changed.noChanges, null);
    assert.match(changed.unread, /read: page 4 of the other document\.$/);

    // Two different characters may both have become the same sign.
    const signs = describeComparison({ ...same, left_unreadable_characters: 2 });
    assert.match(signs.noChanges, /could be read/);
    assert.match(signs.unread, /read: 2 characters of this document\.$/);
});

test('a document that changed is never called 100% unchanged', () => {
    const label = (similarity, changes) => describeComparison({ similarity, changes }).unchangedLabel;
    assert.equal(label(0.9967, [{}]), '99% unchanged');
    // The server rounds one change in tens of thousands of paragraphs up to 1.
    assert.equal(label(1, [{}]), '99% unchanged');
    assert.equal(label(1, []), '100% unchanged');
    assert.equal(label(0.57, [{}]), '57% unchanged');
    assert.equal(label(0, [{}]), '0% unchanged');
});

const ask = (content) => ({ role: 'user', content });
const reply = (content) => ({ role: 'assistant', content });

test('stored history goes before what was asked while it loaded', () => {
    const stored = [ask('old Q'), reply('old A')];
    const here = [ask('new Q'), { ...reply('new A'), grounded: true }];
    assert.deepEqual(withStoredHistory(stored, []), stored);
    assert.deepEqual(withStoredHistory([], here), here);
    assert.deepEqual(withStoredHistory(stored, here), [...stored, ...here]);

    // The server had already stored the new question, or the whole new turn.
    assert.deepEqual(withStoredHistory([...stored, ask('new Q')], here), [...stored, ...here]);
    assert.deepEqual(withStoredHistory([...stored, ask('new Q'), reply('new A')], here), [
        ...stored,
        ...here,
    ]);
    // Asking the same thing again is a second turn, not a copy of the first.
    const again = [ask('old Q')];
    assert.deepEqual(withStoredHistory(stored, again), [...stored, ...again]);
});

test('stored history that ends with a question says the answer had not arrived', () => {
    const [question, note, ...rest] = withStoredHistory([ask('Q1')], []);
    assert.deepEqual(question, ask('Q1'));
    assert.match(note.content, /^This page closed before the answer arrived\./);
    assert.equal(note.role, 'assistant');
    assert.equal(note.error, note.content);
    assert.deepEqual(rest, []);

    // A question asked here is still being answered, so it gets no such note.
    assert.deepEqual(withStoredHistory([ask('Q1')], [ask('Q1')]), [ask('Q1')]);
    // Messages of other kinds are not part of the conversation.
    assert.deepEqual(withStoredHistory([{ role: 'system', content: 'x' }], []), []);
});

test('buildDocumentChatPayload uses doc-<id> session and omits dead keys', () => {
    const payload = buildDocumentChatPayload({
        question: 'What is the total?',
        documentId: 'doc-42',
    });
    assert.deepEqual(payload, {
        message: 'What is the total?',
        session_id: 'doc-doc-42',
        use_rag: true,
        rag_top_k: 3,
        document_id: 'doc-42',
    });
    assert.equal('detailed' in payload, false);
    assert.equal('max_tokens' in payload, false);
});
