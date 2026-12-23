import assert from 'node:assert/strict';
import test from 'node:test';
import {
    buildDocumentChatPayload,
    formatComparisonPageLabel,
    getPiiNoticeState,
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
    assert.match(note.content, /^You left before this answer arrived\./);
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
