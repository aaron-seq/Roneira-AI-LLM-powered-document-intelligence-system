// @vitest-environment jsdom
import { screen } from '@testing-library/react';
import { expect, test } from 'vitest';
import { type ApiRequest, openApp, serve, user } from './app';

const DOCUMENT = '0b9c7d52-document';
const CHUNK = `${DOCUMENT}_chunk_0`;

const file = { document_id: DOCUMENT, filename: 'lease.pdf', status: 'completed' };

const server = () =>
    serve({
        'GET /documents': { documents: [file, { ...file, document_id: 'other' }], total: 2 },
        'GET /documents/*': { ...file, extracted_text: 'The lease ends on 4 March.' },
        'GET /memory/*': { messages: [] },
        'POST /chat': {
            message: 'On 4 March.',
            grounded: true,
            embeddings_are_real: true,
            sources: [
                { document_id: DOCUMENT, chunk_id: CHUNK, score: 0.9, content_preview: 'Ends.' },
            ],
        },
    });

/** All that is on the page to read or to hear, dialogs included. */
function words() {
    const spoken = [...document.querySelectorAll('[aria-label], [title], [alt]')].flatMap(
        (element) =>
            ['aria-label', 'title', 'alt'].map((name) => element.getAttribute(name) ?? ''),
    );
    return [document.body.textContent, ...spoken].join('\n');
}

test('the dashboard shows no internal id', async () => {
    server();
    openApp('/dashboard');
    await screen.findAllByText('lease.pdf');
    await user.click(screen.getAllByLabelText('Delete lease.pdf')[0]);
    await screen.findByText('Delete document');
    expect(words()).not.toContain(DOCUMENT);
});

test('the document page shows no internal id', async () => {
    server();
    openApp(`/documents/${DOCUMENT}`);
    const box = await screen.findByLabelText('Ask a question about the document');
    await user.type(box, 'When does it end?{Enter}');
    await screen.findByText('Sources (1)');
    screen.getByText('This conversation lasts until the server restarts.');
    expect(words()).not.toContain(DOCUMENT);
});

test('the chat and its settings show no internal id', async () => {
    const { to } = server();
    openApp('/chat');
    await user.type(await screen.findByPlaceholderText(/^Ask about/), 'When?{Enter}');
    await screen.findByText('Sources (1)');
    await user.click(screen.getByLabelText('Chat settings'));
    await screen.findByText('Chat Settings');

    const { session_id } = (to('POST', '/chat')[0] as ApiRequest).body as { session_id: string };
    expect(session_id).toBeTruthy();
    expect(words()).not.toContain(session_id);
    // This source came without a name.
    screen.getByText('Unnamed document');
    expect(words()).not.toContain(DOCUMENT);
});
