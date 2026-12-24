// @vitest-environment jsdom
import { act, screen, waitFor } from '@testing-library/react';
import toast from 'react-hot-toast';
import { expect, test } from 'vitest';
import { ANN, fail, openApp, serve, user } from './app';

const dashboard = () => screen.findByText('Document overview');
const signInForm = () => screen.findByRole('heading', { name: 'Sign in' });

/** What the browser tells this tab when another one changes the token. */
function anotherTabSets(token: string | null) {
    const oldValue = localStorage.getItem('token');
    if (token) localStorage.setItem('token', token);
    else localStorage.removeItem('token');
    act(() => {
        window.dispatchEvent(
            new StorageEvent('storage', { key: 'token', oldValue, newValue: token }),
        );
    });
}

test('an outage does not sign you out', async () => {
    const answers = [fail(503, 'The database is restarting.'), ANN];
    serve({ 'GET /auth/me': () => answers.shift() });
    openApp('/dashboard');

    await screen.findByText('Could not check your session');
    expect(localStorage.getItem('token')).toBe('a-token');

    await user.click(screen.getByText('Try again'));
    await dashboard();
});

test('an expired session leads to the sign-in page, and from there back', async () => {
    serve({
        'GET /auth/me': fail(401, 'Invalid or expired token.'),
        'POST /auth/token': { ...ANN, access_token: 'a-new-token' },
    });
    openApp('/upload');

    await signInForm();
    screen.getByText('Your session has expired. Please sign in again.');
    expect(localStorage.getItem('token')).toBeNull();

    await user.type(screen.getByLabelText(/Username/), 'ann');
    await user.type(screen.getByLabelText(/Password/), 'secret');
    await user.click(screen.getByRole('button', { name: 'Sign in' }));

    await screen.findByText('Upload Documents');
    expect(localStorage.getItem('token')).toBe('a-new-token');
});

test('signing out in another tab signs this one out and clears its conversations', async () => {
    serve({});
    openApp('/dashboard');
    await dashboard();
    sessionStorage.setItem('roneira.chat.session.ann', '{}');

    anotherTabSets('');

    await signInForm();
    expect(screen.queryByText(/session has expired/)).toBeNull();
    expect(sessionStorage).toHaveLength(0);
});

test('when someone else signs in in another tab, this one follows', async () => {
    const users = [ANN, { ...ANN, user_id: 'ben', username: 'ben' }];
    const server = serve({ 'GET /auth/me': () => users.shift() });
    openApp('/dashboard');
    await dashboard();
    sessionStorage.setItem('roneira.chat.session.ann', '{}');
    act(() => void toast('Uploaded salary.pdf', { duration: Infinity }));
    await screen.findByText('Uploaded salary.pdf');

    anotherTabSets('the-token-of-ben');

    await screen.findByLabelText('Checking your session');
    await dashboard();
    const checks = server.to('GET', '/auth/me').map(({ config }) => config.headers.Authorization);
    expect(checks).toEqual(['Bearer a-token', 'Bearer the-token-of-ben']);
    expect(sessionStorage).toHaveLength(0);
    await waitFor(() => expect(screen.queryByText('Uploaded salary.pdf')).toBeNull());
});
