/** The whole app in jsdom. Only the network is replaced. */
import { act, cleanup, configure, render } from '@testing-library/react';
import userEvent, { PointerEventsCheckLevel } from '@testing-library/user-event';
import { AxiosError, type InternalAxiosRequestConfig } from 'axios';
import toast from 'react-hot-toast';
import { afterEach, beforeEach, vi } from 'vitest';
import App from '@/App';
import { apiClient } from '@/api/client';

// The app loads its pages when they are first shown. Loading them here keeps
// that time out of the tests.
import '@/pages/AIChat/AIChat';
import '@/pages/Auth/Login';
import '@/pages/Dashboard/Dashboard';
import '@/pages/DocumentUpload/DocumentUpload';
import '@/pages/DocumentViewer/DocumentViewer';
import '@/pages/NotFound/NotFound';

// How long to look for something before failing. Passing tests do not wait.
// jsdom needs long to compute styles, so nothing here asks whether an element is
// hidden or takes clicks, and the tests look for a role only where it matters.
configure({ asyncUtilTimeout: 10_000, defaultHidden: true });
export const user = userEvent.setup({
    delay: null,
    pointerEventsCheck: PointerEventsCheckLevel.Never,
});

export interface ApiRequest {
    method: string;
    path: string;
    params: Record<string, unknown>;
    body: unknown;
    config: InternalAxiosRequestConfig;
}

/** What the server sends back, or a function that decides, at once or later. */
type Answer = object | ((request: ApiRequest) => unknown);

class Failure {
    constructor(
        readonly status: number,
        readonly detail: string | object,
        readonly headers: Record<string, string> = {},
    ) {}
}

/** A refusal, with its reason or the whole body of the reply. */
export const fail = (status: number, detail: string | object, headers?: Record<string, string>) =>
    new Failure(status, detail, headers);

export const ANN = { user_id: 'ann', username: 'ann', roles: ['user'], is_anonymous: false };

const EVERY_PAGE: Record<string, Answer> = {
    'GET /auth/me': ANN,
    'GET /health': { status: 'healthy', components: {} },
    'GET /documents': { documents: [], total: 0 },
    'GET /dashboard/metrics': {},
    'GET /documents/formats/supported': {},
};

/** Like axios's own adapters, give up when the request's time limit is over. */
function withTimeLimit(answer: Promise<unknown>, config: InternalAxiosRequestConfig) {
    if (!config.timeout) return answer;
    let timer: ReturnType<typeof setTimeout>;
    const limit = new Promise((_, reject) => {
        timer = setTimeout(
            () => reject(new AxiosError('timeout exceeded', AxiosError.ECONNABORTED, config, {})),
            config.timeout,
        );
    });
    return Promise.race([answer, limit]).finally(() => clearTimeout(timer));
}

/** Answer requests by "METHOD /path", where `*` is any id, and keep a list of them. */
export function serve(answers: Record<string, Answer>) {
    const requests: ApiRequest[] = [];
    const routes = { ...EVERY_PAGE, ...answers };
    const find = (method: string, path: string) =>
        routes[`${method} ${path}`] ?? routes[`${method} ${path.replace(/[^/]+$/, '*')}`];
    apiClient.defaults.adapter = async (config) => {
        const request: ApiRequest = {
            method: (config.method ?? 'get').toUpperCase(),
            path: config.url ?? '',
            params: config.params ?? {},
            body: String(config.headers['Content-Type']).startsWith('application/json')
                ? JSON.parse(config.data ?? 'null')
                : config.data,
            config,
        };
        requests.push(request);
        const route = find(request.method, request.path) ?? fail(404, 'Not found');
        const answer = await withTimeLimit(
            Promise.resolve(typeof route === 'function' ? route(request) : route),
            config,
        );
        const failed = answer instanceof Failure;
        const response = {
            status: failed ? answer.status : 200,
            data: !failed
                ? answer
                : typeof answer.detail === 'string'
                  ? { detail: answer.detail }
                  : answer.detail,
            headers: failed ? answer.headers : {},
            statusText: '',
            config,
        };
        if (failed) {
            throw new AxiosError(`Request failed with status code ${answer.status}`, undefined, config, {}, response);
        }
        return response;
    };
    return {
        to: (method: string, path: string) =>
            requests.filter((request) => request.method === method && request.path === path),
    };
}

/** An answer that arrives when the test says so. */
export function later<T>() {
    let send!: (answer: T) => void;
    const answer = new Promise<T>((resolve) => {
        send = resolve;
    });
    return { answer, send };
}

export function openApp(path: string) {
    window.history.replaceState(null, '', path);
    return render(<App />);
}

/**
 * Let the app's own timers run without waiting for them. Needs `vi.useFakeTimers()`.
 *
 * In steps, because the page only follows its state between them.
 */
export async function passTime(ms: number) {
    for (let left = ms; left >= 0; left -= 1000) {
        await act(() => vi.advanceTimersByTimeAsync(Math.min(left, 1000)));
    }
}

/** The client logs failed requests on purpose. Everything else must show. */
const withoutFailedRequests =
    (log: (...message: unknown[]) => void) =>
    (...message: unknown[]) => {
        if (!/^Server Error \[|^Authentication token expired/.test(String(message[0]))) log(...message);
    };

beforeEach(() => {
    localStorage.setItem('token', 'a-token');
    // jsdom has no layout, so it cannot scroll or tell the size of the screen.
    Element.prototype.scrollIntoView = () => undefined;
    const listen = () => undefined;
    window.matchMedia = (media) =>
        ({ media, matches: false, addListener: listen, removeListener: listen }) as unknown as MediaQueryList;
    const { error, warn } = console;
    vi.spyOn(console, 'error').mockImplementation(withoutFailedRequests(error));
    vi.spyOn(console, 'warn').mockImplementation(withoutFailedRequests(warn));
});

afterEach(() => {
    cleanup();
    // Messages outlive the page, and would answer for the next test.
    toast.remove();
    vi.useRealTimers();
    localStorage.clear();
    sessionStorage.clear();
});
