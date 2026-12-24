import assert from 'node:assert/strict';
import { test } from 'vitest';
import {
    ApiError,
    extractErrorMessage,
    normalizeApiError,
    parseRetryAfter,
    signInErrorMessage,
    UNAUTHORIZED_EVENT,
} from '../../src/utils/errors.ts';

test('UNAUTHORIZED_EVENT has expected custom event name', () => {
    assert.equal(UNAUTHORIZED_EVENT, 'roneira:unauthorized');
});

test('ApiError preserves fields without parameter properties', () => {
    const err = new ApiError('Rate limited', 429, { limit: 20 }, {
        errorCode: 'RateLimitExceeded',
        correlationId: 'corr-123',
        retryAfterSeconds: 15,
    });
    assert.ok(err instanceof Error);
    assert.equal(err.name, 'ApiError');
    assert.equal(err.message, 'Rate limited');
    assert.equal(err.statusCode, 429);
    assert.deepEqual(err.details, { limit: 20 });
    assert.equal(err.errorCode, 'RateLimitExceeded');
    assert.equal(err.correlationId, 'corr-123');
    assert.equal(err.retryAfterSeconds, 15);
});

test('parseRetryAfter parses integer seconds and ignores invalid values', () => {
    assert.equal(parseRetryAfter('42'), 42);
    assert.equal(parseRetryAfter(10), 10);
    assert.equal(parseRetryAfter('0'), 0);
    assert.equal(parseRetryAfter('not-a-number'), undefined);
    assert.equal(parseRetryAfter(undefined), undefined);
});

test('normalizeApiError extracts FastAPI string detail for 400/401/404/413', () => {
    const err = normalizeApiError({
        message: 'Request failed with status code 400',
        response: {
            status: 400,
            data: { detail: 'Input validation failed: prompt injection detected' },
            headers: {},
        },
    });
    assert.equal(err.statusCode, 400);
    assert.equal(err.message, 'Input validation failed: prompt injection detected');
    assert.equal(err.details, 'Input validation failed: prompt injection detected');
});

test('normalizeApiError formats Pydantic 422 validation error arrays cleanly', () => {
    const err = normalizeApiError({
        message: 'Request failed with status code 422',
        response: {
            status: 422,
            data: {
                detail: [
                    { loc: ['body', 'message'], msg: 'Field required', type: 'missing' },
                    { loc: ['query', 'limit'], msg: 'Input should be less than or equal to 100', type: 'less_than_equal' },
                ],
            },
            headers: {},
        },
    });
    assert.equal(err.statusCode, 422);
    assert.match(err.message, /message: Field required/);
    assert.match(err.message, /query\.limit: Input should be less than or equal to 100/);
});

test('normalizeApiError parses structured 429 ErrorResponse and Retry-After header', () => {
    const err = normalizeApiError({
        message: 'Request failed with status code 429',
        response: {
            status: 429,
            data: {
                error: 'RateLimitExceeded',
                message: 'Rate limit of 20 requests/minute exceeded. Retry in 15s.',
                details: { limit_per_minute: 20 },
                correlation_id: 'corr-429',
            },
            headers: {
                'retry-after': '15',
            },
        },
    });
    assert.equal(err.statusCode, 429);
    assert.equal(err.errorCode, 'RateLimitExceeded');
    assert.equal(err.correlationId, 'corr-429');
    assert.equal(err.retryAfterSeconds, 15);
    assert.equal(err.message, 'Rate limit of 20 requests/minute exceeded. Retry in 15s.');
});

test('normalizeApiError extracts 500 correlation_id from body or header', () => {
    const err = normalizeApiError({
        message: 'Request failed with status code 500',
        response: {
            status: 500,
            data: {
                error: 'InternalServerError',
                message: 'Database transaction failed',
            },
            headers: {
                'X-Correlation-ID': 'trace-xyz-789',
            },
        },
    });
    assert.equal(err.statusCode, 500);
    assert.equal(err.errorCode, 'InternalServerError');
    assert.equal(err.correlationId, 'trace-xyz-789');
    assert.equal(err.message, 'Database transaction failed');
});

test('normalizeApiError handles 413 without payload using clear message', () => {
    const err = normalizeApiError({
        message: 'Request failed with status code 413',
        response: {
            status: 413,
            data: null,
            headers: {},
        },
    });
    assert.equal(err.statusCode, 413);
    assert.match(err.message, /size|large/i);
});

test('normalizeApiError handles network and timeout errors without fake 500 status', () => {
    const netErr = normalizeApiError({
        message: 'Network Error',
        request: {},
    });
    assert.equal(netErr.statusCode, undefined);
    assert.match(netErr.message, /network error/i);

    const timeoutErr = normalizeApiError({
        message: 'timeout of 120000ms exceeded',
        code: 'ECONNABORTED',
        request: {},
    });
    assert.equal(timeoutErr.statusCode, undefined);
    assert.match(timeoutErr.message, /timed out/i);
});

test('extractErrorMessage handles plain strings, Error instances, and nullish values', () => {
    assert.equal(extractErrorMessage(new Error('Boom')), 'Boom');
    assert.equal(extractErrorMessage('Custom error'), 'Custom error');
    assert.equal(extractErrorMessage(null, 'Fallback message'), 'Fallback message');
});

test('#86 an HTML error page from a proxy is replaced by a plain message', () => {
    for (const data of ['<html><h1>502 Bad Gateway</h1></html>', '\n<!DOCTYPE html><p>x</p>']) {
        const message = extractErrorMessage({
            message: 'Request failed with status code 502',
            response: { status: 502, data, headers: {} },
        });
        assert.equal(message, 'Server error occurred. Please try again.');
    }
});

test('a 429 says how long to wait even when the server text leaves it out', () => {
    const limited = (detail, retryAfter) =>
        signInErrorMessage({
            message: 'Request failed with status code 429',
            response: {
                status: 429,
                data: { detail },
                headers: retryAfter ? { 'retry-after': retryAfter } : {},
            },
        });
    assert.equal(
        limited('Too many failed sign-in attempts.', '42'),
        'Too many failed sign-in attempts. Retry in 42s.',
    );
    assert.equal(limited('Too many attempts. Retry in 42s.', '42'), 'Too many attempts. Retry in 42s.');
    assert.equal(limited('Too many attempts. Try again in 1 minute.', '60'), 'Too many attempts. Try again in 1 minute.');
    assert.equal(limited('Too many attempts.'), 'Too many attempts.');
});

test('#83 sign-in blames the credentials only when the server answered 401', () => {
    const credentials = 'Sign in failed. Check your username and password.';
    assert.equal(signInErrorMessage(new ApiError('Incorrect username', 401)), credentials);
    assert.equal(
        signInErrorMessage(new ApiError('Rate limit exceeded. Retry in 15s.', 429)),
        'Rate limit exceeded. Retry in 15s.',
    );
    assert.match(signInErrorMessage({ message: 'Network Error', request: {} }), /unable to reach/i);
    assert.notEqual(signInErrorMessage(new ApiError('Service unavailable', 503)), credentials);
});
