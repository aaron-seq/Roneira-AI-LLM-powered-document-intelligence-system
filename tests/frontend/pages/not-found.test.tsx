// @vitest-environment jsdom
import { screen } from '@testing-library/react';
import { expect, test } from 'vitest';
import { openApp, serve, user } from './app';

test('an unknown address says so and leads back to the dashboard', async () => {
    serve({});
    openApp('/no-such-page');

    expect(await screen.findByText('Page not found')).toBeTruthy();
    await user.click(screen.getByRole('link', { name: 'Go to dashboard' }));

    expect(await screen.findByText('Document overview')).toBeTruthy();
    expect(window.location.pathname).toBe('/dashboard');
});
