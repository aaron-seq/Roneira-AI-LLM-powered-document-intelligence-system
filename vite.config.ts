import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';
import tsconfigPaths from 'vite-tsconfig-paths';
import { visualizer } from 'rollup-plugin-visualizer';

export default defineConfig(({ mode }) => {
  const isProduction = mode === 'production';

  return {
    plugins: [
      react(),
      tsconfigPaths(),
      isProduction && process.env.ANALYZE_BUNDLE === 'true' && visualizer({
        filename: 'dist/stats.html',
        open: false,
        gzipSize: true,
        brotliSize: true,
      }),
    ],
    resolve: {
      alias: {
        '@': '/src',
      },
    },
    server: {
      port: 3000,
      // This machine only: the proxy below would hand the API, and its demo
      // account, to the whole network. `npm run dev -- --host` opens it on purpose.
      host: '127.0.0.1',
      open: false,
      proxy: {
        '/api': {
          target: process.env.VITE_API_BASE_URL || 'http://localhost:8000',
          changeOrigin: true,
          // Document progress is a WebSocket under /api/documents/ws.
          ws: true,
        },
      },
    },
    build: {
      outDir: 'dist',
      sourcemap: !isProduction,
      rollupOptions: {
        output: {
          manualChunks: {
            react: ['react', 'react-dom', 'react-router-dom'],
            mui: ['@mui/material', '@emotion/react', '@emotion/styled'],
            vendor: ['axios'],
          },
        },
      },
    },
    test: {
      // Page tests ask for a browser with `@vitest-environment jsdom`.
      include: ['tests/frontend/**/*.test.{mjs,tsx}'],
      restoreMocks: true,
      // A page can take seconds on a busy machine. These only end a test that hangs.
      testTimeout: 30_000,
      hookTimeout: 30_000,
    },
    define: {
      'process.env.NODE_ENV': JSON.stringify(mode),
    },
  };
});
