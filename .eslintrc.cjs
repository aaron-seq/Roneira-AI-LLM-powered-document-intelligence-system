module.exports = {
    root: true,
    env: { browser: true, es2020: true },
    extends: [
        'eslint:recommended',
        'plugin:@typescript-eslint/recommended',
        'plugin:react-hooks/recommended',
    ],
    parser: '@typescript-eslint/parser',
    parserOptions: {
        ecmaVersion: 'latest',
        sourceType: 'module',
        ecmaFeatures: { jsx: true },
    },
    plugins: ['@typescript-eslint', 'react-refresh'],
    ignorePatterns: ['dist', 'node_modules', '.eslintrc.cjs', 'coverage'],
    overrides: [
        { files: ['tests/frontend/*.mjs'], env: { browser: false, node: true } },
    ],
    rules: {
        'react-refresh/only-export-components': [
            'warn',
            { allowConstantExport: true },
        ],

        // Unused variables are a real signal; an underscore prefix is the
        // documented way to say "intentionally ignored".
        '@typescript-eslint/no-unused-vars': [
            'error',
            { argsIgnorePattern: '^_', varsIgnorePattern: '^_' },
        ],

        // console.error/warn are legitimate in a browser client; a stray
        // console.log is usually a forgotten debug statement.
        'no-console': ['warn', { allow: ['warn', 'error', 'info'] }],
    },
};
